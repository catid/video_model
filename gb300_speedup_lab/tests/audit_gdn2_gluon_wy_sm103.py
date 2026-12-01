"""Offline sm_103a compile + ptxas-blackwell spill/SMEM audit for gdn2_gluon_wy_sm103 kernels (CPU only)."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.runtime.jit import mangle_type
import triton.experimental.gluon.language as gl

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from gb300_speedup_lab.loss_corr import gdn2_gluon_wy_sm103 as wy  # noqa: E402

PTXAS = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
TGT = GPUTarget("cuda", 103, 32)
_SHARD_IDX = 0
_SHARD_CNT = 1
_CALL_SEQ = 0


def _scratch_dir() -> str:
    base = (
        f"/dev/shm/gdn2_wy_{os.getuid()}"
        if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK))
        else "/home/catid/gb300_runs/gdn2_wy/scratch"
    )
    return os.path.join(base, "ptx_audit")


def _ptxas(path: str, extra: list[str]):
    o = subprocess.check_output(
        [PTXAS, "-arch=sm_103a", "-v", *extra, path, "-o", "/dev/null"],
        stderr=subprocess.STDOUT,
        text=True,
    )
    r = re.search(r"Used (\d+) registers", o)
    s = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", o)
    return (int(r.group(1)) if r else -1), (tuple(int(v) for v in s.groups()) if s else (0, 0, 0))


def _check_src(label: str, src, opts: dict) -> bool:
    global _CALL_SEQ
    seq = _CALL_SEQ
    _CALL_SEQ += 1
    if (seq % _SHARD_CNT) != _SHARD_IDX:
        return True
    sdir = _scratch_dir()
    os.makedirs(sdir, exist_ok=True)
    res = triton.compile(src, target=TGT, options=opts)
    with tempfile.NamedTemporaryFile(dir=sdir, suffix=".ptx", mode="w", delete=False) as f:
        f.write(res.asm["ptx"])
        p = f.name
    try:
        r0, s0 = _ptxas(p, [])
        r2, s2 = _ptxas(p, ["--regAllocOptLevel=2"])
    finally:
        os.unlink(p)
    smem = res.metadata.shared
    ok = s0 == (0, 0, 0) and s2 == (0, 0, 0) and smem <= 99 * 1024
    print(
        f"{'PASS' if ok else 'FAIL'} {label:44s} | plain r={r0:3d} sp={s0} | L2 r={r2:3d} sp={s2} | smem={smem / 1024:.1f}K",
        flush=True,
    )
    return ok


def check(label: str, fn, sig_list: list[str], consts: dict, opts: dict, div: tuple[int, ...] = ()) -> bool:
    sig = {fn.arg_names[i]: t for i, t in enumerate(sig_list)}
    ptrs = tuple(i for i, t in enumerate(sig_list) if isinstance(t, str) and t.startswith("*"))
    div_idx = tuple(sorted(set(div) | (set(ptrs) if div else set())))
    attrs = {(i,): [["tt.divisibility", 16]] for i in div_idx}
    src = GluonASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs)
    return _check_src(label, src, opts)


def main_v1() -> int:
    ok = True
    lay = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16)
    t = torch.empty((64, 128, 128), dtype=torch.bfloat16)
    S_td = mangle_type(TensorDescriptor(t, list(t.shape), list(t.stride()), [1, 128, 128], lay))
    for rope in (True, False):
        for st in ("i32", "i64"):
            for div_gu, div_ro, tag in (((8, 9, 10, 11), (10, 11, 12, 13, 14), f"{st} div"), ((), (), f"{st} raw")):
                sl = ["*bf16", "*bf16", "*fp32", "*fp32", "*fp32", "*bf16", "*bf16", "*fp32"] + [st] * 4 + ["i32"] * 4
                ok &= check(
                    f"gu_prep rope={int(rope)} {tag}",
                    wy._wy_gu_prep_fwd_kernel,
                    sl,
                    {"USE_ROPE": rope, "BLOCK_TOK": 64, "NW": 8},
                    {"num_warps": 8},
                    div_gu,
                )
                sl2 = [
                    "*bf16", "*bf16", "*fp32", "*fp32", S_td, "*fp32", "*fp32", "*bf16", "*fp32", "*fp32",
                ] + [st] * 5 + ["i32"] * 4
                ok &= check(
                    f"readout_prep rope={int(rope)} {tag}",
                    wy._wy_readout_prep_fwd_kernel,
                    sl2,
                    {"eps": 1e-6, "USE_ROPE": rope, "NW": 8},
                    {"num_warps": 8},
                    div_ro,
                )
    print("OVERALL:", "ALL PASS" if ok else "SOME FAILED", flush=True)
    return 0 if ok else 1


def main_v2() -> int:
    ok = True
    lay_s = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16)
    ts = torch.empty((64, 128, 128), dtype=torch.bfloat16)
    S_td = mangle_type(TensorDescriptor(ts, list(ts.shape), list(ts.stride()), [1, 128, 128], lay_s))
    x = torch.empty((2, 2056, 16 * 128), dtype=torch.bfloat16)
    for bt in (32, 64):
        lay = gl.NVMMASharedLayout.get_default_for([1, bt, 128], gl.bfloat16)
        kd = mangle_type(TensorDescriptor(x, list(x.shape), list(x.stride()), [1, bt, 128], lay))
        for rope in (True, False):
            for div, tag in (((2, 3, 4, 5, 6, 7), "div"), ((), "raw")):
                sl = [kd, kd, "*fp32", "*fp32", "*fp32", "*bf16", "*bf16", "*fp32", "i32", "i32", "i32", "i32"]
                ok &= check(
                    f"gu_prep_tma bt={bt} rope={int(rope)} {tag}",
                    wy._wy_gu_prep_tma_fwd_kernel,
                    sl,
                    {"USE_ROPE": rope, "BLOCK_TOK": bt, "NW": 4},
                    {"num_warps": 4},
                    div,
                )
    lay128 = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16)
    qd = mangle_type(TensorDescriptor(x, list(x.shape), list(x.stride()), [1, 128, 128], lay128))
    for rope in (True, False):
        for st in ("i32", "i64"):
            for div, tag in (((10, 11, 12), f"{st} div"), ((), f"{st} raw")):
                sl2 = [
                    qd, "*bf16", "*fp32", "*fp32", S_td, "*fp32", "*fp32", "*bf16", "*fp32", "*fp32",
                ] + [st] * 3 + ["i32"] * 4
                ok &= check(
                    f"readout_prep_tma rope={int(rope)} {tag}",
                    wy._wy_readout_prep_tma_fwd_kernel,
                    sl2,
                    {"eps": 1e-6, "USE_ROPE": rope, "NW": 8},
                    {"num_warps": 8},
                    div,
                )
    print("V2 OVERALL:", "ALL PASS" if ok else "SOME FAILED", flush=True)
    return 0 if ok else 1


def main_qbwd() -> int:
    ok = True
    lay_s = gl.NVMMASharedLayout.get_default_for([1, 128, 128], gl.bfloat16)
    ts = torch.empty((64, 128, 128), dtype=torch.bfloat16)
    S_td = mangle_type(TensorDescriptor(ts, list(ts.shape), list(ts.stride()), [1, 128, 128], lay_s))
    x = torch.empty((2, 2056, 16 * 128), dtype=torch.bfloat16)
    qd = mangle_type(TensorDescriptor(x, list(x.shape), list(x.stride()), [1, 128, 128], lay_s))
    for rope in (True, False):
        div_k = (12, 13, 14, 15, 16, 17, 18, 19)
        k_stride_specs = (
            ("i32", ["i32"] * 8, div_k),
            ("i32_raw", ["i32"] * 8, ()),
            ("i64", ["i64"] * 8, div_k),
            ("i64_raw", ["i64"] * 8, ()),
            ("mix_kv64", ["i64", "i32", "i64", "i32", "i64", "i64", "i64", "i64"], div_k),
            ("mix_out64", ["i32", "i32", "i32", "i32", "i64", "i32", "i64", "i32"], ()),
        )
        for ng in (1, 2, 3, 4):
            for st_tag, st_vec, div in k_stride_specs:
                sl = [
                    qd, S_td, S_td, "*bf16", "*bf16", "*fp32", "*fp32", "*fp32", "*fp32",
                    "*bf16", "*bf16", "*fp32",
                ] + st_vec + ["i32"] * 4
                ok &= check(
                    f"k_bwd_fast rope={int(rope)} ng={ng} {st_tag}",
                    wy._wy_k_side_bwd_fast_kernel,
                    sl,
                    {"N_GROUPS": ng, "USE_ROPE": rope, "NW": 8},
                    {"num_warps": 8},
                    div,
                )
        div_r = (14, 15, 16, 17, 18, 19)
        for dy_ty in ("*bf16", "*fp16", "*fp32"):
            for dv_ty in ("*bf16", "*fp16", "*fp32"):
                for st, div in (("i32", div_r), ("i32", ()), ("i64", div_r), ("i64", ())):
                    sl = [
                        qd, S_td, S_td, S_td, "*bf16", dy_ty, "*fp32", "*fp32", "*fp32", "*fp32", "*fp32",
                        dv_ty, "*fp32", "*fp32",
                    ] + [st] * 6 + ["i32"] * 4
                    ok &= check(
                        f"q_recomp rope={int(rope)} dy={dy_ty[1:]} dv={dv_ty[1:]} {st}{' div' if div else ''}",
                        wy._wy_q_recomp_dom_kernel,
                        sl,
                        {"USE_ROPE": rope, "NW": 8},
                        {"num_warps": 8},
                        div,
                    )
        for H in (1, 2, 3, 4, 6, 8, 12, 16, 32):
            blk_h = min(2, triton.next_power_of_2(H))
            fn = wy._wy_k_prep_only_kernel
            for st, use_div in (("i32", True), ("i32", False), ("i64", True), ("i64", False)):
                sig = {
                    fn.arg_names[i]: tp
                    for i, tp in enumerate(["*bf16", "*fp32", "*fp32", "*fp32", "*fp32", "*bf16", st, st, "i32", "i32", "i32"])
                }
                attrs = (
                    {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2, 3, 4, 5, 6, 7)}
                    if use_div
                    else {}
                )
                src = ASTSource(
                    fn=fn,
                    signature=sig,
                    constexprs={"H": H, "USE_ROPE": rope, "BLOCK_N_TOK": 16, "BLOCK_H": blk_h},
                    attrs=attrs,
                )
                ok &= _check_src(
                    f"k_prep_only rope={int(rope)} H={H} {st}{' div' if use_div else ''}",
                    src,
                    {"num_warps": 4},
                )
    print("QBWD OVERALL:", "ALL PASS" if ok else "SOME FAILED", flush=True)
    return 0 if ok else 1


def _run_sharded(mode_flags: list[str], n_workers: int) -> int:
    procs = [
        subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), *mode_flags, f"--shard={i}/{n_workers}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=os.environ.copy(),
        )
        for i in range(n_workers)
    ]
    ok = True
    for p in procs:
        out, err = p.communicate()
        for ln in out.splitlines():
            if ln.startswith(("PASS", "FAIL")):
                print(ln, flush=True)
        if p.returncode != 0:
            ok = False
            if err:
                sys.stderr.write(err[-1000:])
    tag = "V2 OVERALL:" if "--v2" in mode_flags else ("QBWD OVERALL:" if "--qbwd" in mode_flags else "OVERALL:")
    if "--all" in mode_flags:
        for t_ in ("OVERALL:", "V2 OVERALL:", "QBWD OVERALL:"):
            print(t_, "ALL PASS" if ok else "SOME FAILED", flush=True)
    else:
        print(tag, "ALL PASS" if ok else "SOME FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    shard_arg = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--shard=")), None)
    if shard_arg is not None:
        _SHARD_IDX, _SHARD_CNT = (int(v) for v in shard_arg.split("/"))
    elif "--serial" not in sys.argv:
        flags = [a for a in sys.argv[1:] if a in ("--all", "--v2", "--qbwd")]
        nw = min(8, os.cpu_count() or 1)
        raise SystemExit(_run_sharded(flags, nw))
    if "--all" in sys.argv:
        rc = main_v1() | main_v2() | main_qbwd()
        raise SystemExit(rc)
    if "--v2" in sys.argv:
        raise SystemExit(main_v2())
    if "--qbwd" in sys.argv:
        raise SystemExit(main_qbwd())
    raise SystemExit(main_v1())
