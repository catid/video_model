"""Walnut P3a' bench: Toeplitz-GEMM HyenaND 2D conv vs upstream nyq64 FFT-conv (GB300, gpu_lock).

Usage: python bench_hyena_tc_fft64_shortconv_sm103.py OUT.json
"""
from __future__ import annotations

import json
import sys

import torch

from gb300_speedup_lab.loss_corr import hyena_tc_fft64_shortconv_sm103 as tc


def _bench(fn, n_warm: int = 5, n_iter: int = 20) -> float:
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(n_iter):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return round(ts[len(ts) // 2], 4)


def _extra_saved_for_bwd_mib(fn) -> float:
    """Extra GPU bytes retained strictly by `grad_fn` for backward (output `y` freed; inputs pre-allocated)."""
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    y = fn()
    g = y.grad_fn
    del y
    torch.cuda.synchronize()
    mib = (torch.cuda.memory_allocated() - base) / 2**20
    del g
    return round(mib, 1)


def _run_case(B: int, C: int, C_k: int, T: int, H: int, W: int) -> dict[str, float]:
    from second_opt.vos import hyena_nd as hnd

    torch.manual_seed(0)
    x = torch.randn(B, C, T, H, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = (torch.randn(1, C_k, H, W, device="cuda") * 0.05).requires_grad_(True)
    sc = torch.randn(C, device="cuda", requires_grad=True)
    dy = torch.randn(B, C, T, H, W, device="cuda", dtype=torch.bfloat16)
    ch, cw = H - 1, W - 1

    def fwdbwd(fn):
        def _f():
            for t in (x, k, sc):
                t.grad = None
            fn().backward(dy)
        return _f

    def up():
        return hnd._hyena_fftconv2d_v2_fwd_op(x, k, sc, ch, cw, True)[0]

    def to():
        return tc.toeplitz_conv2d(x, k, sc, ch, cw)

    r = {
        "upstream_fwd_ms": _bench(lambda: up().detach()),
        "toeplitz_fwd_ms": _bench(lambda: to().detach()),
        "upstream_fwdbwd_ms": _bench(fwdbwd(up)),
        "toeplitz_fwdbwd_ms": _bench(fwdbwd(to)),
        "upstream_extra_saved_for_bwd_mib": _extra_saved_for_bwd_mib(up),
        "toeplitz_extra_saved_for_bwd_mib": _extra_saved_for_bwd_mib(to),
    }
    r["fwdbwd_saving_ms"] = round(r["upstream_fwdbwd_ms"] - r["toeplitz_fwdbwd_ms"], 4)
    return r


def main(out_path: str) -> None:
    res: dict[str, dict[str, float]] = {}
    for tag, shape in {
        "slimb512_mbs4": (4, 2048, 256, 8, 32, 32),
        "slimb512_mbs8": (8, 2048, 256, 8, 32, 32),
        "grid256_mbs8": (8, 2048, 256, 8, 16, 16),
    }.items():
        res[tag] = _run_case(*shape)
        print(tag, json.dumps(res[tag]), flush=True)
        torch.cuda.empty_cache()
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/catid/gb300_runs/dh_p3/bench_toeplitz.json")
