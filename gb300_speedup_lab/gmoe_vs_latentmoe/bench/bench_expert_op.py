"""Kernel microbenchmark: routed-expert op fwd+bwd at the T128 high-sparsity shapes.

Compares   ours (moe_sm103 fused op)  vs  torch composite eager  vs  torch composite + torch.compile.
Reports ms (fwd, fwd+bwd), effective TFLOPS (routed expert GEMM FLOPs only, 3x for fwd+bwd), peak memory.

  gpu_lock.sh -- python bench/bench_expert_op.py --tokens 32768 --out /dev/shm/moe_2611_36205/bench/expert_op.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moe_bench.kernels import expert_ops  # noqa: E402
from moe_bench.kernels.expert_ops import expert_swiglu  # noqa: E402
from moe_bench.kernels.torch_baseline import expert_swiglu_torch  # noqa: E402

# name: (S rows, Din, E, k, F) with T tokens -> S depends on arm
ARMS = {
    "fg_256x8_d768": lambda T: (T, 768, 256, 8, 192),
    "latent_a4_1024x32_l192": lambda T: (T, 192, 1024, 32, 192),
    "gmoe_g4_4x256x8_d192": lambda T: (4 * T, 192, 1024, 8, 192),
    "latent_a2_512x16_l384": lambda T: (T, 384, 512, 16, 192),
    "gmoe_g2_2x256x8_d384": lambda T: (2 * T, 384, 512, 8, 192),
}


def make(S, D, E, k, F, gmoe_groups=None, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(S, D, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_()
    if gmoe_groups:
        n = E // gmoe_groups
        loc = torch.rand(S, n, device="cuda", generator=g).topk(k, -1).indices
        grp = (torch.arange(S, device="cuda") % gmoe_groups).view(-1, 1) * n
        idx = (loc + grp).int()
    else:
        idx = torch.rand(S, E, device="cuda", generator=g).topk(k, -1).indices.int()
    gate = torch.rand(S, k, device="cuda", generator=g).requires_grad_()
    w1 = (torch.randn(E, 2 * F, D, device="cuda", generator=g) * D ** -0.5).bfloat16().requires_grad_()
    w2 = (torch.randn(E, D, F, device="cuda", generator=g) * F ** -0.5).bfloat16().requires_grad_()
    return x, idx, gate, w1, w2


def timeit(fn, warm=3, it=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


def bench_impl(impl, args):
    x, idx, gate, w1, w2 = args
    dy = torch.randn(x.shape[0], w2.shape[1], device="cuda", dtype=torch.bfloat16)

    def fwd():
        with torch.no_grad():
            impl(x, idx, gate, w1, w2)

    def fwdbwd():
        y = impl(x, idx, gate, w1, w2)
        torch.autograd.backward(y, dy)
        x.grad = gate.grad = w1.grad = w2.grad = None

    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    tf = timeit(fwd)
    tfb = timeit(fwdbwd)
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
    return tf, tfb, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    comp = torch.compile(expert_swiglu_torch, dynamic=False)
    res = []
    for name in a.arms.split(","):
        S, D, E, k, F = ARMS[name](a.tokens)
        groups = E // 256 if name.startswith("gmoe") else None
        args = make(S, D, E, k, F, groups)
        flops = 2 * S * k * (D * 2 * F + F * D)
        def ours_gmm(*a_):
            expert_ops.BACKEND = "gmm"
            try:
                return expert_swiglu(*a_)
            finally:
                expert_ops.BACKEND = "triton"

        impls = [("ours_triton", expert_swiglu), ("ours_gmm", ours_gmm), ("torch_eager", expert_swiglu_torch)]
        if not a.no_compile:
            impls.append(("torch_compile", comp))
        for iname, impl in impls:
            try:
                tf, tfb, peak = bench_impl(impl, args)
                r = dict(arm=name, impl=iname, S=S, D=D, E=E, k=k, F=F, fwd_ms=tf, fwdbwd_ms=tfb,
                         fwd_tflops=flops / tf / 1e9, fwdbwd_tflops=3 * flops / tfb / 1e9, peak_extra_gib=peak)
            except Exception as ex:  # noqa: BLE001
                r = dict(arm=name, impl=iname, error=f"{type(ex).__name__}: {str(ex)[:200]}")
            print(json.dumps(r), flush=True)
            res.append(r)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
