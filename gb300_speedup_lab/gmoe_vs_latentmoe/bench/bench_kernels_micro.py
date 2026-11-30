"""Per-kernel microbench of triton_grouped kernels at the T128 GMoE-G4 shape: time, effective GB/s, TFLOPS."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moe_bench.kernels import expert_ops as eo  # noqa: E402
from moe_bench.kernels import triton_grouped as tg  # noqa: E402


def t_ms(fn, it=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


T = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
G, N, k, D, F = 4, 256, 8, 192, 192
S, E = T * G, G * N
R = S * k
torch.manual_seed(0)
x = torch.randn(S, D, device="cuda", dtype=torch.bfloat16)
loc = torch.rand(S, N, device="cuda").topk(k, -1).indices
idx = (loc + (torch.arange(S, device="cuda") % G).view(-1, 1) * N).int()
gate = torch.rand(S, k, device="cuda")
w1 = (torch.randn(E, 2 * F, D, device="cuda") * D ** -0.5).bfloat16()
w2 = (torch.randn(E, D, F, device="cuda") * F ** -0.5).bfloat16()
dy = torch.randn(S, D, device="cuda", dtype=torch.bfloat16)
perm, inv, offs = eo._route_meta(idx, E)
src = perm // k
tm = tg.build_tile_map(offs, R, 128)
h, a = tg.gather_fc1_swiglu(x, src, w1, offs, tile_map=tm)
gate_r = gate.reshape(-1)[perm].contiguous()
dh, aw, dg = tg.gather_dau_dswiglu(dy, src, w2, offs, h, gate_r, tile_map=tm)
o = tg.fc2_rows(a, w2, offs, tile_map=tm)
B = 2  # bytes / bf16
def chunked(fn):
    def w():
        tg.FULL_F = False
        try:
            return fn()
        finally:
            tg.FULL_F = True
    return w


rows = [
    ("route_meta", lambda: eo._route_meta(idx, E), 0, R * 8 * 3),
    ("tile_map", lambda: tg.build_tile_map(offs, R, 128), 0, 0),
    ("fc1_gather_swiglu", lambda: tg.gather_fc1_swiglu(x, src, w1, offs, tile_map=tm),
     2 * R * D * 2 * F, B * (R * D + R * 2 * F + R * F)),
    ("fc1_chunked", chunked(lambda: tg.gather_fc1_swiglu(x, src, w1, offs, tile_map=tm)),
     2 * R * D * 2 * F, B * (R * D + R * 2 * F + R * F)),
    ("fc2_rows", lambda: tg.fc2_rows(a, w2, offs, tile_map=tm), 2 * R * F * D, B * (R * F + R * D)),
    ("combine_fwd", lambda: eo.combine(o, inv, gate.reshape(-1), S, k, torch.bfloat16), 0, B * (R * D + S * D)),
    ("dau_dswiglu", lambda: tg.gather_dau_dswiglu(dy, src, w2, offs, h, gate_r, tile_map=tm),
     2 * R * D * F, B * (R * D + R * 2 * F * 2 + R * F)),
    ("dau_chunked", chunked(lambda: tg.gather_dau_dswiglu(dy, src, w2, offs, h, gate_r, tile_map=tm)),
     2 * R * D * F, B * (R * D + R * 2 * F * 2 + R * F)),
    ("wgrad_dw2", lambda: tg.wgrad(dy, aw, offs, E, src_a=src), 2 * R * D * F, B * (R * D + R * F)),
    ("dgrad_fc1_rows", lambda: tg.dgrad_fc1_rows(dh, w1, offs, tile_map=tm), 2 * R * 2 * F * D, B * (R * 2 * F + R * D)),
    ("wgrad_dw1", lambda: tg.wgrad(dh, x, offs, E, src_b=src), 2 * R * 2 * F * D, B * (R * 2 * F + R * D)),
    ("combine_bwd", lambda: eo.combine(o, inv, None, S, k, torch.bfloat16), 0, B * (R * D + S * D)),
]
tot = 0
print(f"T={T} S={S} R={R} E={E} D={D} F={F}")
for name, fn, fl, by in rows:
    ms = t_ms(fn)
    tot += ms
    print(f"{name:20s} {ms:7.3f} ms  {by / ms / 1e6:8.0f} GB/s  {fl / ms / 1e9:6.0f} TFLOPS")
print(f"total {tot:.3f} ms")
