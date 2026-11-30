"""torch.profiler kernel breakdown of one fwd+bwd of the routed-expert op at a T128 shape."""
import os
import sys

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench_expert_op import ARMS, make  # noqa: E402
from moe_bench.kernels.expert_ops import expert_swiglu  # noqa: E402

arm = sys.argv[1] if len(sys.argv) > 1 else "gmoe_g4_4x256x8_d192"
T = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
S, D, E, k, F = ARMS[arm](T)
args = make(S, D, E, k, F, E // 256 if arm.startswith("gmoe") else None)
x, idx, gate, w1, w2 = args
dy = torch.randn(S, D, device="cuda", dtype=torch.bfloat16)


def step():
    y = expert_swiglu(x, idx, gate, w1, w2)
    torch.autograd.backward(y, dy)
    x.grad = gate.grad = w1.grad = w2.grad = None


for _ in range(3):
    step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        step()
    torch.cuda.synchronize()
print(arm, S, D, E, k, F)
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70))
