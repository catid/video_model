"""Profile one full T128 training step (fwd+bwd+opt) per arm: top CUDA kernels + step time."""
import json
import os
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moe_bench.model import GPT, ModelConfig  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True  # same as train.py
arm = sys.argv[1]
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
cfg = ModelConfig(**json.load(open(os.path.join(os.path.dirname(__file__), "..", "configs", arm + ".json"))))
model = GPT(cfg).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
x = torch.randint(0, cfg.vocab_size, (bs, cfg.seq_len), device="cuda")


def step():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss = model(x, x)
        aux = model.aux_loss()
        obj = loss + (aux if aux is not None else 0)
    obj.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    model.update_moe_bias()


for _ in range(5):
    step()
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(5):
    step()
torch.cuda.synchronize()
print(arm, "step_ms", (time.perf_counter() - t) / 5 * 1e3, "tok/s", 5 * bs * cfg.seq_len / (time.perf_counter() - t))
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(3):
        step()
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=60))
