"""Steady-state training step time per arm (bf16 autocast, fused AdamW, bias update) -> iso-wall-clock conversion.

  gpu_lock.sh -- python bench/bench_step_time.py --out /dev/shm/moe_2611_36205/bench/step_time.json
"""
import argparse
import gc
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moe_bench.model import GPT, ModelConfig, count_params  # noqa: E402

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def bench(arm, bs, warm, iters):
    cfg = ModelConfig(**json.load(open(os.path.join(CFG, arm + ".json"))))
    torch.manual_seed(0)
    model = GPT(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    x = torch.randint(0, cfg.vocab_size, (bs, cfg.seq_len), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, x)
            aux = model.aux_loss()
            obj = loss + (aux if aux is not None else 0)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.update_moe_bias()

    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        step()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort()
    med = ts[len(ts) // 2]
    pc = count_params(model)
    out = dict(arm=arm, step_ms_median=med * 1e3, step_ms_min=ts[0] * 1e3, tok_s=bs * cfg.seq_len / med,
               peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30, active_M=pc["active"] / 1e6,
               total_M=pc["total"] / 1e6)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="t128_dense,t128_fg,t128_latent_a4,t128_latent_a4_aligned,t128_gmoe_g4,"
                                      "t128_gmoe_g4_noscale")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--warm", type=int, default=6)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    res = []
    for arm in a.arms.split(","):
        r = bench(arm, a.batch, a.warm, a.iters)
        print(json.dumps(r), flush=True)
        res.append(r)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
