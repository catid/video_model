"""Inference latency: Dense-128M vs FG / LatentMoE / GMoE (~128M active) — prefill and CUDA-graph decode.

  gpu_lock.sh -- python bench/bench_inference.py --out /dev/shm/moe_2611_36205/bench/inference.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moe_bench.model import GPT, ModelConfig, count_params  # noqa: E402

CFG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def t_ms(fn, warm=3, it=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


@torch.no_grad()
def bench_arm(name, prefill_len, ctx, batches, graphs=True):
    cfg = ModelConfig(**json.load(open(os.path.join(CFG_DIR, name + ".json"))))
    torch.manual_seed(0)
    model = GPT(cfg).cuda().bfloat16().eval()
    pc = count_params(model)
    out = dict(arm=name, active_M=pc["active"] / 1e6, total_M=pc["total"] / 1e6)
    x = torch.randint(0, cfg.vocab_size, (1, prefill_len), device="cuda")
    out["prefill_ms"] = t_ms(lambda: model(x), it=10)
    out["prefill_tok_s"] = prefill_len / out["prefill_ms"] * 1e3
    for b in batches:
        caches = model.make_cache(b, ctx + 1, "cuda")
        tok = torch.randint(0, cfg.vocab_size, (b, 1), device="cuda")
        step = lambda: model(tok, caches=caches, pos=ctx)  # noqa: E731
        if graphs:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    step()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                step()
            ms = t_ms(g.replay, it=50)
        else:
            ms = t_ms(step, it=20)
        out[f"decode_B{b}_ms"] = ms
        out[f"decode_B{b}_tok_s"] = b / ms * 1e3
        del caches
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="t128_dense,t128_fg,t128_latent_a4,t128_gmoe_g4")
    ap.add_argument("--prefill", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--batches", default="1,8,64,256")
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = []
    for arm in a.arms.split(","):
        try:
            r = bench_arm(arm, a.prefill, a.ctx, [int(b) for b in a.batches.split(",")], not a.no_graphs)
        except Exception as ex:  # noqa: BLE001
            r = dict(arm=arm, error=f"{type(ex).__name__}: {str(ex)[:300]}")
        print(json.dumps(r), flush=True)
        res.append(r)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
