"""Trainer for Dense / FG / LatentMoE / GMoE arms on FineWeb-10B GPT-2 tokens (single GPU or torchrun DDP).

Example (single GB300):
  gpu_lock.sh -- python -m moe_bench.train --config configs/s128_gmoe.json --steps 2000 \
      --out /dev/shm/moe_2611_36205/runs/gmoe_s0 --seed 0
Iso-wall-clock: ``--time-budget-s 1800`` measures step time after warmup and sets the WSD schedule length so the
run (excluding eval) ends at the budget.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time

import torch
import torch.distributed as dist

from .data import TokenStream
from .model import GPT, ModelConfig, count_params

DATA_DIR = "/home/catid/b300-training-data/b300bench-fineweb-gpt2-10b"


def wsd_lr(step, total, base, warmup_frac=0.05, decay_frac=0.2, min_ratio=0.0):
    w = max(1, int(total * warmup_frac))
    d0 = int(total * (1 - decay_frac))
    if step < w:
        return base * (step + 1) / w
    if step < d0:
        return base
    return base * (min_ratio + (1 - min_ratio) * max(0.0, (total - step) / max(1, total - d0)))


def wsd_lr_frac(frac, base, warmup_frac=0.05, decay_frac=0.2, min_ratio=0.0):
    """WSD as a function of training progress in [0, 1] (time-budget mode)."""
    frac = min(max(frac, 0.0), 1.0)
    if frac < warmup_frac:
        return base * max(frac, 1e-3) / warmup_frac
    d0 = 1.0 - decay_frac
    if frac < d0:
        return base
    return base * (min_ratio + (1 - min_ratio) * max(0.0, (1.0 - frac) / max(decay_frac, 1e-9)))


def is_router_param(name: str) -> bool:
    """Router weights of every MoE arm: LatentMoE/FG `router.weight`, GMoE `router_w` (shared-gate excluded)."""
    return name.endswith("router.weight") or name.endswith("router_w")


def param_groups(model, wd, router_wd=None, router_lr_mult=1.0, router_eps=None):
    """AdamW groups. Routers get their own group (weight decay `router_wd`, LR x `router_lr_mult`).
    router_wd=None keeps the legacy behaviour (routers decayed like every other matrix)."""
    decay, no_decay, router = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_router_param(n) and (router_wd is not None or router_lr_mult != 1.0 or router_eps is not None):
            router.append(p)
        else:
            (decay if p.ndim >= 2 and "emb" not in n else no_decay).append(p)
    groups = [dict(params=decay, weight_decay=wd, lr_mult=1.0), dict(params=no_decay, weight_decay=0.0, lr_mult=1.0)]
    if router:
        rg = dict(params=router, weight_decay=wd if router_wd is None else router_wd, lr_mult=router_lr_mult)
        if router_eps is not None:
            rg["eps"] = router_eps
        groups.append(rg)
    return groups


@torch.no_grad()
def evaluate(model, batches, device):
    if not batches:
        raise ValueError("no validation batches")
    moes = model.moe_layers()
    saved = [(m.last_counts, m.aux_loss, m.collect_stats) for m in moes]  # eval must not clobber train stats
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    try:
        for m in moes:
            m.collect_stats = False
        for x, y in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x.to(device, non_blocking=True), y.to(device, non_blocking=True))
            tot += loss.item()
            n += 1
    finally:
        model.train(was_training)
        for m, (c, a_, cs) in zip(moes, saved):
            m.last_counts, m.aux_loss, m.collect_stats = c, a_, cs
    return tot / n


def router_stats(model):
    ls = [m for m in model.moe_layers() if getattr(m, "last_pmax", None) is not None]
    if not ls:
        return {}
    extra = {}
    lr_ = [m for m in ls if getattr(m, "last_latent_rms", None) is not None]
    if lr_:
        extra["latent_rms"] = [round(float(m.last_latent_rms), 3) for m in lr_]
    g = [m for m in ls if getattr(m, "last_pmax_groups", None) is not None]
    if g:
        extra = dict(pmax_groups=[[round(float(v), 4) for v in m.last_pmax_groups] for m in g],
                     zrms_groups=[[round(float(v), 3) for v in m.last_zrms_groups] for m in g])
    return dict(**extra, pmax=[round(float(m.last_pmax), 4) for m in ls],
                entropy=round(sum(float(m.last_entropy) for m in ls) / len(ls), 3),
                bias_absmax=round(max(float(m.last_bias_absmax) for m in ls), 4))


def moe_balance_stats(model):
    vio = []
    for m in model.moe_layers():
        c = m.last_counts
        if c is None:
            continue
        c = c.float().view(-1, c.shape[-1])
        mean = c.mean(-1).clamp_min(1e-9)
        vio.append(((c.max(-1).values - mean) / mean).mean())
    return torch.stack(vio).mean().item() if vio else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--time-budget-s", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=16, help="per-GPU micro-batch (sequences)")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq", type=int, default=0, help="override cfg.seq_len")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--router-wd", type=float, default=None, help="weight decay for router weights (default: --wd)")
    ap.add_argument("--router-lr-mult", type=float, default=1.0, help="router LR multiplier (e.g. sqrt(G))")
    ap.add_argument("--adam-eps", type=float, default=1e-8, help="AdamW eps (GMoE / LongCat-Flash papers: 1e-16)")
    ap.add_argument("--router-eps", type=float, default=None, help="AdamW eps override for router weights")
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--decay-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--eval-batch-size", type=int, default=16, help="val sequences per eval batch (fixed across runs)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--override", default="", help="json dict of ModelConfig overrides")
    a = ap.parse_args(argv)

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    else:
        rank, world = 0, 1
    device = "cuda"
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfgd = json.load(open(a.config))
    if a.override:
        cfgd.update(json.loads(a.override))
    cfg = ModelConfig(**cfgd)
    if a.seq:
        cfg.seq_len = a.seq
    model = GPT(cfg).to(device)
    pc = count_params(model)
    raw = model
    if a.compile:
        model = torch.compile(model)
    if ddp:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[torch.cuda.current_device()],
                                                    broadcast_buffers=False)  # route_bias kept in sync via all-reduced counts
    opt = torch.optim.AdamW(param_groups(raw, a.wd, a.router_wd, a.router_lr_mult, a.router_eps), lr=a.lr,
                            betas=(0.9, 0.95), eps=a.adam_eps, fused=True)

    train = TokenStream(a.data_dir, "train", a.shards, cfg.seq_len, a.batch, a.seed, rank, world, device)
    val = TokenStream(a.data_dir, "val", 1, cfg.seq_len, a.eval_batch_size, 0, 0, 1, "cpu")
    val_batches = val.fixed_eval_batches(a.eval_batches)

    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.jsonl"), "w") if rank == 0 else None

    def log(d):
        if logf:
            logf.write(json.dumps(d) + "\n")
            logf.flush()
            print(json.dumps(d), flush=True)

    log(dict(event="start", cfg=cfg.to_dict(), params=pc, args=vars(a), world=world))
    time_mode = a.time_budget_s > 0
    total = -1 if time_mode else a.steps  # time mode: no step horizon at all
    tokens_per_step = a.batch * a.grad_accum * cfg.seq_len * world
    t_train = 0.0
    step = 0
    vl = float("nan")
    while time_mode or step < total:
        if time_mode:  # progress = elapsed train time / budget (no mid-run horizon change)
            lr = wsd_lr_frac(t_train / a.time_budget_s, a.lr, a.warmup_frac, a.decay_frac)
        else:
            lr = wsd_lr(step, total, a.lr, a.warmup_frac, a.decay_frac)
        for gparam in opt.param_groups:
            gparam["lr"] = lr * gparam.get("lr_mult", 1.0)
        will_log = ((step + 1) % a.log_every == 0) or step == 0
        for m in raw.moe_layers():
            m.collect_stats = will_log
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        acc_counts = None
        for micro in range(a.grad_accum):
            x, y = train.batch(step * a.grad_accum + micro)
            sync_ctx = model.no_sync() if (ddp and micro < a.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                    aux = raw.aux_loss()
                    obj = loss + (aux if aux is not None else 0.0)
                (obj / a.grad_accum).backward()
            if cfg.moe != "none" and a.grad_accum > 1:  # accumulate loads over micro-batches
                cur = [m.last_counts.clone() for m in raw.moe_layers()]
                acc_counts = cur if acc_counts is None else [p + c for p, c in zip(acc_counts, cur)]
        if acc_counts is not None:
            for m, c in zip(raw.moe_layers(), acc_counts):
                m.last_counts = c
        gn = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cfg.moe != "none":
            if ddp:
                for m in raw.moe_layers():
                    dist.all_reduce(m.last_counts)  # SUM -> global loads; identical bias update on every rank
            raw.update_moe_bias()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if step >= 3:
            t_train += dt
        step += 1
        if time_mode:
            stop = t_train >= a.time_budget_s
            if ddp:  # rank 0's clock drives every rank: identical LR schedule and identical stop step
                st = torch.tensor([t_train, float(stop)], device=device, dtype=torch.float64)
                dist.broadcast(st, src=0)
                t_train, stop = float(st[0].item()), bool(st[1].item())
            if stop:
                total = step
        if step % a.log_every == 0 or step == 1:
            log(dict(step=step, tokens=step * tokens_per_step, loss=loss.item(),
                     aux=(aux.item() if aux is not None else 0.0), lr=lr, gn=gn.item(), dt=dt,
                     tok_s=tokens_per_step / dt, train_time=t_train, maxvio=moe_balance_stats(raw),
                     mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30, **router_stats(raw)))
        if step % a.eval_every == 0 or step == total:  # (time mode: total == step only on the final step)
            vl = evaluate(raw, val_batches, device)
            log(dict(event="eval", step=step, tokens=step * tokens_per_step, val_loss=vl, train_time=t_train))
        if time_mode and step == total:
            break
    summary = dict(event="final", steps=total, tokens=total * tokens_per_step, val_loss=vl, train_time=t_train,
                   mean_step_time=t_train / max(1, total - 3), params=pc,
                   peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
    log(summary)
    if rank == 0:
        json.dump(summary, open(os.path.join(a.out, "final.json"), "w"), indent=1)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
