"""Exact millisecond-level full-step profiler for T128 (GMoE-G4, LatentMoE-a4, FG, Dense-128M).

Zero edits to moe_bench modules: instruments forward/backward scopes in-memory via thin wrappers
and correlates every CUDA kernel event back to its enclosing semantic tag (using profiler
correlation IDs + autograd sequence_nr mapping for backward GEMMs/norms).

Usage (<20s GPU burst):
  source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
  /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh -- \
    $GB300_PYTHON /home/catid/video_model/gb300_speedup_lab/gmoe_vs_latentmoe/bench/profile_t128_step.py \
      --arms t128_dense t128_gmoe_g4 t128_latent_a4 --batch 16
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import math
import os
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from moe_bench.kernels import expert_ops as eo  # noqa: E402
from moe_bench.kernels import triton_grouped as tg  # noqa: E402
from moe_bench.layers import moe_layers as ml  # noqa: E402
from moe_bench.layers import routing as rt  # noqa: E402
from moe_bench.model import GPT, ModelConfig, count_params  # noqa: E402
from moe_bench.train import param_groups  # noqa: E402


# ---------------------------------------------------------------------------
# In-memory non-invasive instrumentation (restored cleanly on exit)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _instrument_moe_ops():
    """Wrap moe_bench ops with fine-grained record_function tags without touching source files."""
    orig_route_meta = eo._route_meta
    orig_combine = eo.combine
    orig_tile_map = tg.build_tile_map
    orig_fc1 = tg.gather_fc1_swiglu
    orig_fc2 = tg.fc2_rows
    orig_dau = tg.gather_dau_dswiglu
    orig_dgrad_fc1 = tg.dgrad_fc1_rows
    orig_wgrad = tg.wgrad
    orig_topk_route = rt.topk_route
    orig_grouped_topk_route = rt.grouped_topk_route
    orig_expert_counts = rt.expert_counts
    orig_aux = rt.load_balance_aux_loss
    orig_gmoe_fwd = ml.GroupedMoE.forward
    orig_lmoe_fwd = ml.LatentMoE.forward

    def _w_route_meta(idx, e):
        with record_function("TAG::route_sort"):
            return orig_route_meta(idx, e)

    def _w_combine(o, inv, gate, s, k, out_dtype, offs=None):
        tag = "TAG::combine_fwd" if gate is not None else "TAG::combine_bwd"
        with record_function(tag):
            return orig_combine(o, inv, gate, s, k, out_dtype, offs) if offs is not None else orig_combine(o, inv, gate, s, k, out_dtype)

    def _w_tile_map(offs, r, bm):
        with record_function("TAG::tile_map"):
            return orig_tile_map(offs, r, bm)

    def _w_fc1(*args, **kwargs):
        with record_function("TAG::fc1"):
            return orig_fc1(*args, **kwargs)

    def _w_fc2(*args, **kwargs):
        with record_function("TAG::fc2"):
            return orig_fc2(*args, **kwargs)

    def _w_dau(*args, **kwargs):
        with record_function("TAG::dau_dgate"):
            return orig_dau(*args, **kwargs)

    def _w_dgrad_fc1(*args, **kwargs):
        with record_function("TAG::dgrad_fc1"):
            return orig_dgrad_fc1(*args, **kwargs)

    def _w_wgrad(a, b, offs, e, src_a=None, src_b=None, out_dtype=None):
        tag = "TAG::wgrad2" if src_a is not None else ("TAG::wgrad1" if src_b is not None else "TAG::wgrad")
        with record_function(tag):
            return orig_wgrad(a, b, offs, e, src_a=src_a, src_b=src_b, out_dtype=out_dtype)

    def _w_topk_route(*args, **kwargs):
        with record_function("TAG::topk_route"):
            return orig_topk_route(*args, **kwargs)

    def _w_grouped_topk_route(*args, **kwargs):
        with record_function("TAG::topk_route"):
            return orig_grouped_topk_route(*args, **kwargs)

    def _w_expert_counts(*args, **kwargs):
        with record_function("TAG::route_stats"):
            return orig_expert_counts(*args, **kwargs)

    def _w_aux(*args, **kwargs):
        with record_function("TAG::route_stats"):
            return orig_aux(*args, **kwargs)

    def _w_gmoe_fwd(self, x):
        # Instrumented mirror only covers the default recipe; anything else -> exact stock forward.
        if (getattr(self, "routed_scale", 1.0) != 1.0 or getattr(self, "router_zloss", 0.0) != 0.0
                or getattr(self, "router_input", "proj") != "proj"
                or (self.inner_norm is not None and getattr(self.inner_norm, "weight", None) is None)):
            return orig_gmoe_fwd(self, x)
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        t = flat.shape[0]
        with record_function("TAG::proj"):
            z = self.proj(flat)
        zdt = z.dtype
        with record_function("TAG::inner_norm_scale"):
            if self.inner_norm is not None:
                with torch.amp.autocast(x.device.type, enabled=False):
                    zf = ml._atleast_fp32(z)
                    if getattr(self, "norm_mode", "global") == "per_group":
                        zc = F.rms_norm(zf.view(-1, self.groups, self.d_sub), (self.d_sub,), eps=self.inner_norm.eps)
                        z = zc.view(-1, self.d_model) * self.inner_norm.weight.to(zf.dtype)
                    else:
                        z = F.rms_norm(zf, (self.d_model,), self.inner_norm.weight.to(zf.dtype), self.inner_norm.eps)
            z = z * self.scale
        zg = z.reshape(t, self.groups, self.d_sub)
        with record_function("TAG::router_gemm"):
            with torch.amp.autocast(x.device.type, enabled=False):
                logits = torch.einsum("tgd,gnd->tgn", zg.float(), self.router_w.float())
        fidx, gate, probs = ml.grouped_topk_route(logits, self.top_k, self.route_bias, self.score, self.norm_topk)
        with record_function("TAG::cast_z_in"):
            z_in = zg.reshape(t * self.groups, self.d_sub).to(zdt)
        with record_function("TAG::experts_call"):
            y = self.experts(z_in, fidx, gate)
        with record_function("TAG::merge"):
            y = self.merge(y.reshape(t, self.d_model))
        if self.shared is not None:
            with record_function("TAG::shared_mlp"):
                y = y + self.shared(flat)
        with record_function("TAG::route_stats"):
            counts = ml.expert_counts(fidx, self.groups * self.n).view(self.groups, self.n)
            if self.training and self.aux_coef > 0 and t > 0:
                aux = self.n * ((counts.float() / max(t, 1)) * probs.float().mean(0)).sum()
            else:
                aux = probs.new_zeros(())
            self._router_stats(probs)
            self._finish_routing_stats(aux, None, self.n, counts)
        return y.reshape(shape)

    def _w_lmoe_fwd(self, x):
        if (getattr(self, "routed_scale", 1.0) != 1.0 or getattr(self, "router_zloss", 0.0) != 0.0
                or (getattr(self, "latent_norm", None) is not None and getattr(self.latent_norm, "weight", None) is None)):
            return orig_lmoe_fwd(self, x)
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        with record_function("TAG::router_gemm"):
            with torch.amp.autocast(x.device.type, enabled=False):
                logits = F.linear(flat.float(), self.router.weight.float())
        idx, gate, probs = ml.topk_route(logits, self.top_k, self.route_bias, self.score, self.norm_topk)
        with record_function("TAG::proj"):
            lat = self.down(flat) if self.has_latent else flat
        with record_function("TAG::inner_norm_scale"):
            if self.latent_norm is not None:
                ldt = lat.dtype
                with torch.amp.autocast(x.device.type, enabled=False):
                    lf = ml._atleast_fp32(lat)
                    lat = F.rms_norm(lf, (self.latent_dim,), self.latent_norm.weight.to(lf.dtype),
                                     self.latent_norm.eps).to(ldt)
            if self.latent_scale != 1.0:
                lat = lat * self.latent_scale
        with record_function("TAG::experts_call"):
            y = self.experts(lat, idx, gate)
        with record_function("TAG::merge"):
            y = self.up(y) if self.has_latent else y
        if self.shared is not None:
            with record_function("TAG::shared_mlp"):
                sh = self.shared(flat)
                if self.shared_gate is not None:
                    with torch.amp.autocast(x.device.type, enabled=False):
                        sgate = torch.sigmoid(F.linear(flat.float(), self.shared_gate.weight.float(),
                                                       self.shared_gate.bias.float()))
                    sh = sh * sgate.to(sh.dtype)
                y = y + sh
        with record_function("TAG::route_stats"):
            counts = ml.expert_counts(idx, self.num_experts)
            aux = ml.load_balance_aux_loss(probs, idx, self.num_experts) if (self.training and self.aux_coef > 0) else probs.new_zeros(())
            self._router_stats(probs)
            self._finish_routing_stats(aux, idx, self.num_experts, counts)
        return y.reshape(shape)

    eo._route_meta = _w_route_meta
    eo.combine = _w_combine
    tg.build_tile_map = _w_tile_map
    tg.gather_fc1_swiglu = _w_fc1
    tg.fc2_rows = _w_fc2
    tg.gather_dau_dswiglu = _w_dau
    tg.dgrad_fc1_rows = _w_dgrad_fc1
    tg.wgrad = _w_wgrad
    rt.topk_route = _w_topk_route
    rt.grouped_topk_route = _w_grouped_topk_route
    rt.expert_counts = _w_expert_counts
    rt.load_balance_aux_loss = _w_aux
    ml.topk_route = _w_topk_route
    ml.grouped_topk_route = _w_grouped_topk_route
    ml.expert_counts = _w_expert_counts
    ml.load_balance_aux_loss = _w_aux
    ml.GroupedMoE.forward = _w_gmoe_fwd
    ml.LatentMoE.forward = _w_lmoe_fwd

    try:
        yield
    finally:
        eo._route_meta = orig_route_meta
        eo.combine = orig_combine
        tg.build_tile_map = orig_tile_map
        tg.gather_fc1_swiglu = orig_fc1
        tg.fc2_rows = orig_fc2
        tg.gather_dau_dswiglu = orig_dau
        tg.dgrad_fc1_rows = orig_dgrad_fc1
        tg.wgrad = orig_wgrad
        rt.topk_route = orig_topk_route
        rt.grouped_topk_route = orig_grouped_topk_route
        rt.expert_counts = orig_expert_counts
        rt.load_balance_aux_loss = orig_aux
        ml.topk_route = orig_topk_route
        ml.grouped_topk_route = orig_grouped_topk_route
        ml.expert_counts = orig_expert_counts
        ml.load_balance_aux_loss = orig_aux
        ml.GroupedMoE.forward = orig_gmoe_fwd
        ml.LatentMoE.forward = orig_lmoe_fwd


def _run_model_tagged(model: GPT, x: torch.Tensor, y: torch.Tensor):
    """Identical math to GPT.forward, with record_function around emb/attn/ffn/head/loss."""
    cos, sin = model._rope(x.shape[1], x.device)
    with record_function("TAG::emb"):
        h = model.emb(x)
    for blk in model.blocks:
        with record_function("TAG::block_norm_res"):
            xn = blk.n1(h)
        with record_function("TAG::attention"):
            ao = blk.attn(xn, cos, sin, None, 0)
        with record_function("TAG::block_norm_res"):
            h = h + ao
            xn2 = blk.n2(h)
        if isinstance(blk.ffn, ml.SwiGLUMLP):
            with record_function("TAG::dense_ffn"):
                fo = blk.ffn(xn2)
        else:
            fo = blk.ffn(xn2)
        with record_function("TAG::block_norm_res"):
            h = h + fo
    with record_function("TAG::head_loss"):
        logits = model.head(model.norm(h))
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
    return logits, loss


# ---------------------------------------------------------------------------
# Trace attribution (exact correlation + autograd sequence_nr mapping)
# ---------------------------------------------------------------------------

def _attribute_trace(trace_path: str, n_steps: int) -> dict[str, Any]:
    with open(trace_path, "r") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])

    # 1. Collect CPU TAG:: spans, CPU op events (with sequence_nr), CUDA runtime launches, and GPU kernel events.
    tag_spans = []          # (tid, ts, end, tag)
    cpu_ops = []            # (tid, ts, end, name, seq_nr)
    runtime_launches = {}   # corr_id -> (tid, ts, end, name)
    gpu_kernels = []        # (ts, dur, corr_id, name, stream)

    for ev in events:
        ph = ev.get("ph")
        if ph != "X":
            continue
        cat = ev.get("cat", "")
        name = ev.get("name", "")
        ts = ev.get("ts", 0)
        dur = ev.get("dur", 0)
        tid = ev.get("tid", 0)
        args = ev.get("args", {})

        if cat in ("user_annotation", "cpu_op") and name.startswith("TAG::"):
            tag_spans.append((tid, ts, ts + dur, name[5:]))
        if cat == "cpu_op":
            seq = args.get("Sequence number", -1)
            if seq is not None and seq >= 0:
                cpu_ops.append((tid, ts, ts + dur, name, int(seq)))
        elif cat in ("cuda_runtime", "cuda_driver"):
            corr = args.get("correlation")
            if corr is not None:
                runtime_launches[int(corr)] = (tid, ts, ts + dur, name)
        elif cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            corr = args.get("correlation", -1)
            stream = args.get("stream", 0)
            gpu_kernels.append((ts, dur, int(corr), name, stream))

    # Organize tag spans by tid, sorted by start time; innermost (smallest duration) wins on tie.
    tags_by_tid: dict[Any, list[tuple[float, float, str]]] = collections.defaultdict(list)
    for tid, s, e, tag in tag_spans:
        tags_by_tid[tid].append((s, e, tag))
    for tid in tags_by_tid:
        tags_by_tid[tid].sort(key=lambda x: (x[0], -(x[1] - x[0])))

    def find_tags(tid, ts) -> list[str]:
        """Return list of enclosing tags from outermost to innermost."""
        out = []
        for s, e, tag in tags_by_tid.get(tid, ()):
            if s <= ts <= e:
                out.append((e - s, tag))
            elif s > ts:
                break
        out.sort(key=lambda x: -x[0])  # outermost first, innermost last
        return [t for _, t in out]

    # Build sequence_nr -> forward TAG mapping from forward cpu_ops
    seq_to_fwd_tag: dict[int, str] = {}
    bwd_ops_by_tid: dict[Any, list[tuple[float, float, int, str]]] = collections.defaultdict(list)
    for tid, s, e, name, seq in cpu_ops:
        if "autograd::engine::evaluate_function:" in name:
            bwd_ops_by_tid[tid].append((s, e, seq, name))
        else:
            enclosing = find_tags(tid, s)
            # Pick innermost specific tag (skip phase tags PHASE_*)
            spec = [t for t in enclosing if not t.startswith("PHASE_") and t != "experts_call"]
            if spec and seq not in seq_to_fwd_tag:
                seq_to_fwd_tag[seq] = spec[-1]

    for tid in bwd_ops_by_tid:
        bwd_ops_by_tid[tid].sort(key=lambda x: (x[0], -(x[1] - x[0])))

    def find_bwd_seq(tid, ts) -> tuple[int, str]:
        best = (-1, "", 1e30)
        for s, e, seq, name in bwd_ops_by_tid.get(tid, ()):
            if s <= ts <= e:
                d = e - s
                if d < best[2]:
                    best = (seq, name, d)
            elif s > ts:
                break
        return best[0], best[1]

    # Attribute every GPU kernel
    bucket_us: dict[str, float] = collections.defaultdict(float)
    bucket_cnt: dict[str, int] = collections.defaultdict(int)
    top_kernels_by_bucket: dict[str, dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    all_intervals = []
    phase_intervals: dict[str, list[tuple[float, float]]] = collections.defaultdict(list)

    for ts, dur, corr, kname, _stream in gpu_kernels:
        all_intervals.append((ts, ts + dur))
        launch = runtime_launches.get(corr)
        if launch is None:
            bucket = "other_unattributed"
            phase = "unknown"
        else:
            ltid, lts, _lend, _lname = launch
            tags = find_tags(ltid, lts)
            phases = [t for t in tags if t.startswith("PHASE_")]
            phase = phases[-1] if phases else "unknown"
            spec = [t for t in tags if not t.startswith("PHASE_") and t != "experts_call"]

            if spec:
                inner = spec[-1]
                # Separate explicit expert bwd/fwd tags cleanly
                bucket = inner
                # In backward, route explicit autograd tags for dgate/perm/cast if no explicit inner tag
            elif phase == "PHASE_CLIP_OPT":
                if "clip" in tags:
                    bucket = "clip_grad"
                elif "adamw" in tags:
                    bucket = "adamw"
                elif "bias_update" in tags:
                    bucket = "bias_update"
                else:
                    bucket = "opt_other"
            else:
                # Try backward autograd sequence_nr mapping
                seq, bwd_name = find_bwd_seq(ltid, lts)
                if "expert_ffn_fwd" in bwd_name or "expert_ffn_bwd" in bwd_name:
                    # Unwrapped helper inside expert_ffn_bwd (e.g. dout cast/contiguous, perm//k, gate_r gather, dgate index_select)
                    bucket = "expert_bwd_misc_gate_cast"
                elif seq >= 0 and seq in seq_to_fwd_tag:
                    bucket = f"{seq_to_fwd_tag[seq]}_bwd"
                elif "PHASE_BWD" in phase or bwd_name:
                    bucket = "bwd_other"
                else:
                    bucket = "fwd_other"

        phase_intervals[phase].append((ts, ts + dur))
        bucket_us[bucket] += dur
        bucket_cnt[bucket] += 1
        top_kernels_by_bucket[bucket][kname] += dur

    def union_us(intervals: list[tuple[float, float]]) -> float:
        if not intervals:
            return 0.0
        intervals = sorted(intervals)
        tot = 0.0
        cur_s, cur_e = intervals[0]
        for s, e in intervals[1:]:
            if s <= cur_e:
                if e > cur_e:
                    cur_e = e
            else:
                tot += cur_e - cur_s
                cur_s, cur_e = s, e
        tot += cur_e - cur_s
        return tot

    total_gpu_busy_ms = union_us(all_intervals) / 1e3 / n_steps
    sum_kernel_ms = sum(bucket_us.values()) / 1e3 / n_steps
    total_launches = len(gpu_kernels) / n_steps

    # Roll up into clean high-level categories too
    rollup_map = {
        "router_gemm": "router_gemm",
        "router_gemm_bwd": "router_gemm",
        "topk_route": "topk_and_sort",
        "topk_route_bwd": "topk_and_sort",
        "route_sort": "topk_and_sort",
        "tile_map": "topk_and_sort",
        "route_stats": "topk_and_sort",
        "route_stats_bwd": "topk_and_sort",
        "fc1": "fc1_fwd",
        "fc2": "fc2_fwd",
        "combine_fwd": "combine_fwd",
        "dau_dgate": "dau_dswiglu_dgate",
        "wgrad2": "wgrad2",
        "wgrad1": "wgrad1",
        "dgrad_fc1": "dgrad_fc1_dX",
        "combine_bwd": "combine_bwd_dX",
        "expert_bwd_misc_gate_cast": "expert_bwd_misc",
        "proj": "proj_norm_merge",
        "proj_bwd": "proj_norm_merge",
        "inner_norm_scale": "proj_norm_scale",
        "inner_norm_scale_bwd": "proj_norm_scale",
        "cast_z_in": "proj_norm_scale",
        "cast_z_in_bwd": "proj_norm_scale",
        "merge": "proj_norm_merge",
        "merge_bwd": "proj_norm_merge",
        "shared_mlp": "shared_mlp",
        "shared_mlp_bwd": "shared_mlp",
        "dense_ffn": "dense_ffn",
        "dense_ffn_bwd": "dense_ffn",
        "attention": "attention",
        "attention_bwd": "attention",
        "block_norm_res": "block_norm_res",
        "block_norm_res_bwd": "block_norm_res",
        "emb": "emb_head_loss",
        "emb_bwd": "emb_head_loss",
        "head_loss": "emb_head_loss",
        "head_loss_bwd": "emb_head_loss",
        "clip_grad": "optimizer_clip_bias",
        "adamw": "optimizer_clip_bias",
        "bias_update": "optimizer_clip_bias",
    }
    rollup_ms: dict[str, float] = collections.defaultdict(float)
    for k, us in bucket_us.items():
        rollup_ms[rollup_map.get(k, k)] += us / 1e3 / n_steps

    return {
        "total_gpu_busy_ms": total_gpu_busy_ms,
        "sum_kernel_ms": sum_kernel_ms,
        "kernels_per_step": total_launches,
        "bucket_ms": {k: v / 1e3 / n_steps for k, v in sorted(bucket_us.items(), key=lambda kv: -kv[1])},
        "bucket_cnt": {k: v / n_steps for k, v in bucket_cnt.items()},
        "rollup_ms": dict(sorted(rollup_ms.items(), key=lambda kv: -kv[1])),
        "phase_gpu_busy_ms": {k: union_us(v) / 1e3 / n_steps for k, v in phase_intervals.items()},
        "top_kernels_by_bucket": {
            b: sorted([(kn, us / 1e3 / n_steps) for kn, us in d.items()], key=lambda kv: -kv[1])[:3]
            for b, d in top_kernels_by_bucket.items()
        },
    }


def profile_arm(arm: str, bs: int, seq_override: int, cache_dir: str, compile_flag: bool) -> dict[str, Any]:
    cfg_path = os.path.join(ROOT, "configs", f"{arm}.json")
    cfgd = json.load(open(cfg_path))
    cfg = ModelConfig(**cfgd)
    if seq_override > 0:
        cfg.seq_len = seq_override

    torch.manual_seed(0)
    model = GPT(cfg).cuda()
    pc = count_params(model)
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=1.2e-3, betas=(0.9, 0.95), eps=1e-8, fused=True)
    x = torch.randint(0, cfg.vocab_size, (bs, cfg.seq_len), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (bs, cfg.seq_len), device="cuda")

    run_model = torch.compile(model) if compile_flag else model

    def step_clean():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = run_model(x, y)
            aux = model.aux_loss()
            obj = loss + (aux if aux is not None else 0.0)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cfg.moe != "none":
            model.update_moe_bias()

    # Warmup (compiles autotuned Triton kernels too)
    for _ in range(4):
        step_clean()
    torch.cuda.synchronize()

    # 1. Exact uninstrumented steady-state wall-clock timing (phase split via CUDA events + wall time)
    n_bench = 5
    ev_start = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
    ev_fwd = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
    ev_bwd = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
    ev_clip = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
    ev_opt = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]
    ev_end = [torch.cuda.Event(enable_timing=True) for _ in range(n_bench)]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n_bench):
        ev_start[i].record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = run_model(x, y)
            aux = model.aux_loss()
            obj = loss + (aux if aux is not None else 0.0)
        ev_fwd[i].record()
        obj.backward()
        ev_bwd[i].record()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        ev_clip[i].record()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ev_opt[i].record()
        if cfg.moe != "none":
            model.update_moe_bias()
        ev_end[i].record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) / n_bench * 1e3

    def _avg_ev(a, b):
        return sum(x_.elapsed_time(y_) for x_, y_ in zip(a, b)) / len(a)

    phase_wall = {
        "wall_step_ms": wall_ms,
        "gpu_total_ev_ms": _avg_ev(ev_start, ev_end),
        "fwd_ev_ms": _avg_ev(ev_start, ev_fwd),
        "bwd_ev_ms": _avg_ev(ev_fwd, ev_bwd),
        "clip_ev_ms": _avg_ev(ev_bwd, ev_clip),
        "opt_ev_ms": _avg_ev(ev_clip, ev_opt),
        "bias_ev_ms": _avg_ev(ev_opt, ev_end),
        "tok_s": (bs * cfg.seq_len) / (wall_ms * 1e-3),
    }

    # 2. Detailed instrumented torch.profiler trace (2 steps)
    trace_path = os.path.join(cache_dir, f"trace_{arm}_bs{bs}.json")
    n_prof = 2
    with _instrument_moe_ops():
        # One warmup under hooks so no lazy init pollutes trace
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = _run_model_tagged(model, x, y)
            aux = model.aux_loss()
            obj = loss + (aux if aux is not None else 0.0)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cfg.moe != "none":
            model.update_moe_bias()
        torch.cuda.synchronize()

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
            for _ in range(n_prof):
                with record_function("TAG::PHASE_FWD"):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, loss = (run_model(x, y) if compile_flag else _run_model_tagged(model, x, y))
                        aux = model.aux_loss()
                        obj = loss + (aux if aux is not None else 0.0)
                with record_function("TAG::PHASE_BWD"):
                    obj.backward()
                with record_function("TAG::PHASE_CLIP_OPT"):
                    with record_function("TAG::clip_grad"):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    with record_function("TAG::adamw"):
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                    if cfg.moe != "none":
                        with record_function("TAG::bias_update"):
                            model.update_moe_bias()
            torch.cuda.synchronize()
        prof.export_chrome_trace(trace_path)

    attr = _attribute_trace(trace_path, n_prof)
    cpu_launch_gap_ms = max(0.0, phase_wall["wall_step_ms"] - attr["total_gpu_busy_ms"])

    # Clean up GPU memory before next arm
    del model, opt, x, y
    torch.cuda.empty_cache()

    return {
        "arm": arm,
        "batch": bs,
        "seq_len": cfg.seq_len,
        "tokens_per_step": bs * cfg.seq_len,
        "params": pc,
        "timing": phase_wall,
        "cpu_launch_idle_gap_ms": cpu_launch_gap_ms,
        "profiler": attr,
    }


def _print_report(results: list[dict[str, Any]], gpu_info: dict[str, Any]) -> None:
    print("=" * 96)
    print(f"GPU: {gpu_info['name']} | SMs={gpu_info['sms']} | CC={gpu_info['cc']} | L2={gpu_info['l2_mb']:.1f} MiB")
    print("=" * 96)

    for r in results:
        t = r["timing"]
        p = r["profiler"]
        print(
            f"\n>>> {r['arm']} (B={r['batch']}, T={r['seq_len']}, tok/step={r['tokens_per_step']}, "
            f"active={r['params']['active']/1e6:.2f}M, total={r['params']['total']/1e6:.1f}M)"
        )
        print(
            f"    WALL={t['wall_step_ms']:.2f} ms ({t['tok_s']/1e3:.1f} ktok/s) | "
            f"GPU_BUSY={p['total_gpu_busy_ms']:.2f} ms | SUM_KERN={p['sum_kernel_ms']:.2f} ms | "
            f"CPU_IDLE_GAP={r['cpu_launch_idle_gap_ms']:.2f} ms | KERNELS/STEP={p['kernels_per_step']:.0f}"
        )
        print(
            f"    PHASES (ev): fwd={t['fwd_ev_ms']:.2f} ms, bwd={t['bwd_ev_ms']:.2f} ms, "
            f"clip={t['clip_ev_ms']:.2f} ms, opt={t['opt_ev_ms']:.2f} ms, bias={t['bias_ev_ms']:.2f} ms"
        )
        print("    --- Rollup Breakdown (ms/step, % of wall) ---")
        for k, v in p["rollup_ms"].items():
            pct = 100.0 * v / t["wall_step_ms"]
            print(f"      {k:24s}: {v:7.2f} ms  ({pct:5.1f}%)")
        print("    --- Detailed Sub-Buckets (ms/step, calls/step) ---")
        for k, v in p["bucket_ms"].items():
            if v < 0.15:
                continue
            cnt = p["bucket_cnt"].get(k, 0.0)
            top = p["top_kernels_by_bucket"].get(k, [])
            top_str = ", ".join(f"{kn[:36]}={ms:.2f}" for kn, ms in top[:2])
            print(f"      {k:28s}: {v:7.2f} ms ({cnt:5.0f}x) | {top_str}")

    if len(results) >= 2:
        base = next((r for r in results if r["arm"] == "t128_dense"), results[0])
        print("\n" + "=" * 96)
        print(f"DELTA vs {base['arm']} ({base['timing']['wall_step_ms']:.2f} ms):")
        for r in results:
            if r is base:
                continue
            dw = r["timing"]["wall_step_ms"] - base["timing"]["wall_step_ms"]
            dg = r["profiler"]["total_gpu_busy_ms"] - base["profiler"]["total_gpu_busy_ms"]
            print(f"  {r['arm']:18s}: wall={r['timing']['wall_step_ms']:6.2f} ms (+{dw:5.2f} ms, {r['timing']['wall_step_ms']/base['timing']['wall_step_ms']:.2f}x) | gpu_busy={r['profiler']['total_gpu_busy_ms']:6.2f} ms (+{dg:5.2f} ms)")
        print("=" * 96)


def _bench_cuda_ms(fn, warm: int = 5, iters: int = 20) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def _graph_ms(fn, warm: int = 3, iters: int = 40) -> float:
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _out = fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def _require_gluon(gm) -> None:
    """Fail closed: never emit Gluon-labelled rows that would silently time the Triton/eager fallbacks."""
    if not gm.is_gluon_moe_available(torch.device("cuda")):
        raise RuntimeError("Blackwell sm_10x Gluon is unavailable on this device; refusing to emit Gluon-labelled rows")


def run_micro_bench() -> dict[str, Any]:
    """Head-to-head per-kernel microbench: triton_grouped vs gluon_tcgen05_moe at T128 GMoE-G4 shape."""
    from moe_bench.kernels import gluon_tcgen05_moe as gm
    _require_gluon(gm)

    T, G, N, k, D, Fdim = 32768, 4, 256, 8, 192, 192
    S, E = T * G, G * N
    R = S * k
    torch.manual_seed(0)
    x = torch.randn(S, D, device="cuda", dtype=torch.bfloat16)
    loc = torch.rand(S, N, device="cuda").topk(k, -1).indices
    idx = (loc + (torch.arange(S, device="cuda") % G).view(-1, 1) * N).int()
    gate = torch.rand(S, k, device="cuda", dtype=torch.float32)
    w1 = (torch.randn(E, 2 * Fdim, D, device="cuda") * (D ** -0.5)).bfloat16()
    w2 = (torch.randn(E, D, Fdim, device="cuda") * (Fdim ** -0.5)).bfloat16()
    dy = torch.randn(S, D, device="cuda", dtype=torch.bfloat16)

    perm, inv, offs = eo._route_meta(idx, E)
    src = (perm // k).to(torch.int32)
    slot = (perm % k).to(torch.int32)
    tm_tg = tg.build_tile_map(offs, R, 128)
    tm_gm = gm.gluon_build_tile_map(offs, R, 128)
    h, a = tg.gather_fc1_swiglu(x, src, w1, offs, tile_map=tm_tg)
    gate_r = gate.reshape(-1)[perm].contiguous()
    dh, aw, _ = tg.gather_dau_dswiglu(dy, src, w2, offs, h, gate_r, tile_map=tm_tg)

    pairs = [
        ("fc1_fwd", lambda: tg.gather_fc1_swiglu(x, src, w1, offs, tile_map=tm_tg),
         lambda: gm.gluon_gather_fc1_act(x, src, w1, offs, save_h=True, tile_map=tm_gm, act=0)),
        ("fc2+comb_tma", lambda: eo.combine(tg.fc2_rows(a, w2, offs, tile_map=tm_tg), inv, gate.reshape(-1), S, k, torch.bfloat16),
         lambda: gm.gluon_fc2_combine_fwd(a, w2, offs, src, slot, inv, gate, S, k, tile_map=tm_gm, mode="tma_combine")),
        ("fc2+comb_slot", lambda: eo.combine(tg.fc2_rows(a, w2, offs, tile_map=tm_tg), inv, gate.reshape(-1), S, k, torch.bfloat16),
         lambda: gm.gluon_fc2_combine_fwd(a, w2, offs, src, slot, inv, gate, S, k, tile_map=tm_gm, mode="slot_combine")),
        ("dau_dswiglu", lambda: tg.gather_dau_dswiglu(dy, src, w2, offs, h, gate_r, tile_map=tm_tg),
         lambda: gm.gluon_gather_dau_act_bwd(dy, src, w2, offs, h, gate_r, tile_map=tm_gm, act=0)),
        ("wgrad2_bf16", lambda: tg.wgrad(dy, aw, offs, E, src_a=src),
         lambda: gm.gluon_wgrad(dy, aw, offs, E, src_a=src, out_dtype=torch.bfloat16)),
        ("wgrad2_fp32", lambda: tg.wgrad(dy, aw, offs, E, src_a=src, out_dtype=torch.float32),
         lambda: gm.gluon_wgrad(dy, aw, offs, E, src_a=src, out_dtype=torch.float32)),
        ("dgrad1+comb_tma", lambda: eo.combine(tg.dgrad_fc1_rows(dh, w1, offs, tile_map=tm_tg), inv, None, S, k, torch.bfloat16),
         lambda: gm.gluon_dgrad_fc1_combine_bwd(dh, w1, offs, src, slot, inv, S, k, tile_map=tm_gm, mode="tma_combine")),
        ("dgrad1+comb_slot", lambda: eo.combine(tg.dgrad_fc1_rows(dh, w1, offs, tile_map=tm_tg), inv, None, S, k, torch.bfloat16),
         lambda: gm.gluon_dgrad_fc1_combine_bwd(dh, w1, offs, src, slot, inv, S, k, tile_map=tm_gm, mode="slot_combine")),
        ("wgrad1_bf16", lambda: tg.wgrad(dh, x, offs, E, src_b=src),
         lambda: gm.gluon_wgrad(dh, x, offs, E, src_b=src, out_dtype=torch.bfloat16)),
        ("wgrad1_fp32", lambda: tg.wgrad(dh, x, offs, E, src_b=src, out_dtype=torch.float32),
         lambda: gm.gluon_wgrad(dh, x, offs, E, src_b=src, out_dtype=torch.float32)),
    ]

    print("\n" + "=" * 96)
    print(f"PILLAR 2 MICROBENCH — T128 GMoE-G4 (T={T}, S={S}, R={R}, E={E}, D={D}, F={Fdim}, SwiGLU)")
    print("=" * 96)
    out: dict[str, Any] = {}
    for name, fn_base, fn_gluon in pairs:
        ms_b = _bench_cuda_ms(fn_base)
        ms_g = _bench_cuda_ms(fn_gluon)
        sp = ms_b / max(ms_g, 1e-9)
        out[name] = {"base_ms": ms_b, "gluon_ms": ms_g, "speedup": sp, "delta_12L_ms": (ms_b - ms_g) * 12}
        print(f"  {name:18s} | base={ms_b:6.3f} ms | gluon={ms_g:6.3f} ms | {sp:5.2f}x | 12L delta={((ms_b - ms_g) * 12):+6.2f} ms")

    # Also benchmark W_proj -> RMSNorm * sqrt(G) fwd + bwd at T=32768, D=768
    xp = torch.randn(T, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wp = (torch.randn(768, 768, device="cuda", dtype=torch.bfloat16) * (768 ** -0.5)).detach().requires_grad_()
    nw = torch.ones(768, device="cuda", dtype=torch.float32, requires_grad=True)
    g_zf = torch.randn(T, 768, device="cuda", dtype=torch.float32)
    g_zb = torch.randn(T, 768, device="cuda", dtype=torch.bfloat16)

    def _proj_eager():
        xp.grad = wp.grad = nw.grad = None
        z = F.linear(xp, wp)
        zf = F.rms_norm(z.float(), (768,), nw, 1e-6) * 2.0
        zb = zf.to(torch.bfloat16)
        torch.autograd.backward((zf, zb), (g_zf, g_zb))

    def _proj_gluon():
        xp.grad = wp.grad = nw.grad = None
        zf, zb = gm.gluon_proj_rmsnorm_scale(xp, wp, nw, 2.0, 1e-6)
        torch.autograd.backward((zf, zb), (g_zf, g_zb))

    ms_pe = _bench_cuda_ms(_proj_eager, warm=4, iters=15)
    ms_pg = _bench_cuda_ms(_proj_gluon, warm=4, iters=15)
    out["proj_rmsnorm_768_fb"] = {"base_ms": ms_pe, "gluon_ms": ms_pg, "speedup": ms_pe / ms_pg, "delta_12L_ms": (ms_pe - ms_pg) * 12}
    print(f"  {'proj_rmsnorm_fb':18s} | base={ms_pe:6.3f} ms | gluon={ms_pg:6.3f} ms | {ms_pe/ms_pg:5.2f}x | 12L delta={((ms_pe - ms_pg) * 12):+6.2f} ms")
    return out


def run_step_bench(bs: int = 16) -> dict[str, Any]:
    """Full 12-layer T128 step wall-clock: Stock vs Pillar 2 Gluon vs Gluon + fused_router_sort (+ compile)."""
    from moe_bench.kernels import fused_router_sort as frs
    from moe_bench.kernels import gluon_tcgen05_moe as gm
    _require_gluon(gm)

    print("\n" + "=" * 96)
    print(f"FULL T128 12-LAYER STEP BENCHMARK (B={bs}, T=2048 -> {bs*2048} tok/step)")
    print("=" * 96)
    res: dict[str, Any] = {}

    def _time_arm(arm: str, variant: str, use_compile: bool) -> float:
        cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", f"{arm}.json"))))
        torch.manual_seed(0)
        model = GPT(cfg).cuda()
        opt = torch.optim.AdamW(param_groups(model, 0.1), lr=1.2e-3, betas=(0.9, 0.95), eps=1e-8, fused=True)
        x = torch.randint(0, cfg.vocab_size, (bs, cfg.seq_len), device="cuda")
        y = torch.randint(0, cfg.vocab_size, (bs, cfg.seq_len), device="cuda")

        orig_gmoe = ml.GroupedMoE.forward
        orig_lmoe = ml.LatentMoE.forward
        orig_exp = ml.RoutedExperts.forward

        if variant in ("gluon", "gluon_frs"):
            use_frs = (variant == "gluon_frs")

            def _exp_gluon(self, x_, idx_, gate_, route_=None):
                w1, w2 = self.w1, self.w2
                if x_.is_cuda and torch.is_autocast_enabled("cuda"):
                    dt = torch.get_autocast_dtype("cuda")
                    x_, w1, w2 = x_.to(dt), w1.to(dt), w2.to(dt)
                elif w1.dtype != x_.dtype:
                    w1, w2 = w1.to(x_.dtype), w2.to(x_.dtype)
                return gm.gluon_expert_ffn(x_, idx_, gate_, w1, w2, gm.ACTS[self.act], route=route_)

            def _gmoe_gluon(self, x_):
                # Fail safe: features this patched forward does not mirror -> stock forward (exact semantics)
                if (getattr(self, "routed_scale", 1.0) != 1.0 or getattr(self, "norm_mode", "global") != "global"
                        or getattr(self, "router_input", "proj") != "proj" or getattr(self, "score", "softmax") != "softmax"
                        or getattr(self, "router_zloss", 0.0) != 0.0
                        or (self.inner_norm is not None and getattr(self.inner_norm, "weight", None) is None)):
                    return orig_gmoe(self, x_)
                shape = x_.shape
                flat = x_.reshape(-1, shape[-1])
                t = flat.shape[0]
                if self.inner_norm is not None:
                    z_fp32, z_bf16 = gm.gluon_proj_rmsnorm_scale(flat, self.proj.weight, self.inner_norm.weight, self.scale, self.inner_norm.eps)
                else:
                    z_bf16 = self.proj(flat) * self.scale
                    z_fp32 = z_bf16.float()
                zg = z_fp32.reshape(t, self.groups, self.d_sub)
                with torch.amp.autocast(x_.device.type, enabled=False):
                    logits = torch.einsum("tgd,gnd->tgn", zg, self.router_w.float())
                rr = None
                if use_frs:
                    rr = frs.fused_grouped_topk_route(logits, self.top_k, bias=self.route_bias, norm_topk=self.norm_topk,
                                                      with_stats=True, compute_sort=True)
                    fidx, gate = rr["flat_idx"], rr["gate"]
                    counts = rr["counts"].to(torch.int64)
                    probs_mean = rr["probs_mean"]
                    aux = (self.n * ((counts.float() / max(t, 1)) * probs_mean).sum()) if (self.training and self.aux_coef > 0 and t > 0) else gate.new_zeros(())
                else:
                    fidx, gate, probs = ml.grouped_topk_route(logits, self.top_k, self.route_bias, self.score, self.norm_topk)
                    counts = ml.expert_counts(fidx, self.groups * self.n).view(self.groups, self.n)
                    aux = (self.n * ((counts.float() / max(t, 1)) * probs.float().mean(0)).sum()) if (self.training and self.aux_coef > 0 and t > 0) else probs.new_zeros(())
                if rr is not None:
                    out_y = _exp_gluon(self.experts, z_bf16.reshape(t * self.groups, self.d_sub), fidx, gate, route_=rr)
                else:
                    out_y = self.experts(z_bf16.reshape(t * self.groups, self.d_sub), fidx, gate)
                out_y = self.merge(out_y.reshape(t, self.d_model))
                if self.shared is not None:
                    out_y = out_y + self.shared(flat)
                self._finish_routing_stats(aux, None, self.n, counts)
                return out_y.reshape(shape)

            def _lmoe_gluon(self, x_):
                if (getattr(self, "routed_scale", 1.0) != 1.0 or getattr(self, "score", "softmax") != "softmax"
                        or getattr(self, "router_zloss", 0.0) != 0.0
                        or (getattr(self, "latent_norm", None) is not None and getattr(self.latent_norm, "weight", None) is None)):
                    return orig_lmoe(self, x_)
                shape = x_.shape
                flat = x_.reshape(-1, shape[-1])
                t = flat.shape[0]
                with torch.amp.autocast(x_.device.type, enabled=False):
                    logits = F.linear(flat.float(), self.router.weight.float())
                rr = None
                if use_frs:
                    rr = frs.fused_topk_route(logits, self.top_k, bias=self.route_bias, norm_topk=self.norm_topk,
                                              with_stats=True, compute_sort=True)
                    idx_, gate = rr["idx"], rr["gate"]
                    counts = rr["counts"].to(torch.int64)
                    probs_mean = rr["probs_mean"]
                    aux = (self.num_experts * ((counts.float() / max(t, 1)) * probs_mean).sum()) if (self.training and self.aux_coef > 0 and t > 0) else gate.new_zeros(())
                else:
                    idx_, gate, probs = ml.topk_route(logits, self.top_k, self.route_bias, self.score, self.norm_topk)
                    counts = ml.expert_counts(idx_, self.num_experts)
                    aux = ml.load_balance_aux_loss(probs, idx_, self.num_experts) if (self.training and self.aux_coef > 0) else probs.new_zeros(())
                lat = self.down(flat) if self.has_latent else flat
                if getattr(self, "latent_norm", None) is not None:
                    ldt = lat.dtype
                    with torch.amp.autocast(x_.device.type, enabled=False):
                        lat = F.rms_norm(lat.float(), (self.latent_dim,), self.latent_norm.weight.float(), self.latent_norm.eps).to(ldt)
                if getattr(self, "latent_scale", 1.0) != 1.0:
                    lat = lat * self.latent_scale
                if rr is not None:
                    out_y = _exp_gluon(self.experts, lat, idx_, gate, route_=rr)
                else:
                    out_y = self.experts(lat, idx_, gate)
                out_y = self.up(out_y) if self.has_latent else out_y
                if self.shared is not None:
                    sh = self.shared(flat)
                    if getattr(self, "shared_gate", None) is not None:
                        with torch.amp.autocast(x_.device.type, enabled=False):
                            sg = torch.sigmoid(F.linear(flat.float(), self.shared_gate.weight.float(), self.shared_gate.bias.float()))
                        sh = sh * sg.to(sh.dtype)
                    out_y = out_y + sh
                self._finish_routing_stats(aux, idx_, self.num_experts, counts)
                return out_y.reshape(shape)

            ml.RoutedExperts.forward = _exp_gluon
            ml.GroupedMoE.forward = _gmoe_gluon
            ml.LatentMoE.forward = _lmoe_gluon

        try:
            run_m = torch.compile(model) if use_compile else model

            def _step():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = run_m(x, y)
                    aux = model.aux_loss()
                    obj = loss + (aux if aux is not None else 0.0)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if cfg.moe != "none":
                    model.update_moe_bias()

            ms = _bench_cuda_ms(_step, warm=4, iters=6)
        finally:
            ml.GroupedMoE.forward = orig_gmoe
            ml.LatentMoE.forward = orig_lmoe
            ml.RoutedExperts.forward = orig_exp
            del model, opt, x, y
            torch.cuda.empty_cache()
        return ms

    plan = [
        ("t128_dense", "stock", False),
        ("t128_dense", "stock", True),
        ("t128_gmoe_g4", "stock", False),
        ("t128_gmoe_g4", "stock", True),
        ("t128_gmoe_g4", "gluon", False),
        ("t128_gmoe_g4", "gluon", True),
        ("t128_gmoe_g4", "gluon_frs", False),
        ("t128_gmoe_g4", "gluon_frs", True),
        ("t128_latent_a4", "stock", False),
        ("t128_latent_a4", "stock", True),
        ("t128_latent_a4", "gluon", False),
        ("t128_latent_a4", "gluon", True),
        ("t128_latent_a4", "gluon_frs", False),
        ("t128_latent_a4", "gluon_frs", True),
    ]
    for arm, var, comp in plan:
        ms = _time_arm(arm, var, comp)
        key = f"{arm}__{var}{'_compile' if comp else ''}"
        tok_s = (bs * 2048) / (ms * 1e-3)
        res[key] = {"step_ms": ms, "tok_s": tok_s}
        print(f"  {key:36s} | {ms:7.2f} ms/step | {tok_s/1e3:6.1f} ktok/s")
    return res


def run_infer_bench() -> dict[str, Any]:
    """Pillar 3 Inference Parity: Dense-128M vs triton_grouped vs expert_resident_infer_fwd (CUDA graphs)."""
    from moe_bench.kernels import fused_router_sort as frs
    from moe_bench.kernels import gluon_tcgen05_moe as gm
    _require_gluon(gm)

    print("\n" + "=" * 96)
    print("PILLAR 3 INFERENCE PARITY BENCHMARK (CUDA GRAPHS)")
    print("=" * 96)
    out: dict[str, Any] = {"video_corrgdn2": {}, "text_t128": {}}

    # 1. CorrGDN2-128M 7 MoE blocks + 1 dense block (D=1024, ReLU^2) across 512^2 / 640^2 / 1080p
    D_VID = 1024
    for rname, T in [("512sq", 1028), ("640sq", 1604), ("1080p", 8100)]:
        torch.manual_seed(0)
        x = torch.randn(T, D_VID, device="cuda", dtype=torch.bfloat16)
        # Dense-128M single FFN block (d_ff=5376, ReLU^2)
        dw1 = (torch.randn(5376, D_VID, device="cuda") * 0.02).bfloat16()
        dw2 = (torch.randn(D_VID, 5376, device="cuda") * 0.02).bfloat16()
        dense_1b_ms = _graph_ms(lambda: F.linear(torch.relu(F.linear(x, dw1)).square(), dw2))

        # GMoE-G4-FS (G=4, N=256, M=32 -> 128 active experts, k=12, d_sub=256, d_e=256, I_s=1152)
        G, N, M, k, ds, de, i_s = 4, 256, 32, 12, 256, 256, 1152
        proj = (torch.randn(D_VID, D_VID, device="cuda") * 0.02).bfloat16()
        merge = (torch.randn(D_VID, D_VID, device="cuda") * 0.02).bfloat16()
        nw = torch.ones(D_VID, device="cuda", dtype=torch.float32)
        rw = (torch.randn(G, N, ds, device="cuda") * 0.02).float()
        ew1 = (torch.randn(G * N, de, ds, device="cuda") * 0.02).bfloat16()
        ew2 = (torch.randn(G * N, ds, de, device="cuda") * 0.02).bfloat16()
        sw1 = (torch.randn(i_s, D_VID, device="cuda") * 0.02).bfloat16()
        sw2 = (torch.randn(D_VID, i_s, device="cuda") * 0.02).bfloat16()

        def _gmoe_fs_triton():
            sh = F.linear(torch.relu(F.linear(x, sw1)).square(), sw2)
            z = F.linear(x, proj)
            zf = F.rms_norm(z.float(), (D_VID,), nw, 1e-6) * math.sqrt(G)
            logits = torch.einsum("tgd,gnd->tgn", zf.view(T, G, ds), rw).view(1, T, G, N)
            r = frs.fused_gmoe_fs_route(logits, M, k, compute_sort=True, sort_compact=True)
            w1a = frs.gather_active_expert_weights(ew1, r["active_experts"], N)
            w2a = frs.gather_active_expert_weights(ew2, r["active_experts"], N)
            zs = zf.to(torch.bfloat16).reshape(T * G, ds)
            tm = tg.build_tile_map(r["offs"], T * G * k, 128)
            _, a_ = tg.gather_fc1_swiglu(zs, r["sorted_tok"], w1a, r["offs"], save_h=False, tile_map=tm, act=1)
            o_ = tg.fc2_rows(a_, w2a, r["offs"], tile_map=tm)
            y_ = eo.combine(o_, r["inv"], r["gate"].reshape(-1), T * G, k, torch.bfloat16)
            return F.linear(y_.reshape(T, D_VID), merge) + sh

        def _gmoe_fs_gluon():
            sh = F.linear(torch.relu(F.linear(x, sw1)).square(), sw2)
            zf, zb = gm.gluon_proj_rmsnorm_scale(x, proj, nw, math.sqrt(G), 1e-6)
            logits = torch.einsum("tgd,gnd->tgn", zf.view(T, G, ds), rw).view(1, T, G, N)
            r = frs.fused_gmoe_fs_route(logits, M, k, compute_sort=True, sort_compact=True)
            y_ = gm.expert_resident_infer_fwd(
                zb.reshape(T * G, ds), None, r["gate"], ew1, ew2, act=1,
                route=r, active_experts=r["active_experts"], experts_per_group=N,
            )
            return F.linear(y_.reshape(T, D_VID), merge) + sh

        with torch.no_grad():
            tg_1b_ms = _graph_ms(_gmoe_fs_triton)
            gm_1b_ms = _graph_ms(_gmoe_fs_gluon)

        # 8-block CorrGDN2-128M FFN stack = 1 dense + 7 MoE (vs 8 dense)
        dense_8b = dense_1b_ms * 8
        tg_8b = dense_1b_ms + tg_1b_ms * 7
        gm_8b = dense_1b_ms + gm_1b_ms * 7
        out["video_corrgdn2"][rname] = {
            "T": T, "dense_8b_ms": dense_8b, "gmoe_fs_triton_8b_ms": tg_8b, "gmoe_fs_gluon_8b_ms": gm_8b,
            "triton_vs_dense": tg_8b / dense_8b, "gluon_vs_dense": gm_8b / dense_8b, "gluon_vs_triton": tg_8b / gm_8b,
        }
        print(
            f"  CorrGDN2 {rname:5s} (T={T:4d}) | Dense-128M={dense_8b:.3f} ms | "
            f"GMoE-FS Triton={tg_8b:.3f} ms ({tg_8b/dense_8b:.2f}x) | "
            f"GMoE-FS Gluon={gm_8b:.3f} ms ({gm_8b/dense_8b:.2f}x vs Dense, {tg_8b/gm_8b:.2f}x vs Triton)"
        )

    # 2. T128 E=1024 routed-expert inference (B=1/8/64 decode + 2048 prefill)
    G, N, k, D, Fdim = 4, 256, 8, 192, 192
    E = G * N
    w1 = (torch.randn(E, 2 * Fdim, D, device="cuda") * (D ** -0.5)).bfloat16()
    w2 = (torch.randn(E, D, Fdim, device="cuda") * (Fdim ** -0.5)).bfloat16()
    for tag, T in [("decode_B1", 1), ("decode_B8", 8), ("decode_B64", 64), ("prefill_2048", 2048)]:
        S = T * G
        x_t = torch.randn(S, D, device="cuda", dtype=torch.bfloat16)
        loc = torch.rand(S, N, device="cuda").topk(k, -1).indices
        idx = (loc + (torch.arange(S, device="cuda") % G).view(-1, 1) * N).int()
        gate = torch.rand(S, k, device="cuda", dtype=torch.float32)
        _, src_t, slot_t, inv_t, offs_t, _ = frs.fused_counting_sort_route_meta(idx, E)
        route = {"sorted_tok": src_t, "sorted_slot": slot_t, "inv": inv_t, "offs": offs_t}

        def _t128_triton():
            tm = tg.build_tile_map(route["offs"], S * k, 128)
            _, a_ = tg.gather_fc1_swiglu(x_t, route["sorted_tok"], w1, route["offs"], save_h=False, tile_map=tm, act=0)
            o_ = tg.fc2_rows(a_, w2, route["offs"], tile_map=tm)
            return eo.combine(o_, route["inv"], gate.reshape(-1), S, k, torch.bfloat16)

        def _t128_gluon():
            return gm.expert_resident_infer_fwd(x_t, None, gate, w1, w2, act=0, route=route)

        with torch.no_grad():
            ms_tg = _graph_ms(_t128_triton)
            ms_gm = _graph_ms(_t128_gluon)
        out["text_t128"][tag] = {"triton_ms": ms_tg, "gluon_ms": ms_gm, "speedup": ms_tg / ms_gm}
        print(f"  T128 {tag:12s} (S={S:4d}) | Triton={ms_tg:.4f} ms/L | Gluon={ms_gm:.4f} ms/L | {ms_tg/ms_gm:.2f}x (12L: {ms_tg*12:.3f} -> {ms_gm*12:.3f} ms)")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["profile", "micro", "step", "infer", "all_bench"], default="profile")
    ap.add_argument("--arms", nargs="+", default=["t128_dense", "t128_gmoe_g4", "t128_latent_a4"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=0)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--cache-dir", default="/dev/shm/moe_2611_36205/gluon_cache/profile_t128")
    ap.add_argument("--out", default="/dev/shm/moe_2611_36205/gluon_cache/profile_t128/summary.json")
    args = ap.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "name": props.name,
        "sms": props.multi_processor_count,
        "cc": f"{props.major}.{props.minor}",
        "l2_mb": props.L2_cache_size / (1024 * 1024),
        "total_mem_gib": props.total_memory / (1024 ** 3),
    }

    payload: dict[str, Any] = {"gpu": gpu_info, "mode": args.mode}
    if args.mode == "profile":
        results = [profile_arm(arm, args.batch, args.seq, args.cache_dir, args.compile) for arm in args.arms]
        _print_report(results, gpu_info)
        payload["results"] = results
    else:
        if args.mode in ("micro", "all_bench"):
            payload["micro"] = run_micro_bench()
        if args.mode in ("infer", "all_bench"):
            payload["infer"] = run_infer_bench()
        if args.mode in ("step", "all_bench"):
            payload["step"] = run_step_bench(args.batch)

    if args.out:
        out_dir = os.path.dirname(args.out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved JSON summary to {args.out}")


if __name__ == "__main__":
    main()
