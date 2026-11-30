"""CUDA-graph inference latency / HBM parity: Dense-128M vs LatentMoE vs GMoE vs GMoE-FS (+ router microbench).

Modes
  --dry-run          CPU, $0: exact param budgets (meta device) vs SPEC tables, per-frame expert-byte roofline,
                     tiny-dim fused-vs-eager forward parity for every arm.  Prints "DRY-RUN OK".
  --mode router      eager (routing.py + expert_ops._route_meta) vs fused (fused_router_sort) router+sort,
                     inference (CUDA graph) and training fwd+bwd, for T128 text and CorrGDN2-128M video regimes.
  --mode video       CorrGDN2-128M FFN stack (D=1024, L=8; block 0 dense, blocks 1-7 MoE ReLU^2), single frame,
                     512^2 (1028 tok) / 640^2 (1604 tok) / 1080p (8100 tok), CUDA graph, eager vs fused path.
  --mode text        T128 GPT (moe_bench.model) CUDA-graph decode B=1/8/64 + 2k prefill, stock vs fused MoE forward.

  gpu_lock.sh -- python bench_infer_parity.py --mode all --out /dev/shm/moe_2611_36205/bench/infer_parity.json

The video stack isolates the FFN/MoE part of CorrGDN2-128M (mixers are identical across arms, so they shift every
arm by the same constant); `ffn_parity_vs_dense` is therefore the MoE-attributable latency ratio.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from moe_bench.kernels import fused_router_sort as frs  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
D_VIDEO = 1024
L_VIDEO = 8
VIDEO_TOKENS = {"512sq": 1028, "640sq": 1604, "1080p": 8100}
SPEC_ACTIVE_M = 128.23
SPEC_TOTAL_B = {"latent_a4_n128": 0.554, "gmoe_g4_n128": 0.554, "gmoe_g4_n256": 1.02, "gmoe_g4_fs_n128": 0.554,
                "gmoe_g4_fs_n256": 1.02, "gmoe_g4_fs_n512": 1.97, "gmoe_g4_fs_n1024": 3.85}

# name -> (kind, kwargs).  I_s solved for iso-active 128.23M (SPEC_VIDEO_MOE.md section 3 / 8.2).
VIDEO_ARMS = {
    "dense": ("dense", dict(d_ff=5376)),
    "latent_a4_n128": ("latent", dict(n=512, k=48, lat=256, d_e=256, i_s=1792)),
    "gmoe_g4_n128": ("gmoe", dict(g=4, n=128, k=12, d_e=256, i_s=1216)),
    "gmoe_g4_n256": ("gmoe", dict(g=4, n=256, k=12, d_e=256, i_s=1152)),
    "gmoe_g4_fs_n128": ("gmoe_fs", dict(g=4, n=128, k=12, d_e=256, i_s=1216, m=32)),
    "gmoe_g4_fs_n256": ("gmoe_fs", dict(g=4, n=256, k=12, d_e=256, i_s=1152, m=32)),
    "gmoe_g4_fs_n512": ("gmoe_fs", dict(g=4, n=512, k=12, d_e=256, i_s=1024, m=32)),
    "gmoe_g4_fs_n1024": ("gmoe_fs", dict(g=4, n=1024, k=12, d_e=256, i_s=768, m=32)),
}


# =============================================================================================== expert backends


def _experts_ref(x, idx, gate, w1, w2):
    """Pure-torch ReLU^2 experts (CPU / dry-run): out[s] = sum_j gate[s,j] * W2_e relu(W1_e x_s)^2."""
    s, k = idx.shape
    e = w1.shape[0]
    out = torch.zeros(s, w2.shape[1], device=x.device, dtype=torch.float32)
    flat = idx.reshape(-1).long()
    src = torch.arange(s, device=x.device).repeat_interleave(k)
    gf = gate.reshape(-1).float()
    for ex in range(e):
        sel = (flat == ex).nonzero().squeeze(-1)
        if sel.numel() == 0:
            continue
        h = torch.relu(x[src[sel]].float() @ w1[ex].float().t()).square()
        out.index_add_(0, src[sel], (h @ w2[ex].float().t()) * gf[sel, None])
    return out.to(x.dtype)


def _experts_eager(x, idx, gate, w1, w2):
    """Stock path: moe_bench expert op (argsort route meta inside)."""
    if not x.is_cuda:
        return _experts_ref(x, idx, gate, w1, w2)
    from moe_bench.kernels.expert_ops import ACTS, expert_ffn
    return expert_ffn(x, idx, gate, w1, w2, ACTS["relu2"])


def _experts_presorted(x, gate, w1, w2, route):
    """Fused path: counting-sort metadata from fused_router_sort feeds triton_grouped fc1/fc2 + combine."""
    if not x.is_cuda:
        raise RuntimeError("presorted path is CUDA only")
    from moe_bench.kernels.expert_ops import combine
    from moe_bench.kernels.triton_grouped import build_tile_map, fc2_rows, gather_fc1_swiglu
    s, k = gate.shape
    r = s * k
    tm = build_tile_map(route["offs"], r, 128)
    _, a = gather_fc1_swiglu(x, route["sorted_tok"], w1, route["offs"], save_h=False, tile_map=tm, act=1)
    o = fc2_rows(a, w2, route["offs"], tile_map=tm)
    return combine(o, route["inv"], gate.reshape(-1).contiguous(), s, k, x.dtype)


# =============================================================================================== video FFN arms


def _gmoe_fs_oracle(logits_4d: torch.Tensor, frame_m: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent pure-PyTorch GMoE-FS oracle (`torch.softmax` + global-ID-tie-break stable sort)."""
    bf, tf, g, n = logits_4d.shape
    dev = logits_4d.device
    p = torch.softmax(logits_4d.float(), dim=-1)
    pbar = p.mean(dim=1)  # [Bf, G, N]
    active = torch.sort(pbar, dim=-1, descending=True, stable=True).indices[..., :frame_m]  # [Bf, G, M]
    a_exp = active.unsqueeze(1).expand(bf, tf, g, frame_m)
    p_sub = p.gather(-1, a_exp)
    order = torch.argsort(a_exp, dim=-1, stable=True)
    top_r = torch.sort(p_sub.gather(-1, order), dim=-1, descending=True, stable=True).indices[..., :k]
    top_m = order.gather(-1, top_r)
    loc_e = a_exp.gather(-1, top_m)
    gate = p_sub.gather(-1, top_m)
    goff = (torch.arange(g, device=dev, dtype=torch.int64) * n).view(1, 1, g, 1)
    return (loc_e + goff).to(torch.int32).reshape(bf * tf * g, k), gate.reshape(bf * tf * g, k)


def _relu2_ffn(x, w1, w2):
    return F.linear(torch.relu(F.linear(x, w1)).square(), w2)


class VideoFFN(nn.Module):
    """One CorrGDN2-128M block FFN (dense or MoE), inference only.  forward(x [T, D], path) -> [T, D]."""

    def __init__(self, kind: str, d: int = D_VIDEO, **kw):
        super().__init__()
        self.kind, self.d, self.kw = kind, d, kw
        std = 0.02
        p = lambda *shape: nn.Parameter(torch.randn(*shape) * std)  # noqa: E731
        if kind == "dense":
            self.w1, self.w2 = p(kw["d_ff"], d), p(d, kw["d_ff"])
            return
        self.sw1, self.sw2 = p(kw["i_s"], d), p(d, kw["i_s"])
        if kind == "latent":
            self.router = p(kw["n"], d)
            self.down, self.up = p(kw["lat"], d), p(d, kw["lat"])
            self.ew1, self.ew2 = p(kw["n"], kw["d_e"], kw["lat"]), p(kw["n"], kw["lat"], kw["d_e"])
        else:
            g, n = kw["g"], kw["n"]
            ds = d // g
            self.proj, self.merge = p(d, d), p(d, d)
            self.norm_w = nn.Parameter(torch.ones(d))
            self.router = p(g, n, ds)
            self.ew1, self.ew2 = p(g * n, kw["d_e"], ds), p(g * n, ds, kw["d_e"])
        self.last_touched = None

    # --- accounting ---
    def param_counts(self):
        tot = sum(t.numel() for t in self.parameters())
        if self.kind == "dense":
            return tot, tot
        per_e = self.ew1[0].numel() + self.ew2[0].numel()
        n_e = self.ew1.shape[0]
        k_act = self.kw["k"] * (self.kw["g"] if self.kind != "latent" else 1)
        return tot, tot - n_e * per_e + k_act * per_e

    def expert_bytes(self, elem=2):
        return 0 if self.kind == "dense" else (self.ew1[0].numel() + self.ew2[0].numel()) * elem

    # --- forward ---
    def forward(self, x, path: str = "fused"):
        if self.kind == "dense":
            return _relu2_ffn(x, self.w1, self.w2)
        t = x.shape[0]
        shared = _relu2_ffn(x, self.sw1, self.sw2)
        kw = self.kw
        if self.kind == "latent":
            with torch.amp.autocast(x.device.type, enabled=False):
                logits = F.linear(x.float(), self.router.float())
            lat = F.linear(x, self.down)
            if path == "eager":
                from moe_bench.layers.routing import topk_route
                idx, gate, _ = topk_route(logits, kw["k"])
                y = _experts_eager(lat, idx, gate, self.ew1, self.ew2)
            else:
                r = frs.fused_topk_route(logits, kw["k"], with_stats=False, compute_sort=x.is_cuda)
                idx, gate = r["idx"], r["gate"]
                y = _experts_presorted(lat, gate, self.ew1, self.ew2, r) if x.is_cuda else \
                    _experts_ref(lat, idx, gate, self.ew1, self.ew2)
            self.last_touched = idx
            return F.linear(y, self.up) + shared
        g, n = kw["g"], kw["n"]
        ds = self.d // g
        z = F.linear(x, self.proj)
        with torch.amp.autocast(x.device.type, enabled=False):
            zf = F.rms_norm(z.float(), (self.d,), self.norm_w.float(), 1e-6) * math.sqrt(g)
            logits = torch.einsum("tgd,gnd->tgn", zf.view(t, g, ds), self.router.float())
        zs = zf.to(x.dtype).reshape(t * g, ds)
        if self.kind == "gmoe":
            if path == "eager":
                from moe_bench.layers.routing import grouped_topk_route
                idx, gate, _ = grouped_topk_route(logits, kw["k"])
                y = _experts_eager(zs, idx, gate, self.ew1, self.ew2)
            else:
                r = frs.fused_grouped_topk_route(logits, kw["k"], with_stats=False, compute_sort=x.is_cuda)
                idx, gate = r["flat_idx"], r["gate"]
                y = _experts_presorted(zs, gate, self.ew1, self.ew2, r) if x.is_cuda else \
                    _experts_ref(zs, idx, gate, self.ew1, self.ew2)
        else:  # gmoe_fs: one frame = all T tokens
            l4 = logits.view(1, t, g, n)
            if path == "eager":
                idx, gate = _gmoe_fs_oracle(l4, kw["m"], kw["k"])
                y = _experts_eager(zs, idx, gate, self.ew1, self.ew2)
                self.last_active_experts = None
            elif path == "fused_compact":
                r = frs.fused_gmoe_fs_route(l4, kw["m"], kw["k"], compute_sort=x.is_cuda, sort_compact=True)
                idx, gate = r["global_idx"], r["gate"]
                self.last_active_experts = r["active_experts"]
                w1a = frs.gather_active_expert_weights(self.ew1, r["active_experts"], n)
                w2a = frs.gather_active_expert_weights(self.ew2, r["active_experts"], n)
                y = _experts_presorted(zs, gate, w1a, w2a, r) if x.is_cuda else \
                    _experts_ref(zs, r["compact_idx"], gate, w1a, w2a)
            else:
                r = frs.fused_gmoe_fs_route(l4, kw["m"], kw["k"], compute_sort=x.is_cuda, sort_compact=False)
                idx, gate = r["global_idx"], r["gate"]
                self.last_active_experts = r["active_experts"]
                y = _experts_presorted(zs, gate, self.ew1, self.ew2, r) if x.is_cuda else \
                    _experts_ref(zs, idx, gate, self.ew1, self.ew2)
        self.last_touched = idx
        return F.linear(y.reshape(t, self.d), self.merge) + shared


class VideoFFNStack(nn.Module):
    def __init__(self, arm: str, d: int = D_VIDEO, layers: int = L_VIDEO, scale: float = 1.0):
        super().__init__()
        kind, kw = VIDEO_ARMS[arm]
        kw = dict(kw)
        if scale != 1.0:  # tiny-dim variant for CPU dry-run parity
            for key in ("d_ff", "i_s", "lat", "d_e"):
                if key in kw:
                    kw[key] = max(8, int(kw[key] * scale))
            d = max(32, int(d * scale))
        self.arm, self.kind, self.d = arm, kind, d
        blocks = [VideoFFN("dense", d, d_ff=(kw["d_ff"] if kind == "dense" else int(5376 * scale)))]
        blocks += [VideoFFN(kind, d, **kw) for _ in range(layers - 1)]
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, path="fused"):
        for b in self.blocks:
            x = x + b(F.rms_norm(x, (self.d,), eps=1e-6), path)
        return x

    def param_counts(self):
        tot = act = 0
        for b in self.blocks:
            t_, a_ = b.param_counts()
            tot += t_
            act += a_
        return tot, act


def _mixer_and_nontrunk_params_M():
    # CorrGDN2-Dense-128M: non-trunk 6.336M + mixers 33.80M; MLP 88.08M (SPEC_VIDEO_MOE.md table).
    return 6.336 + 33.80


# =============================================================================================== timing helpers


def _graph_ms(fn, iters=50, warm=3):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        g.replay()
    en.record()
    torch.cuda.synchronize()
    ms = st.elapsed_time(en) / iters
    del g
    return ms, out


def _eager_ms(fn, iters=20, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


# =============================================================================================== modes


def bench_router(args):
    from moe_bench.kernels.expert_ops import _route_meta
    from moe_bench.layers.routing import grouped_topk_route, topk_route
    res = []
    regimes = []
    for s in (1, 8, 64, 2048, 32768):
        regimes.append(("t128_gmoe_g4", s, 4, 256, 8))
        regimes.append(("t128_latent_a4", s, 1, 1024, 32))
    for vname, t in VIDEO_TOKENS.items():
        regimes.append((f"video_{vname}_gmoe_g4_n128", t, 4, 128, 12))
        regimes.append((f"video_{vname}_gmoe_g4_n256", t, 4, 256, 12))
        regimes.append((f"video_{vname}_latent_a4", t, 1, 512, 48))
        regimes.append((f"video_{vname}_gmoe_fs_n1024", t, 4, 1024, 12))
    for name, t, g, n, k in regimes:
        torch.manual_seed(0)
        logits = torch.randn(t, g, n, device="cuda") * 2
        fs = "_fs_" in name
        e = g * n
        if fs:
            l4 = logits.view(1, t, g, n)

            def eager():
                o = frs._ref_gmoe_fs_route_fwd(l4, l4, False, l4, False, 32, k, False)
                return _route_meta(o[0], e)

            def fused():
                r = frs.fused_gmoe_fs_route(l4, 32, k, compute_sort=True, sort_compact=False)
                return r["perm"], r["inv"], r["offs"]
        elif g == 1:
            l2 = logits.view(t, n)

            def eager():
                idx, gate, _ = topk_route(l2, k)
                return _route_meta(idx, e)

            def fused():
                r = frs.fused_topk_route(l2, k, with_stats=False, compute_sort=True)
                return r["perm"], r["inv"], r["offs"]
        else:
            def eager():
                idx, gate, _ = grouped_topk_route(logits, k)
                return _route_meta(idx, e)

            def fused():
                r = frs.fused_grouped_topk_route(logits, k, with_stats=False, compute_sort=True)
                return r["perm"], r["inv"], r["offs"]
        row = dict(regime=name, tokens=t, G=g, N=n, k=k)
        try:
            row["eager_graph_us"] = _graph_ms(eager)[0] * 1e3
            ms, outs = _graph_ms(fused)
            row["fused_graph_us"] = ms * 1e3
            # counting sort must be bit-exact vs argsort route meta on the SAME ids
            if fs:
                ids = frs.fused_gmoe_fs_route(l4, 32, k)["global_idx"]
            elif g == 1:
                ids = frs.fused_topk_route(logits.view(t, n), k, with_stats=False)["idx"]
                ids_e = topk_route(logits.view(t, n), k)[0]
            else:
                ids = frs.fused_grouped_topk_route(logits, k, with_stats=False)["flat_idx"]
                ids_e = grouped_topk_route(logits, k)[0]
            ref = _route_meta(ids, e)
            row["perm_inv_offs_bitexact"] = bool(all(torch.equal(a, b) for a, b in zip(outs, ref)))
            if not fs:  # selection agreement with the stock router (differences only at fp near-ties)
                same = (torch.sort(ids.long(), -1).values == torch.sort(ids_e.long(), -1).values).all(-1)
                row["row_selection_agree"] = float(same.float().mean())
            row["speedup"] = row["eager_graph_us"] / row["fused_graph_us"]
            # training-mode router fwd+bwd (stats + aux + sort), non-graph
            if not fs and t >= 64:
                w = torch.randn(t * g, k, device="cuda")

                def tr_eager():
                    x = logits.view(t, n) if g == 1 else logits
                    x = x.detach().requires_grad_()
                    if g == 1:
                        idx, gate, probs = topk_route(x, k)
                        cnt = torch.zeros(n, device="cuda").scatter_add_(0, idx.reshape(-1).long(),
                                                                         torch.ones(idx.numel(), device="cuda"))
                        aux = 1e-3 * n * ((cnt / t) * probs.mean(0)).sum()
                    else:
                        idx, gate, probs = grouped_topk_route(x, k)
                        cnt = torch.zeros(e, device="cuda").scatter_add_(0, idx.reshape(-1).long(),
                                                                         torch.ones(idx.numel(), device="cuda"))
                        aux = 1e-3 * n * ((cnt.view(g, n) / t) * probs.mean(0)).sum()
                    _route_meta(idx, e)
                    ((gate * w).sum() + aux).backward()

                def tr_fused():
                    x = logits.view(t, n) if g == 1 else logits
                    x = x.detach().requires_grad_()
                    if g == 1:
                        r = frs.fused_topk_route(x, k, aux_coef=1e-3, compute_sort=True)
                    else:
                        r = frs.fused_grouped_topk_route(x, k, aux_coef_base=1e-3, recalibrate_aux=False,
                                                         compute_sort=True)
                    ((r["gate"] * w).sum() + r["aux_loss"]).backward()

                # fwd+bwd(+aux+sort) captured in a CUDA graph so small shapes measure GPU time, not launch cost
                row["train_eager_us"] = _graph_ms(lambda: (tr_eager(), torch.zeros(1, device="cuda"))[1])[0] * 1e3
                row["train_fused_us"] = _graph_ms(lambda: (tr_fused(), torch.zeros(1, device="cuda"))[1])[0] * 1e3
                row["train_speedup"] = row["train_eager_us"] / row["train_fused_us"]
        except Exception as ex:  # noqa: BLE001
            row["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        print(json.dumps(row), flush=True)
        res.append(row)
    return res


@torch.no_grad()
def bench_video(args):
    res = []
    arms = args.video_arms.split(",") if args.video_arms else list(VIDEO_ARMS)
    if "dense" in arms:  # dense first so every parity ratio has its denominator
        arms = ["dense"] + [a for a in arms if a != "dense"]
    dense_ms = {}
    for arm in arms:
        torch.manual_seed(0)
        with torch.device("cuda"):  # build on-device: CPU randn of 1-4B params would take minutes
            model = VideoFFNStack(arm)
        model = model.bfloat16().eval()
        tot, act = model.param_counts()
        paths = ["eager", "fused"] + (["fused_compact"] if VIDEO_ARMS[arm][0] == "gmoe_fs" else [])
        for vname, t in VIDEO_TOKENS.items():
            x = torch.randn(t, D_VIDEO, device="cuda", dtype=torch.bfloat16)
            row = dict(arm=arm, res=vname, tokens=t, ffn_total_M=tot / 1e6, ffn_active_M=act / 1e6)
            outs = {}
            for path in paths:
                if arm == "dense" and path != "eager":
                    continue
                try:
                    ms, o = _graph_ms(lambda: model(x, path), iters=30)
                    outs[path] = o.detach().float().clone()
                    row[f"{path}_ms"] = ms
                except Exception as ex:  # noqa: BLE001
                    row[f"{path}_error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
            admitted: dict[str, float] = {}
            for path in paths:
                if f"{path}_ms" not in row or path not in outs:
                    continue
                if path == "eager":
                    admitted[path] = row[f"{path}_ms"]
                elif "eager" in outs:
                    ref = outs["eager"]
                    rel_err = float((outs[path] - ref).norm() / ref.norm().clamp_min(1e-12))
                    ok_p = rel_err < 2e-2
                    row[f"{path}_vs_eager_rel_err"] = rel_err
                    row[f"{path}_parity_ok"] = ok_p
                    if ok_p:
                        admitted[path] = row[f"{path}_ms"]
            if not admitted:
                print(json.dumps(row), flush=True)
                res.append(row)
                continue
            winner = min(admitted, key=admitted.get)
            best = admitted[winner]
            row["winning_path"] = winner
            row["best_ms"] = best
            model(x, winner)
            touched, unique_bytes, compact_bytes = 0, 0, 0
            for b in model.blocks:
                non_exp_b = sum(p.numel() for n_, p in b.named_parameters() if not n_.startswith("ew")) * 2
                unique_bytes += non_exp_b
                compact_bytes += non_exp_b
                if b.kind != "dense":
                    flat = b.last_touched.reshape(-1).long()
                    cnt = torch.zeros(b.ew1.shape[0], device="cuda").scatter_add_(0, flat, torch.ones_like(
                        flat, dtype=torch.float32))
                    u = int((cnt > 0).sum())
                    touched += u
                    unique_bytes += u * b.expert_bytes()
                    act_e = getattr(b, "last_active_experts", None)
                    compact_bytes += (act_e.numel() if act_e is not None else u) * b.expert_bytes()
            row["experts_touched_total"] = touched
            row["unique_selected_weight_MiB"] = unique_bytes / 2 ** 20
            if winner == "fused_compact":
                row["compact_gather_weight_MiB"] = compact_bytes / 2 ** 20
            eff_bytes = compact_bytes if winner == "fused_compact" else unique_bytes
            row["effective_unique_weight_TBps"] = eff_bytes / (best * 1e-3) / 1e12
            if arm == "dense":
                dense_ms[vname] = best
            if vname in dense_ms:
                row["ffn_parity_vs_dense"] = best / dense_ms[vname]
            print(json.dumps(row), flush=True)
            res.append(row)
        del model
        torch.cuda.empty_cache()
    return res


def _fused_moe_forward(self, x):
    """Inference-only replacement forward for moe_bench LatentMoE / GroupedMoE (eval, CUDA, bf16)."""
    from moe_bench.layers.moe_layers import GroupedMoE
    if getattr(self, "score", "softmax") != "softmax":
        raise ValueError(f"_fused_moe_forward only supports score='softmax', got {self.score!r}")
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    t = flat.shape[0]
    w1, w2 = self.experts.w1, self.experts.w2
    if isinstance(self, GroupedMoE):
        z = self.proj(flat)
        zdt = z.dtype
        with torch.amp.autocast(x.device.type, enabled=False):
            if self.inner_norm is not None:
                zf = z.float()
                if getattr(self, "norm_mode", "global") == "global":
                    z = F.rms_norm(zf, (self.d_model,), self.inner_norm.weight.float(), self.inner_norm.eps)
                else:
                    zc = F.rms_norm(zf.view(-1, self.groups, self.d_sub), (self.d_sub,), eps=self.inner_norm.eps)
                    z = zc.view(-1, self.d_model) * self.inner_norm.weight.float()
            z = z * self.scale
            logits = torch.einsum("tgd,gnd->tgn", z.float().reshape(t, self.groups, self.d_sub),
                                  self.router_w.float())
        r = frs.fused_grouped_topk_route(logits, self.top_k, bias=self.route_bias,
                                         norm_topk=self.norm_topk, with_stats=False, compute_sort=True)
        zs = z.reshape(t * self.groups, self.d_sub).to(zdt)
        y = _experts_presorted_act(zs, r["gate"], w1.to(zdt), w2.to(zdt), r, self.experts.act)
        y = self.merge(y.reshape(t, self.d_model))
    else:
        with torch.amp.autocast(x.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
        r = frs.fused_topk_route(logits, self.top_k, bias=self.route_bias,
                                 norm_topk=self.norm_topk, with_stats=False, compute_sort=True)
        lat = self.down(flat) if self.has_latent else flat
        if self.latent_norm is not None:
            lat = F.rms_norm(lat.float(), (self.latent_dim,), self.latent_norm.weight.float(),
                             self.latent_norm.eps).to(flat.dtype)
        if self.latent_scale != 1.0:
            lat = lat * self.latent_scale
        y = _experts_presorted_act(lat, r["gate"], w1.to(lat.dtype), w2.to(lat.dtype), r, self.experts.act)
        y = self.up(y) if self.has_latent else y
    if self.shared is not None:
        sh = self.shared(flat)
        sg = getattr(self, "shared_gate", None)
        if sg is not None:
            with torch.amp.autocast(x.device.type, enabled=False):
                scale = torch.sigmoid(F.linear(flat.float(), sg.weight.float(), sg.bias.float()))
            sh = sh * scale.to(sh.dtype)
        y = y + sh
    return y.reshape(shape)


def _experts_presorted_act(x, gate, w1, w2, route, act_name):
    from moe_bench.kernels.expert_ops import ACTS, combine
    from moe_bench.kernels.triton_grouped import build_tile_map, fc2_rows, gather_fc1_swiglu
    s, k = gate.shape
    tm = build_tile_map(route["offs"], s * k, 128)
    _, a = gather_fc1_swiglu(x, route["sorted_tok"], w1, route["offs"], save_h=False, tile_map=tm,
                             act=ACTS[act_name])
    o = fc2_rows(a, w2, route["offs"], tile_map=tm)
    return combine(o, route["inv"], gate.reshape(-1).contiguous(), s, k, x.dtype)


def _moe_supports_fused(m) -> bool:
    """Fused forward supports softmax scoring (with or without shared_gate)."""
    return getattr(m, "score", "softmax") == "softmax"


@torch.no_grad()
def bench_text(args):
    from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE
    from moe_bench.model import GPT, ModelConfig, count_params
    res = []
    dense_rows: dict[str, float] = {}
    arms = args.text_arms.split(",")
    if "t128_dense" in arms:  # dense first so every parity ratio has its denominator
        arms = ["t128_dense"] + [a for a in arms if a != "t128_dense"]
    gen = torch.Generator(device="cuda").manual_seed(1234)
    for arm in arms:
        cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", arm + ".json"))))
        torch.manual_seed(0)
        model = GPT(cfg).cuda().bfloat16().eval()
        pc = count_params(model)
        moes = [m for m in model.modules() if isinstance(m, (LatentMoE, GroupedMoE))]
        can_fuse = bool(moes) and all(_moe_supports_fused(m) for m in moes)
        # one shared prompt / prefix / token set per arm, reused by BOTH variants
        xp = torch.randint(0, cfg.vocab_size, (1, args.prefill), device="cuda", generator=gen)
        prefixes = {b: torch.randint(0, cfg.vocab_size, (b, args.ctx), device="cuda", generator=gen) for b in (1, 8, 64)}
        toks = {b: torch.randint(0, cfg.vocab_size, (b, 1), device="cuda", generator=gen) for b in (1, 8, 64)}
        ref_decode: dict[int, torch.Tensor] = {}
        for variant in (["stock"] + (["fused"] if can_fuse else [])):
            for m in moes:
                if variant == "fused":
                    m.forward = types.MethodType(_fused_moe_forward, m)
                elif "forward" in m.__dict__:
                    del m.forward
            row = dict(arm=arm, variant=variant, active_M=pc["active"] / 1e6, total_M=pc["total"] / 1e6)
            try:
                row["prefill_ms"] = _eager_ms(lambda: model(xp), iters=10)
                for b in (1, 8, 64):
                    caches = model.make_cache(b, args.ctx + 1, "cuda")
                    if args.ctx > 0:
                        model(prefixes[b], caches=caches, pos=0)       # real KV prefix (not zeros)
                    tok = toks[b]
                    ms, decoded = _graph_ms(lambda: model(tok, caches=caches, pos=args.ctx))
                    row[f"decode_B{b}_us"] = ms * 1e3
                    logit = decoded.detach().float().clone()
                    if variant == "stock":
                        seq = torch.cat([prefixes[b], tok], 1) if args.ctx > 0 else tok
                        full = model(seq).float()[:, -1:]
                        row[f"cached_vs_full_maxdiff_B{b}"] = float((logit - full).abs().max())
                        ref_decode[b] = logit
                    else:
                        row[f"fused_vs_stock_decode_maxdiff_B{b}"] = float((logit - ref_decode[b]).abs().max())
                        row[f"fused_vs_stock_decode_argmax_B{b}"] = float(
                            (logit.argmax(-1) == ref_decode[b].argmax(-1)).float().mean())
                    del caches
            except Exception as ex:  # noqa: BLE001
                row["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            if arm == "t128_dense" and variant == "stock":
                dense_rows = {k_: v for k_, v in row.items() if k_.endswith(("_ms", "_us")) and "maxdiff" not in k_}
            for key, dv in dense_rows.items():
                if key in row:
                    row[f"{key}_parity_vs_dense"] = row[key] / dv
            print(json.dumps(row), flush=True)
            res.append(row)
        for m in moes:
            if "forward" in m.__dict__:
                del m.forward
        del model
        torch.cuda.empty_cache()
    return res


def dry_run(args):
    ok = True
    report = {}
    with torch.device("meta"):
        stacks = {arm: VideoFFNStack(arm) for arm in VIDEO_ARMS}
    base = _mixer_and_nontrunk_params_M()
    for arm, st in stacks.items():
        tot, act = st.param_counts()
        act_m = base + act / 1e6
        tot_b = (base * 1e6 + tot) / 1e9
        rep = dict(active_M=round(act_m, 3), total_B=round(tot_b, 4))
        good = abs(act_m - SPEC_ACTIVE_M) / SPEC_ACTIVE_M < 0.003
        if arm in SPEC_TOTAL_B:
            good &= abs(tot_b - SPEC_TOTAL_B[arm]) / SPEC_TOTAL_B[arm] < 0.02
        # per-frame expert-weight bytes (BF16): FS reads only G*M experts per block
        kind, kw = VIDEO_ARMS[arm]
        if kind != "dense":
            per_e = 2 * kw["d_e"] * (kw["lat"] if kind == "latent" else D_VIDEO // kw["g"]) * 2
            n_tot = kw["n"] * kw.get("g", 1)
            rep["expert_MB_per_frame_upper"] = round(7 * per_e * (kw["g"] * kw["m"] if kind == "gmoe_fs" else n_tot)
                                                     / 2 ** 20, 2)
        rep["ok"] = bool(good)
        ok &= good
        report[arm] = rep
    print(json.dumps({"param_budget": report}, indent=1))
    # tiny-dim fused vs eager forward parity on CPU (fp32): routing must agree exactly
    for arm in VIDEO_ARMS:
        torch.manual_seed(0)
        st = VideoFFNStack(arm, layers=3, scale=0.125)
        x = torch.randn(37, st.d)
        ye = st(x, "eager")
        yf = st(x, "fused")
        err = float((ye - yf).abs().max())
        good = err < 1e-4
        rec = {"parity_cpu": arm, "max_abs_err": err, "ok": good}
        if VIDEO_ARMS[arm][0] == "gmoe_fs":
            yc = st(x, "fused_compact")
            errc = float((ye - yc).abs().max())
            good &= errc < 1e-4
            rec["compact_max_abs_err"] = errc
            rec["ok"] = good
        ok &= good
        print(json.dumps(rec))
    # text arms param counts (meta) via moe_bench.model
    from moe_bench.model import GPT, ModelConfig, count_params
    for arm in args.text_arms.split(","):
        cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", arm + ".json"))))
        with torch.device("meta"):
            pc = count_params(GPT(cfg))
        print(json.dumps({"text_arm": arm, "active_M": pc["active"] / 1e6, "total_M": pc["total"] / 1e6}))
    print("DRY-RUN OK" if ok else "DRY-RUN FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mode", default="all", help="all | router | video | text (comma list)")
    ap.add_argument("--video-arms", default="")
    ap.add_argument("--text-arms", default="t128_dense,t128_latent_a4,t128_gmoe_g4")
    ap.add_argument("--prefill", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.dry_run:
        sys.exit(0 if dry_run(a) else 1)
    if not HAS_CUDA:
        raise SystemExit("CUDA required (use --dry-run on CPU)")
    modes = ["router", "video", "text"] if a.mode == "all" else a.mode.split(",")
    out = {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "time": time.ctime()}
    for m in modes:
        out[m] = {"router": bench_router, "video": bench_video, "text": bench_text}[m](a)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
