"""GB300 A/B/C/D benchmark: Sequential vs Side-Stream vs Horizontal-GEMM vs Combined (1+2).

Every timed row is published with ``speedup_vs_seq`` ONLY when it passes strict parity against the
``seq`` row. Inference parity covers finite outputs. Training parity covers finite output, aux loss,
input grad and EVERY parameter grad (packed grads compared slice-by-slice). Patch and pack counts are
asserted, and the resolved expert backend is recorded (training rows on the slow reference experts are
refused).

  --dry-run            CPU, $0: tiny-dim parity for all modes on T128 + registry-aligned Video arms.
  --mode infer_text    Stage-1 T128 (configs/t128_{gmoe_g4,latent_a4}.json): CUDAGraph decode B=1/8/64 + 2k prefill.
  --mode infer_video   (a) bench_infer_parity.VideoFFNStack 8-layer stacks (CUDAGraph) and
                       (b) single registry Stage-2 layers V2b / V3 / A1 (CUDAGraph, eager fallback recorded),
                       at 512^2 / 640^2 / 1080p single frames.
  --mode train         fwd+bwd: T128 S=32768 (exact pilot configs) + registry V2b / V3 / A1 at 512^2 B=4 T=8.
  --mode all

  gpu_lock.sh -- python bench/bench_parallel_shared_moe.py --mode all --out /home/catid/gb300_runs/.../psm.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(ROOT))
for p in (ROOT, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
_SO_SRC = os.path.join(REPO_ROOT, "b300_400m_scratch", "src")
if _SO_SRC not in sys.path:
    sys.path.append(_SO_SRC)

from moe_bench.kernels import parallel_shared_moe as psm  # noqa: E402

MODES = ("seq", "stream", "hgemm", "both")
VIDEO_STACK_ARMS = ("latent_a4_n128", "gmoe_g4_n128", "gmoe_g4_fs_n256", "gmoe_g4_fs_n1024")
VIDEO_LAYER_ARMS = ("V2b", "V3", "A1")
VIDEO_RES = {"512sq": 1028, "640sq": 1604, "1080p": 8100}
N_PREFIX = 4


def _json_safe(v):
    """Recursively map non-finite floats to None so the JSON is strict-parser safe."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return v


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _finite(*ts) -> bool:
    return all(t is None or bool(torch.isfinite(t.detach().float()).all()) for t in ts)


def _graph_ms(fn, iters: int = 40, warm: int = 3):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    try:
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
        ms = st.elapsed_time(en) / float(iters)
    finally:
        del g  # graph-retained cache buffers are released with the graph itself
    return ms, out


def _eager_ms(fn, iters: int = 12, warm: int = 3):
    out = None
    for _ in range(warm):
        out = fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        out = fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / float(iters), out


def _gate(row: dict, ok: bool, ms_key: str, seq_ms: float | None) -> None:
    row["parity_ok"] = bool(ok)
    if ok and seq_ms is not None and row.get(ms_key):
        row["speedup_vs_seq"] = seq_ms / row[ms_key]
    elif not ok:
        row["unverified_" + ms_key] = row.pop(ms_key, None)


def _video_backend(mod) -> str:
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import _try_get_moe_sm103_relu2
    b = str(getattr(mod.experts, "backend", "auto"))
    e = int(mod.experts.w1.shape[0])
    nz = int(getattr(mod, "n_zero", 0) or 0)
    if b == "reference":
        return "reference"
    if b in ("auto", "moe_sm103") and _try_get_moe_sm103_relu2(require_zero_sentinel=nz > 0) is not None:
        return "moe_sm103"
    if b in ("auto", "grouped_mm") and 0 < e < 1024 and hasattr(F, "grouped_mm"):
        return "grouped_mm"
    return "reference"


def _t128_backend() -> str:
    from moe_bench.kernels import expert_ops
    return f"expert_ops:{expert_ops.BACKEND}"


# =============================================================================
# 1. Inference text (T128 CUDAGraph decode + prefill)
# =============================================================================


@torch.no_grad()
def bench_infer_text(args):
    from moe_bench.model import GPT, ModelConfig

    rows = []
    gen = torch.Generator(device="cuda").manual_seed(1234)
    for arm in args.text_arms.split(","):
        cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", arm + ".json"))))
        torch.manual_seed(0)
        model = GPT(cfg).cuda().bfloat16().eval()
        n_moe = sum(1 for m in model.modules() if psm._classify_moe_module(m) is not None)
        xp = torch.randint(0, cfg.vocab_size, (1, args.prefill), device="cuda", generator=gen)
        prefixes = {b: torch.randint(0, cfg.vocab_size, (b, args.ctx), device="cuda", generator=gen) for b in (1, 8, 64)}
        toks = {b: torch.randint(0, cfg.vocab_size, (b, 1), device="cuda", generator=gen) for b in (1, 8, 64)}
        seq: dict[str, object] = {}
        for mode in MODES:
            psm.HORIZONTAL_WEIGHT_CACHE.clear()
            n = psm.patch_parallel_shared_moe(model, mode=mode)
            row: dict[str, object] = {"arm": arm, "mode": mode, "patched": n, "moe_layers": n_moe,
                                      "expert_backend": _t128_backend()}
            if n != n_moe or n == 0:
                row["error"] = f"patched {n} != expected {n_moe}"
                rows.append(row)
                print(json.dumps(_json_safe(row)), flush=True)
                continue
            ms, pre = _eager_ms(lambda: model(xp), iters=8)
            row["prefill_ms"] = ms
            pre = pre.detach().float().clone()
            if mode == "seq":
                seq["prefill_ms"], seq["prefill"] = ms, pre
                row["parity_ok"] = _finite(pre)
                seq["valid"] = row["parity_ok"]
            elif not seq.get("valid", False):
                row["error"] = "seq reference invalid; no comparison"
                row["unverified_prefill_ms"] = row.pop("prefill_ms")
            else:
                rel = _rel(pre, seq["prefill"])
                row["prefill_rel_err"] = rel
                _gate(row, _finite(pre) and rel < 2e-2, "prefill_ms", seq["prefill_ms"])
            for b in (1, 8, 64):
                caches = model.make_cache(b, args.ctx + 1, "cuda")
                if args.ctx > 0:
                    model(prefixes[b], caches=caches, pos=0)
                tok = toks[b]
                ms, dec = _graph_ms(lambda: model(tok, caches=caches, pos=args.ctx))
                key = f"decode_B{b}_us"
                row[key] = ms * 1e3
                dec = dec.detach().float().clone()
                if mode == "seq":
                    seq[key], seq[f"dec{b}"] = ms * 1e3, dec
                    if not _finite(dec):
                        seq["valid"] = False
                        row["parity_ok"] = False
                elif not seq.get("valid", False) or f"dec{b}" not in seq:
                    row[f"unverified_{key}"] = row.pop(key)
                else:
                    rel = _rel(dec, seq[f"dec{b}"])
                    row[f"decode_B{b}_rel_err"] = rel
                    ok = _finite(dec) and rel < 2e-2
                    if ok:
                        row[f"decode_B{b}_speedup_vs_seq"] = seq[key] / row[key]
                    else:
                        row[f"unverified_{key}"] = row.pop(key)
                        row["parity_ok"] = False
                del caches
            if mode != "seq" and not seq.get("valid", False):
                row["parity_ok"] = False
            if row.get("parity_ok") is False:  # finalize: no ratio survives on a row that failed anywhere
                for k in [k for k in row if k.endswith("speedup_vs_seq")]:
                    row.pop(k)
                for k in [k for k in row if k.endswith(("_ms", "_us")) and not k.startswith("unverified_")]:
                    row["unverified_" + k] = row.pop(k)
            print(json.dumps(_json_safe(row)), flush=True)
            rows.append(row)
        psm.unpatch_parallel_shared_moe(model)
        del model
        psm.HORIZONTAL_WEIGHT_CACHE.clear()
        torch.cuda.empty_cache()
    return rows


# =============================================================================
# 2. Inference video: (a) VideoFFNStack 8-layer, (b) registry single layers
# =============================================================================


@torch.no_grad()
def bench_infer_video(args):
    import bench_infer_parity as bip
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VIDEO_MOE_ARMS, build_moe_ffn_module

    rows = []
    for arm in (args.video_arms.split(",") if args.video_arms else VIDEO_STACK_ARMS):
        torch.manual_seed(0)
        with torch.device("cuda"):
            stack = bip.VideoFFNStack(arm)
        stack = stack.bfloat16().eval()
        path = "fused_compact" if arm.startswith("gmoe_g4_fs") else "fused"
        label = arm + (" (V2-style: no latent_norm)" if arm.startswith("latent") else "")
        for vname, t in VIDEO_RES.items():
            x = torch.randn(t, bip.D_VIDEO, device="cuda", dtype=torch.bfloat16)
            seq_ms, ref = None, None
            for mode in MODES:
                n = psm.patch_parallel_shared_moe(stack, mode=mode)
                row = {"impl": "bench_infer_parity.VideoFFNStack", "arm": label, "path": path, "res": vname,
                       "tokens": t, "mode": mode, "patched": n}
                ms, out = _graph_ms(lambda: stack(x, path), iters=30)
                row["ms"] = ms
                of = out.detach().float().clone()
                if mode == "seq":
                    seq_ms, ref = ms, of
                    row["parity_ok"] = _finite(of)
                    if not row["parity_ok"]:
                        seq_ms = None
                else:
                    row["rel_err_vs_seq"] = _rel(of, ref)
                    _gate(row, _finite(of) and row["rel_err_vs_seq"] < 2e-2 and n == L_EXPECTED(stack)
                          and seq_ms is not None, "ms", seq_ms)
                print(json.dumps(_json_safe(row)), flush=True)
                rows.append(row)
        psm.unpatch_parallel_shared_moe(stack)
        del stack
        torch.cuda.empty_cache()

    for name in VIDEO_LAYER_ARMS:
        torch.manual_seed(0)
        layer = build_moe_ffn_module(VIDEO_MOE_ARMS[name]).cuda().bfloat16().eval()
        backend = _video_backend(layer)
        is_grouped = layer.__class__.__name__ == "VideoGroupedMoE"
        for vname, t in VIDEO_RES.items():
            x = torch.randn(1, t, 1024, device="cuda", dtype=torch.bfloat16)
            kw = {"num_frames": 1, "num_prefix": N_PREFIX} if is_grouped else {}
            seq_ms, ref = None, None
            for mode in MODES:
                psm.HORIZONTAL_WEIGHT_CACHE.clear()
                n = psm.patch_parallel_shared_moe(layer, mode=mode)
                row = {"impl": "corrgdn2_moe_ffn registry layer", "arm": name, "res": vname, "tokens": t,
                       "mode": mode, "patched": n, "expert_backend": backend}
                try:
                    ms, out = _graph_ms(lambda: layer(x, **kw), iters=30)
                    row["timing"] = "cudagraph"
                except Exception as ex:  # noqa: BLE001
                    torch.cuda.synchronize()
                    row["graph_error"] = f"{type(ex).__name__}: {str(ex)[:160]}"
                    ms, out = _eager_ms(lambda: layer(x, **kw), iters=20)
                    row["timing"] = "eager"
                row["ms"] = ms
                of = out.detach().float().clone()
                if mode == "seq":
                    seq_ms, ref, seq_timing = ms, of, row["timing"]
                    row["parity_ok"] = _finite(of)
                    if not row["parity_ok"]:
                        seq_ms = None
                else:
                    row["rel_err_vs_seq"] = _rel(of, ref)
                    same_timing = row["timing"] == seq_timing
                    if not same_timing:
                        row["timing_mismatch_vs_seq"] = True
                    _gate(row, _finite(of) and row["rel_err_vs_seq"] < 2e-2 and n == 1 and same_timing
                          and seq_ms is not None, "ms", seq_ms)
                print(json.dumps(_json_safe(row)), flush=True)
                rows.append(row)
        psm.unpatch_parallel_shared_moe(layer)
        del layer
        torch.cuda.empty_cache()
    return rows


def L_EXPECTED(stack) -> int:  # noqa: N802
    return sum(1 for b in stack.blocks if getattr(b, "kind", "dense") != "dense")


# =============================================================================
# 3. Training fwd+bwd (strict output / aux / dx / every-param-grad parity)
# =============================================================================


def _named_grads(mod) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for n, p in mod.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().float().clone()
        leaf = n.rsplit(".", 1)[-1]
        owner_name = n[: -len(leaf)].rstrip(".")
        if owner_name.endswith("packed_input_proj"):
            parent_name = owner_name[: -len("packed_input_proj")].rstrip(".")
            parent = mod.get_submodule(parent_name) if parent_name else mod
            pm = parent.packed_input_proj
            attr = parent._packed_proj_meta[0]
            pre = (parent_name + ".") if parent_name else ""
            if leaf == "weight":
                out[pre + attr + ".weight"] = g[: pm.c1]
                out[pre + "shared.fc1.weight"] = g[pm.c1 :]
            elif leaf == "bias1":
                out[pre + attr + ".bias"] = g
            elif leaf == "bias2":
                out[pre + "shared.fc1.bias"] = g
        else:
            out[n] = g
    return out


def _bench_layer_train(name, build_fn, x_shape, fwd_kwargs, *, iters, backend):
    rows = []
    torch.manual_seed(0)
    x0 = torch.randn(x_shape, device="cuda") * 0.25
    gw = torch.randn(x_shape, device="cuda") * 0.1
    base = build_fn().cuda().train()
    sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    del base
    ref = None
    seq_ms = None
    for label, mode, packed in (("seq", "seq", False), ("stream", "stream", False), ("hgemm", "hgemm", False),
                                ("both", "both", False), ("both_packed", "both", True)):
        mod = build_fn().cuda().train()
        mod.load_state_dict(sd)
        row: dict[str, object] = {"layer": name, "shape": list(x_shape), "mode": label, "expert_backend": backend}
        n = psm.patch_parallel_shared_moe(mod, mode=mode)
        npk = psm.pack_moe_input_projections(mod) if packed else 0
        row["patched"], row["packed"] = n, npk
        if n != 1 or (packed and npk != 1):
            row["error"] = f"patch/pack count mismatch (patched={n}, packed={npk})"
            print(json.dumps(_json_safe(row)), flush=True)
            rows.append(row)
            if label == "seq":
                break  # no reference row -> no candidate can be verified
            continue
        xp = x0.detach().clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = mod(xp, **fwd_kwargs)
            aux = mod.aux_loss
            loss = (y.float() * gw).sum() + aux
        loss.backward()
        torch.cuda.synchronize()
        cur = {"y": y.detach().float().clone(), "aux": aux.detach().float().clone(),
               "dx": xp.grad.detach().float().clone(), "grads": _named_grads(mod)}

        def step():
            xs = x0.detach().requires_grad_()
            mod.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ys = mod(xs, **fwd_kwargs)
                ls = (ys.float() * gw).sum() + mod.aux_loss
            ls.backward()
            return ys

        ms, _ = _eager_ms(step, iters=iters, warm=3)
        row["fwd_bwd_ms"] = ms
        if label == "seq":
            ref, seq_ms = cur, ms
            row["parity_ok"] = _finite(cur["y"], cur["aux"], cur["dx"], *cur["grads"].values())
            if not row["parity_ok"]:
                row["error"] = "seq reference is non-finite; skipping candidate modes"
                row["unverified_fwd_bwd_ms"] = row.pop("fwd_bwd_ms")
                print(json.dumps(_json_safe(row)), flush=True)
                rows.append(row)
                psm.unpatch_parallel_shared_moe(mod)
                break
        else:
            assert ref is not None
            rel_y, rel_dx = _rel(cur["y"], ref["y"]), _rel(cur["dx"], ref["dx"])
            aux_err = float((cur["aux"] - ref["aux"]).abs())
            missing = sorted(set(ref["grads"]) ^ set(cur["grads"]))
            worst_name, worst = None, 0.0
            for k, g in ref["grads"].items():
                if k in cur["grads"]:
                    r = float((cur["grads"][k] - g).norm() / g.norm().clamp_min(1e-6))
                    if (not math.isfinite(r)) or r > worst:
                        worst_name, worst = k, (r if math.isfinite(r) else math.inf)
            row.update(rel_y_vs_seq=rel_y, rel_dx_vs_seq=rel_dx, aux_abs_err=aux_err,
                       worst_param_grad_rel=(worst if math.isfinite(worst) else None),
                       worst_param=worst_name, grad_key_mismatch=missing[:4])
            ok = (_finite(cur["y"], cur["aux"], cur["dx"], *cur["grads"].values()) and rel_y < 1e-2 and rel_dx < 2e-2
                  and aux_err <= 1e-3 * max(1.0, float(ref["aux"].abs())) and worst < 3e-2 and not missing)
            _gate(row, ok, "fwd_bwd_ms", seq_ms)
        print(json.dumps(_json_safe(row)), flush=True)
        rows.append(row)
        psm.unpatch_parallel_shared_moe(mod)
        del mod
        torch.cuda.empty_cache()
    return rows


def bench_train(args):
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VIDEO_MOE_ARMS, build_moe_ffn_module
    from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE

    g4 = json.load(open(os.path.join(ROOT, "configs", "t128_gmoe_g4.json")))
    la = json.load(open(os.path.join(ROOT, "configs", "t128_latent_a4.json")))
    rows = []
    rows += _bench_layer_train(
        "t128_gmoe_g4",
        lambda: GroupedMoE(d_model=g4["d_model"], groups=g4["groups"], experts_per_group=g4["num_experts"],
                           top_k=g4["top_k"], expert_ffn=g4["expert_ffn"], shared_ffn=g4["shared_ffn"],
                           score=g4["score"], norm_topk=g4["norm_topk"], aux_coef_base=g4["aux_coef"],
                           bias_rate=g4["bias_rate"]),
        (16, 2048, g4["d_model"]), {}, iters=args.train_iters, backend=_t128_backend())
    rows += _bench_layer_train(
        "t128_latent_a4",
        lambda: LatentMoE(d_model=la["d_model"], latent_dim=la["d_model"] // la["latent_alpha"],
                          num_experts=la["num_experts"], top_k=la["top_k"], expert_ffn=la["expert_ffn"],
                          shared_ffn=la["shared_ffn"], score=la["score"], norm_topk=la["norm_topk"],
                          aux_coef=la["aux_coef"], bias_rate=la["bias_rate"]),
        (16, 2048, la["d_model"]), {}, iters=args.train_iters, backend=_t128_backend())
    l_tot = N_PREFIX + 8 * 1024  # 512^2: 32x32 patches/frame, T=8, 4 prefix registers
    for name in VIDEO_LAYER_ARMS:
        spec = VIDEO_MOE_ARMS[name]
        probe = build_moe_ffn_module(spec)
        backend = _video_backend(probe)
        grouped = probe.__class__.__name__ == "VideoGroupedMoE"
        del probe
        if backend == "reference":
            row = {"layer": f"video_{name}", "error": "resolved expert backend is 'reference'; refusing to time"}
            print(json.dumps(_json_safe(row)), flush=True)
            rows.append(row)
            continue
        kw = {"num_frames": 8, "num_prefix": N_PREFIX} if grouped else {}
        rows += _bench_layer_train(f"video_{name}", lambda s=spec: build_moe_ffn_module(s), (4, l_tot, spec.d_model),
                                   kw, iters=args.train_iters, backend=backend)
    return rows


# =============================================================================
# 4. CPU $0 dry-run
# =============================================================================


def dry_run():
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE, VideoLatentMoE
    from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE

    builds = [
        ("t128_gmoe", lambda: GroupedMoE(32, 4, 8, 2, 16, shared_ffn=16), (2, 6, 32), {}),
        ("t128_latent", lambda: LatentMoE(32, 16, 8, 2, 16, shared_ffn=16, shared_gate=True), (2, 6, 32), {}),
        ("video_V2b", lambda: VideoLatentMoE(32, 16, 8, 2, 16, shared_ffn=16, latent_norm=True,
                                             latent_norm_affine=False, latent_scale=2.0, bias_rate=2.5e-5),
         (2, 6, 32), {}),
        ("video_V3", lambda: VideoGroupedMoE(32, 4, 8, 2, 16, shared_ffn=16), (2, 10, 32),
         {"num_frames": 2, "num_prefix": 2}),
        ("video_A1", lambda: VideoGroupedMoE(32, 4, 8, 2, 16, shared_ffn=16, frame_subset_m=4), (2, 10, 32),
         {"num_frames": 2, "num_prefix": 2}),
    ]
    for name, build, shape, kw in builds:
        torch.manual_seed(0)
        ref = build()
        x = torch.randn(shape)
        xr = x.clone().requires_grad_()
        yr = ref(xr, **kw)
        (yr.square().sum() + ref.aux_loss).backward()
        for mode in MODES:
            torch.manual_seed(0)
            mod = build()
            mod.load_state_dict(ref.state_dict())
            assert psm.patch_parallel_shared_moe(mod, mode=mode) == 1
            xm = x.clone().requires_grad_()
            ym = mod(xm, **kw)
            (ym.square().sum() + mod.aux_loss).backward()
            assert _rel(ym, yr) < 1e-5 and _rel(xm.grad, xr.grad) < 1e-5, (name, mode)
            for (n1, p1), (_, p2) in zip(ref.named_parameters(), mod.named_parameters()):
                if p1.grad is not None:
                    assert _rel(p2.grad, p1.grad) < 1e-4, (name, mode, n1)
        print(f"  {name:12s}: seq/stream/hgemm/both fwd+bwd parity OK", flush=True)
    print("DRY-RUN OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mode", choices=("infer_text", "infer_video", "train", "all"), default="all")
    ap.add_argument("--text-arms", default="t128_gmoe_g4,t128_latent_a4")
    ap.add_argument("--video-arms", default="")
    ap.add_argument("--prefill", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--train-iters", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.dry_run:
        dry_run()
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for benchmark modes (use --dry-run on CPU)")
    out: dict[str, object] = {}
    if args.mode in ("infer_text", "all"):
        out["infer_text"] = bench_infer_text(args)
    if args.mode in ("infer_video", "all"):
        out["infer_video"] = bench_infer_video(args)
    if args.mode in ("train", "all"):
        out["train"] = bench_train(args)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(_json_safe(out), f, indent=2, allow_nan=False)
        print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
