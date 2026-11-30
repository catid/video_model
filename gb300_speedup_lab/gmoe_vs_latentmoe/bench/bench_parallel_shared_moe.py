"""GB300 A/B/C/D benchmark: Sequential vs Side-Stream vs Horizontal-GEMM vs Combined (1+2).

Compares all 4 modes (`seq`, `stream`, `hgemm`, `both`, plus `both_packed` in training) on:
  - `--dry-run`           CPU, $0: tiny-dim parity across all 4 modes on T128 + Video MoEs. Prints "DRY-RUN OK".
  - `--mode infer_text`   Stage-1 T128 (`t128_gmoe_g4`, `t128_latent_a4`): CUDAGraph decode B=1/8/64 + 2k prefill.
  - `--mode infer_video`  Stage-2 Video CorrGDN2-128M FFN stack (`512sq`/`640sq`/`1080p`):
                          V2b LatentMoE (`latent_a4_n128`), V3 GMoE-G4 (`gmoe_g4_n128`),
                          A1 GMoE-FS 1.02B (`gmoe_g4_fs_n256`), GMoE-FS 3.85B (`gmoe_g4_fs_n1024`).
  - `--mode train`        Training fwd+bwd on T128 (`S=32768`, GMoE-G4 & LatentMoE-a4) and
                          Video CorrGDN2-128M (`512sq B=4 T=8`, V2b, V3, A1 GMoE-FS).
  - `--mode all`          Runs infer_text + infer_video + train and writes JSON to `--out`.

Usage:
  CUDA_VISIBLE_DEVICES="" python bench/bench_parallel_shared_moe.py --dry-run
  gpu_lock.sh -- python bench/bench_parallel_shared_moe.py --mode all --out /dev/shm/moe_2611_36205/bench/parallel_shared_moe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(ROOT))
for p in (ROOT, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from moe_bench.kernels import parallel_shared_moe as psm  # noqa: E402

MODES = ("seq", "stream", "hgemm", "both")
VIDEO_BENCH_ARMS = ("latent_a4_n128", "gmoe_g4_n128", "gmoe_g4_fs_n256", "gmoe_g4_fs_n1024")
VIDEO_RES = {"512sq": 1028, "640sq": 1604, "1080p": 8100}


def _graph_ms(fn, iters: int = 40, warm: int = 3):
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
    ms = st.elapsed_time(en) / float(iters)
    del g
    return ms, out


def _eager_ms(fn, iters: int = 12, warm: int = 3):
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


# =============================================================================
# 1. Inference Text (Stage-1 T128 CUDAGraph Decode B=1/8/64 + 2k Prefill)
# =============================================================================


@torch.no_grad()
def bench_infer_text(args):
    from moe_bench.model import GPT, ModelConfig

    arms = args.text_arms.split(",")
    gen = torch.Generator(device="cuda").manual_seed(1234)
    rows = []
    for arm in arms:
        cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", arm + ".json"))))
        torch.manual_seed(0)
        model = GPT(cfg).cuda().bfloat16().eval()
        xp = torch.randint(0, cfg.vocab_size, (1, args.prefill), device="cuda", generator=gen)
        prefixes = {b: torch.randint(0, cfg.vocab_size, (b, args.ctx), device="cuda", generator=gen) for b in (1, 8, 64)}
        toks = {b: torch.randint(0, cfg.vocab_size, (b, 1), device="cuda", generator=gen) for b in (1, 8, 64)}

        seq_times: dict[str, float] = {}
        ref_dec: dict[int, torch.Tensor] = {}
        ref_pre: torch.Tensor | None = None

        for mode in MODES:
            psm.HORIZONTAL_WEIGHT_CACHE.clear()
            psm.patch_parallel_shared_moe(model, mode=mode, use_fused_router=True)
            row: dict[str, object] = {"arm": arm, "mode": mode}

            pre_ms, pre_out = _eager_ms(lambda: model(xp), iters=8, warm=3)
            row["prefill_ms"] = pre_ms
            if mode == "seq":
                ref_pre = pre_out.detach().float().clone()
                seq_times["prefill_ms"] = pre_ms
            else:
                assert ref_pre is not None
                row["prefill_maxdiff"] = float((pre_out.detach().float() - ref_pre).abs().max())
                row["prefill_speedup_vs_seq"] = seq_times["prefill_ms"] / pre_ms

            for b in (1, 8, 64):
                caches = model.make_cache(b, args.ctx + 1, "cuda")
                if args.ctx > 0:
                    model(prefixes[b], caches=caches, pos=0)
                tok = toks[b]
                ms, dec_out = _graph_ms(lambda: model(tok, caches=caches, pos=args.ctx), iters=40, warm=3)
                us = ms * 1e3
                row[f"decode_B{b}_us"] = us
                logit = dec_out.detach().float().clone()
                if mode == "seq":
                    ref_dec[b] = logit
                    seq_times[f"decode_B{b}_us"] = us
                else:
                    row[f"decode_B{b}_maxdiff"] = float((logit - ref_dec[b]).abs().max())
                    row[f"decode_B{b}_speedup_vs_seq"] = seq_times[f"decode_B{b}_us"] / us
                del caches

            print(json.dumps(row), flush=True)
            rows.append(row)

        psm.unpatch_parallel_shared_moe(model)
        del model
        psm.HORIZONTAL_WEIGHT_CACHE.clear()
        torch.cuda.empty_cache()
    return rows


# =============================================================================
# 2. Inference Video (CorrGDN2-128M FFN Stack 512sq / 640sq / 1080p)
# =============================================================================


@torch.no_grad()
def bench_infer_video(args):
    import bench_infer_parity as bip

    arms = args.video_arms.split(",") if args.video_arms else list(VIDEO_BENCH_ARMS)
    rows = []
    for arm in arms:
        torch.manual_seed(0)
        with torch.device("cuda"):
            model = bip.VideoFFNStack(arm)
        model = model.bfloat16().eval()
        path = "fused_compact" if arm.startswith("gmoe_g4_fs") else "fused"

        for vname, t in VIDEO_RES.items():
            x = torch.randn(t, bip.D_VIDEO, device="cuda", dtype=torch.bfloat16)
            seq_ms = 0.0
            ref_out: torch.Tensor | None = None
            for mode in MODES:
                psm.HORIZONTAL_WEIGHT_CACHE.clear()
                psm.patch_parallel_shared_moe(model, mode=mode)
                ms, out = _graph_ms(lambda: model(x, path), iters=30, warm=3)
                of = out.detach().float().clone()
                row: dict[str, object] = {
                    "arm": arm,
                    "path": path,
                    "res": vname,
                    "tokens": t,
                    "mode": mode,
                    "ms": ms,
                }
                if mode == "seq":
                    seq_ms = ms
                    ref_out = of
                else:
                    assert ref_out is not None
                    rel = float((of - ref_out).norm() / ref_out.norm().clamp_min(1e-12))
                    row["rel_err_vs_seq"] = rel
                    row["parity_ok"] = rel < 2e-2
                    row["speedup_vs_seq"] = seq_ms / ms
                print(json.dumps(row), flush=True)
                rows.append(row)

        psm.unpatch_parallel_shared_moe(model)
        del model
        psm.HORIZONTAL_WEIGHT_CACHE.clear()
        torch.cuda.empty_cache()
    return rows


# =============================================================================
# 3. Training Forward + Backward (T128 S=32768 + Video 512sq B=4 T=8)
# =============================================================================


def _bench_single_layer_train(
    name: str,
    build_fn,
    x_shape: tuple[int, ...],
    fwd_kwargs: dict[str, object],
    *,
    iters: int = 10,
    warm: int = 3,
):
    """Benchmark 1 MoE layer fwd+bwd across seq / stream / hgemm / both / both_packed."""
    rows = []
    torch.manual_seed(0)
    x0 = torch.randn(x_shape, device="cuda", dtype=torch.float32) * 0.25
    gw = torch.randn(x_shape, device="cuda", dtype=torch.float32) * 0.1

    base_mod = build_fn().cuda().train()
    base_sd = {k: v.detach().clone() for k, v in base_mod.state_dict().items()}
    del base_mod

    ref_y: torch.Tensor | None = None
    ref_dx: torch.Tensor | None = None
    seq_ms = 0.0

    for label, mode, packed in (
        ("seq", "seq", False),
        ("stream", "stream", False),
        ("hgemm", "hgemm", False),
        ("both", "both", False),
        ("both_packed", "both", True),
    ):
        mod = build_fn().cuda().train()
        mod.load_state_dict(base_sd)
        if packed:
            psm.pack_moe_input_projections(mod)
        psm.patch_parallel_shared_moe(mod, mode=mode, use_fused_router=True)

        # Single parity step (output + dx parity vs seq)
        x_p = x0.detach().clone().requires_grad_()
        mod.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_p = mod(x_p, **fwd_kwargs)
            loss_p = (y_p.float() * gw).sum() + mod.aux_loss
        loss_p.backward()
        torch.cuda.synchronize()
        yf = y_p.detach().float().clone()
        dxf = x_p.grad.detach().float().clone()

        def step():
            x_s = x0.detach().requires_grad_()
            mod.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_s = mod(x_s, **fwd_kwargs)
                loss_s = (y_s.float() * gw).sum() + mod.aux_loss
            loss_s.backward()
            return y_s

        ms, _ = _eager_ms(step, iters=iters, warm=warm)
        row: dict[str, object] = {
            "layer": name,
            "shape": list(x_shape),
            "mode": label,
            "fwd_bwd_ms": ms,
        }
        if label == "seq":
            seq_ms = ms
            ref_y = yf
            ref_dx = dxf
        else:
            assert ref_y is not None and ref_dx is not None
            rel_y = float((yf - ref_y).norm() / ref_y.norm().clamp_min(1e-12))
            rel_dx = float((dxf - ref_dx).norm() / ref_dx.norm().clamp_min(1e-12))
            row["rel_y_vs_seq"] = rel_y
            row["rel_dx_vs_seq"] = rel_dx
            row["parity_ok"] = (rel_y < 1e-2) and (rel_dx < 2e-2)
            row["speedup_vs_seq"] = seq_ms / ms

        print(json.dumps(row), flush=True)
        rows.append(row)
        psm.unpatch_parallel_shared_moe(mod)
        del mod
        torch.cuda.empty_cache()
    return rows


def bench_train(args):
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE, VideoLatentMoE
    from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE

    g4_cfg = json.load(open(os.path.join(ROOT, "configs", "t128_gmoe_g4.json")))
    la_cfg = json.load(open(os.path.join(ROOT, "configs", "t128_latent_a4.json")))

    rows = []
    # Stage-1 T128 (S=32768 = 16x2048, D=768, SwiGLU — exact pilot configs: I_s=448 GMoE, I_s=576 Latent)
    rows += _bench_single_layer_train(
        "t128_gmoe_g4",
        lambda: GroupedMoE(
            d_model=g4_cfg["d_model"], groups=g4_cfg["groups"],
            experts_per_group=g4_cfg["num_experts"], top_k=g4_cfg["top_k"],
            expert_ffn=g4_cfg["expert_ffn"], shared_ffn=g4_cfg["shared_ffn"],
            act="swiglu", aux_coef_base=g4_cfg["aux_coef"],
        ),
        (16, 2048, g4_cfg["d_model"]),
        {},
        iters=args.train_iters,
    )
    rows += _bench_single_layer_train(
        "t128_latent_a4",
        lambda: LatentMoE(
            d_model=la_cfg["d_model"], latent_dim=la_cfg["d_model"] // la_cfg["latent_alpha"],
            num_experts=la_cfg["num_experts"], top_k=la_cfg["top_k"],
            expert_ffn=la_cfg["expert_ffn"], shared_ffn=la_cfg["shared_ffn"],
            act="swiglu", aux_coef=la_cfg["aux_coef"],
        ),
        (16, 2048, la_cfg["d_model"]),
        {},
        iters=args.train_iters,
    )

    # Stage-2 Video CorrGDN2-128M (512sq B=4 T=8 -> L_tot = 4 + 8*1024 = 8196, D=1024, ReLU^2)
    rows += _bench_single_layer_train(
        "video_v2b_latent",
        lambda: VideoLatentMoE(
            d_model=1024, latent_dim=256, num_experts=512, top_k=48, expert_ffn=256, shared_ffn=1792,
        ),
        (4, 8196, 1024),
        {},
        iters=args.train_iters,
    )
    rows += _bench_single_layer_train(
        "video_v3_gmoe_g4",
        lambda: VideoGroupedMoE(
            d_model=1024, groups=4, experts_per_group=128, top_k=12, expert_ffn=256, shared_ffn=1216,
        ),
        (4, 8196, 1024),
        {"num_frames": 8, "num_prefix": 4},
        iters=args.train_iters,
    )
    rows += _bench_single_layer_train(
        "video_a1_gmoe_fs_1.02B",
        lambda: VideoGroupedMoE(
            d_model=1024, groups=4, experts_per_group=256, top_k=12, expert_ffn=256, shared_ffn=1152,
            frame_subset_m=32,
        ),
        (4, 8196, 1024),
        {"num_frames": 8, "num_prefix": 4},
        iters=args.train_iters,
    )
    return rows


# =============================================================================
# 4. CPU $0 Dry-Run
# =============================================================================


def dry_run():
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE, VideoLatentMoE
    from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE

    torch.manual_seed(0)
    checks = [
        ("t128_gmoe", GroupedMoE(32, 4, 8, 2, 16, shared_ffn=16), torch.randn(2, 6, 32), {}),
        ("t128_latent", LatentMoE(32, 16, 8, 2, 16, shared_ffn=16, shared_gate=True), torch.randn(2, 6, 32), {}),
        ("video_v2b", VideoLatentMoE(32, 16, 8, 2, 16, shared_ffn=16), torch.randn(2, 6, 32), {}),
        ("video_v3", VideoGroupedMoE(32, 4, 8, 2, 16, shared_ffn=16), torch.randn(2, 10, 32),
         {"num_frames": 2, "num_prefix": 2}),
        ("video_a1_fs", VideoGroupedMoE(32, 4, 8, 2, 16, shared_ffn=16, frame_subset_m=4), torch.randn(2, 10, 32),
         {"num_frames": 2, "num_prefix": 2}),
    ]
    for name, mod, x, kw in checks:
        mod.eval()
        with torch.no_grad():
            y_ref = mod(x, **kw)
            for mode in MODES:
                psm.patch_parallel_shared_moe(mod, mode=mode)
                y_m = mod(x, **kw)
                rel = float((y_m - y_ref).norm() / y_ref.norm().clamp_min(1e-12))
                assert rel < 1e-4, (name, mode, rel)
            psm.unpatch_parallel_shared_moe(mod)
        print(f"  {name:14s}: seq/stream/hgemm/both parity OK (rel < 1e-4)", flush=True)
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
            json.dump(out, f, indent=2)
        print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
