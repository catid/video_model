#!/usr/bin/env python3
"""End-to-End GB300 & 8x B300 Speedup Benchmark for ``gmoe_fast`` (Stage-1 T128 + Stage-2 Video CorrGDN2-128M).

Modes:
  --dry-run        $0 CPU verification: exact roofline schedules, 8x B300 scaling projections, tiny parity.
  --mode t128      Full 12-layer T128 (32,768 tok/step) training ablation ladder + inference (prefill/decode B=1/8/64).
  --mode video     CorrGDN2-128M 8-block FFN stack (512^2/640^2/1080p infer CUDA graphs + B=4,T=8 train fwd+bwd+opt).
  --mode all       Run both t128 + video + 8x B300 scaling summary and write JSON to --out.

Usage (always via gpu_lock.sh on GB300, <90s per burst):
  source /home/catid/video_model/gb300_speedup_lab/infra/env.sh
  /home/catid/video_model/gb300_speedup_lab/infra/gpu_lock.sh -- \
    $GB300_PYTHON gb300_speedup_lab/gmoe_vs_latentmoe/bench/bench_gmoe_fast_e2e.py --mode t128 \
      --out /home/catid/gb300_runs/moe_2611_36205/gmoe_fast/gmoe_fast_t128.json
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (REPO_ROOT, ROOT):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from gmoe_fast import (  # noqa: E402
    FastGMoEConfig,
    FusedBiasUpdate,
    FusedExpertAdamW,
    StaticGMoETrainGraph,
    accelerate_gmoe_model,
    compile_backbone_regional,
    compute_gmoe_roofline_schedule,
    fast_expert_infer_fwd,
    fused_rmsnorm_gmoe_fs_router,
    fused_rmsnorm_grouped_router,
    fused_shared_act,
    model_8xb300_scaling,
)
from moe_bench.model import GPT, ModelConfig  # noqa: E402
from moe_bench.train import param_groups  # noqa: E402


def _bench_cuda_ms(fn, warm: int = 3, iters: int = 8) -> float:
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
    return float(s.elapsed_time(e) / iters)


def _safe_max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float()
    bf = b.detach().float()
    if af.shape != bf.shape or (not bool(torch.isfinite(af).all())) or (not bool(torch.isfinite(bf).all())):
        return float("nan")
    if af.numel() == 0:
        return 0.0
    return float((af - bf).abs().max().item())


def _safe_max_list(vals: list[float]) -> float:
    if not vals or any(not math.isfinite(v) for v in vals):
        return float("nan")
    return max(vals)


def _graph_ms(fn, warm: int = 3, iters: int = 30, *, return_out: bool = False):
    dev = torch.device("cuda", torch.cuda.current_device())
    st = torch.cuda.Stream(device=dev)
    st.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(st), torch.no_grad():
        for _ in range(warm):
            fn()
    torch.cuda.current_stream(dev).wait_stream(st)
    g = torch.cuda.CUDAGraph()
    st.wait_stream(torch.cuda.current_stream(dev))
    with torch.no_grad(), torch.cuda.graph(g, stream=st):
        _out = fn()
    torch.cuda.current_stream(dev).wait_stream(st)
    torch.cuda.synchronize(dev)
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    ms = float(s.elapsed_time(e) / iters)
    out_raw = _out[0] if isinstance(_out, tuple) else _out
    out_snap = out_raw.detach().float().cpu().clone() if (return_out and isinstance(out_raw, torch.Tensor)) else None
    del g
    return (ms, out_snap) if return_out else ms


def run_dry_run() -> dict[str, Any]:
    from moe_bench.layers.moe_layers import GroupedMoE

    plans = {
        "t128_gmoe_g4": asdict(compute_gmoe_roofline_schedule(
            workload="T128_GMoE_G4_train", tokens_per_step=32768, groups=4, experts_per_group=256,
            top_k=8, d_sub=192, expert_ffn=192, n_moe_layers=12, act="swiglu",
        )),
        "video_v3_train": asdict(compute_gmoe_roofline_schedule(
            workload="Video_V3_train", tokens_per_step=4 * 8 * 1028, groups=4, experts_per_group=128,
            top_k=12, d_sub=256, expert_ffn=256, n_moe_layers=7, act="relu2",
        )),
        "video_a1_infer_512": asdict(compute_gmoe_roofline_schedule(
            workload="Video_A1_GMoE_FS_512sq", tokens_per_step=1028, groups=4, experts_per_group=256,
            top_k=12, d_sub=256, expert_ffn=256, n_moe_layers=7, act="relu2", frame_subset_m=32,
        )),
        "video_385b_fs_infer_512": asdict(compute_gmoe_roofline_schedule(
            workload="Video_3.85B_GMoE_FS_512sq", tokens_per_step=1028, groups=4, experts_per_group=1024,
            top_k=12, d_sub=256, expert_ffn=256, n_moe_layers=7, act="relu2", frame_subset_m=32,
        )),
    }
    scaling = {
        "t128_gmoe_g4_8xb300": asdict(model_8xb300_scaling(
            workload="T128_GMoE_G4", single_gpu_step_ms=95.0, single_gpu_opt_ms=7.0,
            n_moe_layers=12, tokens_per_rank=32768, groups=4, experts_per_group=256,
            d_sub=192, expert_ffn=192, top_k=8, act="swiglu",
        )),
        "video_a1_102b_8xb300": asdict(model_8xb300_scaling(
            workload="Video_A1_1.02B", single_gpu_step_ms=115.0, single_gpu_opt_ms=5.0,
            n_moe_layers=7, tokens_per_rank=4 * 8 * 1028, groups=4, experts_per_group=256,
            d_sub=256, expert_ffn=256, top_k=12, act="relu2",
        )),
    }

    # #1901 [P1-6c]: Execute real tiny deterministic CPU fwd+bwd+opt+bias parity check before DRY-RUN OK!
    torch.manual_seed(0)
    m_cpu_ref = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, bias_rate=0.05).train()
    m_cpu_fast = copy.deepcopy(m_cpu_ref).train()
    accelerate_gmoe_model(
        m_cpu_fast,
        FastGMoEConfig(use_fused_router=True, use_fast_experts=True, use_bf16_shadows=False, allow_tf32_router=False),
    )
    x_cpu_ref = torch.randn(2, 4, 32, dtype=torch.float32, requires_grad=True)
    x_cpu_fast = x_cpu_ref.detach().clone().requires_grad_(True)
    dy_cpu = torch.randn(2, 4, 32, dtype=torch.float32)
    y_cpu_ref = m_cpu_ref(x_cpu_ref)
    y_cpu_fast = m_cpu_fast(x_cpu_fast)
    assert getattr(m_cpu_fast, "_gmoe_fast_calls", 0) == 1, "CPU dry-run fast GMoE forward did not execute!"
    ((y_cpu_ref * dy_cpu).sum() + m_cpu_ref.aux_loss).backward()
    ((y_cpu_fast * dy_cpu).sum() + m_cpu_fast.aux_loss).backward()
    cpu_out_diff = _safe_max_abs_diff(y_cpu_fast, y_cpu_ref)
    cpu_dx_diff = _safe_max_abs_diff(x_cpu_fast.grad, x_cpu_ref.grad)
    cpu_dw_diffs = [
        _safe_max_abs_diff(p_f.grad, p_r.grad)
        for (_, p_r), (_, p_f) in zip(m_cpu_ref.named_parameters(), m_cpu_fast.named_parameters())
        if p_r.grad is not None and p_f.grad is not None
    ]
    cpu_dw_max = _safe_max_list(cpu_dw_diffs)
    torch.nn.utils.clip_grad_norm_(m_cpu_ref.parameters(), 1.0)
    opt_cpu_ref = torch.optim.AdamW(m_cpu_ref.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05)
    opt_cpu_fast = FusedExpertAdamW(
        m_cpu_fast.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.05, max_grad_norm=1.0,
    )
    opt_cpu_ref.step()
    opt_cpu_fast.step()
    m_cpu_ref.update_bias()
    FusedBiasUpdate([m_cpu_fast]).step()
    cpu_step_w_diff = _safe_max_list([
        _safe_max_abs_diff(p_f, p_r)
        for (_, p_r), (_, p_f) in zip(m_cpu_ref.named_parameters(), m_cpu_fast.named_parameters())
    ])
    cpu_bias_diff = _safe_max_abs_diff(m_cpu_fast.route_bias, m_cpu_ref.route_bias)
    cpu_parity_ok = (
        math.isfinite(cpu_out_diff)
        and math.isfinite(cpu_dx_diff)
        and math.isfinite(cpu_dw_max)
        and math.isfinite(cpu_step_w_diff)
        and math.isfinite(cpu_bias_diff)
        and cpu_out_diff < 1e-4
        and cpu_dx_diff < 1e-4
        and cpu_dw_max < 1e-4
        and cpu_step_w_diff < 1e-4
        and cpu_bias_diff < 1e-6
    )
    cpu_parity = {
        "y_maxdiff": cpu_out_diff,
        "dx_maxdiff": cpu_dx_diff,
        "dw_maxdiff": cpu_dw_max,
        "step1_weight_maxdiff": cpu_step_w_diff,
        "route_bias_maxdiff": cpu_bias_diff,
        "parity_ok": cpu_parity_ok,
    }
    assert cpu_parity_ok, f"Dry-run CPU parity check FAILED: {cpu_parity}"
    print("DRY-RUN OK", file=sys.stderr)
    return {"dry_run": True, "cpu_parity": cpu_parity, "plans": plans, "scaling_8xb300": scaling}


def bench_t128(bs: int = 16, phase: str = "all") -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out: dict[str, Any] = {"parity": {}, "train": {}, "infer": {}}

    # 0. Strict 12-layer T128 Forward + Loss + Bounded Grad Parity Gate (#1545 :157)
    if phase in ("eager", "all"):
        cfg_g = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", "t128_gmoe_g4.json"))))
        torch.manual_seed(0)
        m_ref = GPT(cfg_g).cuda()
        m_fast = GPT(cfg_g).cuda()
        m_fast.load_state_dict(m_ref.state_dict())
        pinfo = accelerate_gmoe_model(
            m_fast,
            FastGMoEConfig(use_fused_router=True, use_fast_experts=True, use_bf16_shadows=False),
        )
        assert pinfo["patched_t128"] == cfg_g.n_layers - cfg_g.first_moe_layer, f"unexpected patch count: {pinfo}"
        xp_g = torch.randint(0, cfg_g.vocab_size, (2, 256), device="cuda")
        yp_g = torch.randint(0, cfg_g.vocab_size, (2, 256), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lr_ref, loss_ref = m_ref(xp_g, yp_g)
            (loss_ref + m_ref.aux_loss()).backward()
            lr_fast, loss_fast = m_fast(xp_g, yp_g)
            (loss_fast + m_fast.aux_loss()).backward()
        for m_moe in m_fast.moe_layers():
            assert getattr(m_moe, "_gmoe_fast_calls", 0) > 0, "Fast GMoE forward did not run!"
        loss_diff = _safe_max_abs_diff(loss_fast, loss_ref)
        logit_diff = _safe_max_abs_diff(lr_fast, lr_ref)
        grad_diffs: list[float] = []
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_fast.named_parameters()):
            assert n1 == n2 and ((p1.grad is None) == (p2.grad is None)), f"grad presence mismatch on {n1}"
            if p1.grad is not None and p2.grad is not None:
                grad_diffs.append(_safe_max_abs_diff(p2.grad, p1.grad))
        max_gdiff = _safe_max_list(grad_diffs)
        parity_ok = (
            math.isfinite(loss_diff)
            and math.isfinite(logit_diff)
            and math.isfinite(max_gdiff)
            and loss_diff < 5e-2
            and logit_diff < 0.5
            and max_gdiff < 0.25
            and len(grad_diffs) > 0
        )
        out["parity"]["t128_train"] = {
            "patched_layers": pinfo["patched_t128"],
            "loss_abs_diff": loss_diff,
            "logit_max_diff": logit_diff,
            "max_param_grad_diff": max_gdiff,
            "n_checked_grads": len(grad_diffs),
            "parity_ok": parity_ok,
        }
        print(
            f"  [T128 parity] patched={pinfo['patched_t128']} loss_diff={loss_diff:.4e} "
            f"logit_diff={logit_diff:.4e} grad_diff={max_gdiff:.4e} ok={parity_ok}",
            flush=True,
        )
        assert parity_ok, f"T128 training parity gate FAILED: {out['parity']['t128_train']}"
        del m_ref, m_fast, xp_g, yp_g, lr_ref, lr_fast, loss_ref, loss_fast
        gc.collect()
        torch.cuda.empty_cache()

    def _run_train_variant(arm: str, label: str, *, fast_cfg: FastGMoEConfig | None = None,
                           use_fast_opt: bool = False, bf16_live_experts: bool = False,
                           regional_compile: bool = False, use_cudagraph: bool = False):
        cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", f"{arm}.json"))))
        torch.manual_seed(0)
        model = GPT(cfg).cuda()
        if bf16_live_experts:
            for m in model.moe_layers():
                m.experts.w1.data = m.experts.w1.data.to(torch.bfloat16)
                m.experts.w2.data = m.experts.w2.data.to(torch.bfloat16)
        if fast_cfg is not None:
            pi = accelerate_gmoe_model(model, fast_cfg)
            assert pi["patched_t128"] == cfg.n_layers - cfg.first_moe_layer
        if regional_compile:
            compile_backbone_regional(model)

        pgs = param_groups(model, 0.1)
        if use_fast_opt:
            opt = FusedExpertAdamW(
                pgs, lr=1.2e-3, betas=(0.9, 0.95), eps=1e-8, max_grad_norm=1.0,
                bf16_weight_shadows=(not bf16_live_experts), zero_grad_in_step=use_cudagraph,
            )
            bias_upd = FusedBiasUpdate(model.moe_layers()) if cfg.moe != "none" else None
        else:
            opt = torch.optim.AdamW(pgs, lr=1.2e-3, betas=(0.9, 0.95), eps=1e-8, fused=True)
            bias_upd = None

        x = torch.randint(0, cfg.vocab_size, (bs, cfg.seq_len), device="cuda")
        y = torch.randint(0, cfg.vocab_size, (bs, cfg.seq_len), device="cuda")

        if use_cudagraph and isinstance(opt, FusedExpertAdamW):
            # #1901 [P1-6c]: Verify Step-1 loss + updated-weight + route_bias parity of StaticGMoETrainGraph
            # against an identical eager Step-1 BEFORE entering best_overall!
            m_cg_ref = GPT(cfg).cuda()
            m_cg_ref.load_state_dict(model.state_dict())
            if bf16_live_experts:
                for m_r in m_cg_ref.moe_layers():
                    m_r.experts.w1.data = m_r.experts.w1.data.to(torch.bfloat16)
                    m_r.experts.w2.data = m_r.experts.w2.data.to(torch.bfloat16)
            if fast_cfg is not None:
                accelerate_gmoe_model(m_cg_ref, fast_cfg)
            opt_cg_ref = FusedExpertAdamW(
                param_groups(m_cg_ref, 0.1),
                lr=1.2e-3,
                betas=(0.9, 0.95),
                eps=1e-8,
                max_grad_norm=1.0,
                bf16_weight_shadows=(not bf16_live_experts),
                zero_grad_in_step=True,
            )
            bu_cg_ref = FusedBiasUpdate(m_cg_ref.moe_layers()) if cfg.moe != "none" else None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss_ref_s1 = m_cg_ref(x, y)
                aux_ref_s1 = m_cg_ref.aux_loss()
                (loss_ref_s1 + (aux_ref_s1 if aux_ref_s1 is not None else 0.0)).backward()
            opt_cg_ref.step()
            if bu_cg_ref is not None:
                bu_cg_ref.step()
            ref_loss_s1_cpu = loss_ref_s1.detach().float().cpu().clone()
            ref_w1_s1_cpu = (
                m_cg_ref.moe_layers()[0].experts.w1.detach().float().cpu().clone()
                if m_cg_ref.moe_layers()
                else next(m_cg_ref.parameters()).detach().float().cpu().clone()
            )
            ref_rb_s1_cpu = (
                m_cg_ref.moe_layers()[0].route_bias.detach().float().cpu().clone()
                if m_cg_ref.moe_layers()
                else None
            )
            del m_cg_ref, opt_cg_ref, bu_cg_ref, loss_ref_s1
            gc.collect()
            torch.cuda.empty_cache()

            tg = StaticGMoETrainGraph(model, opt, x, y, use_bf16_autocast=True, warmup=3)
            cg_loss_s1 = tg.step()
            cg_loss_diff = _safe_max_abs_diff(cg_loss_s1.detach().float().cpu(), ref_loss_s1_cpu)
            cg_w1_cur = (
                model.moe_layers()[0].experts.w1.detach().float().cpu()
                if model.moe_layers()
                else next(model.parameters()).detach().float().cpu()
            )
            cg_w1_diff = _safe_max_abs_diff(cg_w1_cur, ref_w1_s1_cpu)
            cg_rb_diff = (
                _safe_max_abs_diff(model.moe_layers()[0].route_bias.detach().float().cpu(), ref_rb_s1_cpu)
                if (ref_rb_s1_cpu is not None and model.moe_layers())
                else 0.0
            )
            cg_parity_ok = (
                math.isfinite(cg_loss_diff)
                and math.isfinite(cg_w1_diff)
                and math.isfinite(cg_rb_diff)
                and cg_loss_diff < 5e-2
                and cg_w1_diff < 5e-2
                and cg_rb_diff < 1e-3
            )
            out["parity"][f"{label}_step1"] = {
                "loss_abs_diff": cg_loss_diff,
                "w1_step1_maxdiff": cg_w1_diff,
                "route_bias_step1_maxdiff": cg_rb_diff,
                "parity_ok": cg_parity_ok,
            }
            print(
                f"  [T128 CG parity] {label} loss_diff={cg_loss_diff:.4e} w1_diff={cg_w1_diff:.4e} "
                f"rb_diff={cg_rb_diff:.4e} ok={cg_parity_ok}",
                flush=True,
            )
            assert cg_parity_ok, f"T128 CUDAGraph Step-1 parity gate FAILED: {out['parity'][f'{label}_step1']}"
            ms = _bench_cuda_ms(lambda: tg.step(), warm=2, iters=8)
            del tg
        else:
            def _step():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                    aux = model.aux_loss()
                    obj = loss + (aux if aux is not None else 0.0)
                obj.backward()
                if use_fast_opt:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if bias_upd is not None:
                        bias_upd.step()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if cfg.moe != "none":
                        model.update_moe_bias()

            ms = _bench_cuda_ms(_step, warm=3, iters=6)

        tok_s = (bs * cfg.seq_len) / (ms * 1e-3)
        out["train"][label] = {"step_ms": ms, "tok_s": tok_s}
        print(f"  [T128 train] {label:42s} | {ms:6.2f} ms/step | {tok_s/1e3:6.1f} ktok/s", flush=True)
        del model, opt, x, y
        gc.collect()
        torch.cuda.empty_cache()
        return ms

    dense_ms = stock_ms = best_eager_ms = best_cg_ms = None
    dense_rc_ms = best_rc_ms = None

    if phase in ("eager", "all"):
        dense_ms = _run_train_variant("t128_dense", "dense_128m_eager")
        stock_ms = _run_train_variant("t128_gmoe_g4", "gmoe_g4_stock_eager")
        ms_ro = _run_train_variant(
            "t128_gmoe_g4", "gmoe_g4_fast_router_only",
            fast_cfg=FastGMoEConfig(use_fused_router=True, use_fast_experts=False, use_bf16_shadows=False),
        )
        ms_re = _run_train_variant(
            "t128_gmoe_g4", "gmoe_g4_fast_router_experts",
            fast_cfg=FastGMoEConfig(use_fused_router=True, use_fast_experts=True, use_bf16_shadows=False),
        )
        ms_sh = _run_train_variant(
            "t128_gmoe_g4", "gmoe_g4_fast_all_fused_opt_shadows",
            fast_cfg=FastGMoEConfig(use_fused_router=True, use_fast_experts=True, use_bf16_shadows=True),
            use_fast_opt=True,
        )
        ms_bfl = _run_train_variant(
            "t128_gmoe_g4", "gmoe_g4_fast_bf16_live_fused_opt",
            fast_cfg=FastGMoEConfig(use_fused_router=True, use_fast_experts=True, use_bf16_shadows=False),
            use_fast_opt=True, bf16_live_experts=True,
        )
        eager_fast_cands = [x for x in (ms_ro, ms_re, ms_sh, ms_bfl) if x is not None]
        best_eager_ms = min(eager_fast_cands) if eager_fast_cands else None
        best_cg_ms = _run_train_variant(
            "t128_gmoe_g4", "gmoe_g4_fast_bf16_live_cudagraph",
            fast_cfg=FastGMoEConfig(use_fused_router=True, use_fast_experts=True, use_bf16_shadows=False),
            use_fast_opt=True, bf16_live_experts=True, use_cudagraph=True,
        )

        # T128 Inference CUDAGraph parity & throughput (with realistic non-zero 64-token KV history! #1545 :298)
        infer_ref_outs: dict[str, torch.Tensor] = {}
        for arm, tag, fast_icfg in [
            ("t128_dense", "dense_128m", None),
            ("t128_gmoe_g4", "gmoe_g4_stock", None),
            ("t128_gmoe_g4", "gmoe_g4_fast_bf16", FastGMoEConfig(
                use_fused_router=True, use_fast_experts=True, use_horiz_proj=False,
                use_side_stream_infer=True, prefer_gluon_decode=True, infer_wfmt="bf16",
            )),
            ("t128_gmoe_g4", "gmoe_g4_fast_w4a8", FastGMoEConfig(
                use_fused_router=True, use_fast_experts=True, use_horiz_proj=False,
                use_side_stream_infer=True, prefer_gluon_decode=True, infer_wfmt="w4a8",
                allow_cudagraph_quant_cache=True,
            )),
        ]:
            cfg = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", f"{arm}.json"))))
            torch.manual_seed(0)
            model = GPT(cfg).cuda().eval()
            if fast_icfg is not None:
                pi = accelerate_gmoe_model(model, fast_icfg)
                assert pi["patched_t128"] == cfg.n_layers - cfg.first_moe_layer
            res_i: dict[str, float] = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                # Prefill 2k — verify parity on ACTUAL timed CUDAGraph replay output (#1635 #8)!
                torch.manual_seed(123)
                xp = torch.randint(0, cfg.vocab_size, (1, 2048), device="cuda")
                pref_ms, yp_replay = _graph_ms(lambda: model(xp), warm=2, iters=15, return_out=True)
                assert yp_replay is not None and bool(torch.isfinite(yp_replay).all()), f"{tag} prefill replay non-finite!"
                res_i["prefill_2k_ms"] = pref_ms
                if tag == "gmoe_g4_stock":
                    infer_ref_outs["prefill_2k"] = yp_replay
                elif tag == "gmoe_g4_fast_bf16":
                    pdiff = _safe_max_abs_diff(yp_replay, infer_ref_outs["prefill_2k"])
                    out["parity"]["t128_infer_prefill_2k_maxdiff"] = pdiff
                    assert math.isfinite(pdiff) and pdiff < 0.25, f"T128 prefill replay parity failed: {pdiff}"
                elif tag == "gmoe_g4_fast_w4a8":
                    pdiff_q = _safe_max_abs_diff(yp_replay, infer_ref_outs["prefill_2k"])
                    out["parity"]["t128_infer_w4a8_prefill_2k_maxdiff"] = pdiff_q
                    assert math.isfinite(pdiff_q) and pdiff_q < 5.0, f"T128 W4A8 prefill replay sanity failed: {pdiff_q}"
                # Decode B=1, 8, 64 with populated 64-token KV history (#1545 :298 & #1635 #8)
                for b_dec in (1, 8, 64):
                    caches = model.make_cache(b_dec, 128, "cuda", dtype=torch.bfloat16)
                    torch.manual_seed(200 + b_dec)
                    x_hist = torch.randint(0, cfg.vocab_size, (b_dec, 64), device="cuda")
                    _ = model(x_hist, caches=caches, pos=0)
                    xd = torch.randint(0, cfg.vocab_size, (b_dec, 1), device="cuda")
                    dec_ms, yd_replay = _graph_ms(
                        lambda: model(xd, caches=caches, pos=64), warm=2, iters=30, return_out=True,
                    )
                    assert yd_replay is not None and bool(torch.isfinite(yd_replay).all()), f"{tag} decode B={b_dec} replay non-finite!"
                    res_i[f"decode_B{b_dec}_ms"] = dec_ms
                    if tag == "gmoe_g4_stock":
                        infer_ref_outs[f"decode_B{b_dec}"] = yd_replay
                    elif tag == "gmoe_g4_fast_bf16":
                        ddiff = _safe_max_abs_diff(yd_replay, infer_ref_outs[f"decode_B{b_dec}"])
                        out["parity"][f"t128_infer_decode_B{b_dec}_maxdiff"] = ddiff
                        assert math.isfinite(ddiff) and ddiff < 0.25, f"T128 decode B={b_dec} replay parity failed: {ddiff}"
                    elif tag == "gmoe_g4_fast_w4a8":
                        ddiff_q = _safe_max_abs_diff(yd_replay, infer_ref_outs[f"decode_B{b_dec}"])
                        out["parity"][f"t128_infer_w4a8_decode_B{b_dec}_maxdiff"] = ddiff_q
                        assert math.isfinite(ddiff_q) and ddiff_q < 5.0, f"T128 W4A8 decode B={b_dec} replay sanity failed: {ddiff_q}"
            out["infer"][tag] = res_i
            print(
                f"  [T128 infer] {tag:18s} | prefill2k={res_i['prefill_2k_ms']:.2f} ms | "
                f"B1={res_i['decode_B1_ms']:.3f} | B8={res_i['decode_B8_ms']:.3f} | B64={res_i['decode_B64_ms']:.3f} ms",
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()

    if phase in ("compile", "all"):
        # #1901 [P1-6c]: Strict T128 regional-compile + BF16-live training fwd/loss/grad parity gate BEFORE best_overall!
        cfg_rc = ModelConfig(**json.load(open(os.path.join(ROOT, "configs", "t128_gmoe_g4.json"))))
        torch.manual_seed(0)
        m_rc_ref = GPT(cfg_rc).cuda()
        m_rc_fast = GPT(cfg_rc).cuda()
        m_rc_fast.load_state_dict(m_rc_ref.state_dict())
        for m_moe_rc in m_rc_fast.moe_layers():
            m_moe_rc.experts.w1.data = m_moe_rc.experts.w1.data.to(torch.bfloat16)
            m_moe_rc.experts.w2.data = m_moe_rc.experts.w2.data.to(torch.bfloat16)
        pinfo_rc = accelerate_gmoe_model(
            m_rc_fast,
            FastGMoEConfig(use_fused_router=True, use_fast_experts=True, use_bf16_shadows=False),
        )
        n_rc_sub = compile_backbone_regional(m_rc_fast)
        assert n_rc_sub > 0, "compile_backbone_regional compiled 0 submodules!"
        xp_rc = torch.randint(0, cfg_rc.vocab_size, (2, 256), device="cuda")
        yp_rc = torch.randint(0, cfg_rc.vocab_size, (2, 256), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lr_rc_ref, loss_rc_ref = m_rc_ref(xp_rc, yp_rc)
            (loss_rc_ref + m_rc_ref.aux_loss()).backward()
            lr_rc_fast, loss_rc_fast = m_rc_fast(xp_rc, yp_rc)
            (loss_rc_fast + m_rc_fast.aux_loss()).backward()
        rc_loss_diff = _safe_max_abs_diff(loss_rc_fast, loss_rc_ref)
        rc_logit_diff = _safe_max_abs_diff(lr_rc_fast, lr_rc_ref)
        rc_gdiffs: list[float] = []
        for (n1, p1), (n2, p2) in zip(m_rc_ref.named_parameters(), m_rc_fast.named_parameters()):
            assert n1 == n2 and ((p1.grad is None) == (p2.grad is None)), f"RC grad presence mismatch on {n1}"
            if p1.grad is not None and p2.grad is not None:
                rc_gdiffs.append(_safe_max_abs_diff(p2.grad, p1.grad))
        rc_max_gdiff = _safe_max_list(rc_gdiffs)
        rc_parity_ok = (
            math.isfinite(rc_loss_diff)
            and math.isfinite(rc_logit_diff)
            and math.isfinite(rc_max_gdiff)
            and rc_loss_diff < 5e-2
            and rc_logit_diff < 0.5
            and rc_max_gdiff < 0.25
            and len(rc_gdiffs) > 0
        )
        out["parity"]["t128_regional_compile_train"] = {
            "patched_layers": pinfo_rc["patched_t128"],
            "compiled_submodules": n_rc_sub,
            "loss_abs_diff": rc_loss_diff,
            "logit_max_diff": rc_logit_diff,
            "max_param_grad_diff": rc_max_gdiff,
            "n_checked_grads": len(rc_gdiffs),
            "parity_ok": rc_parity_ok,
        }
        print(
            f"  [T128 RC parity] compiled={n_rc_sub} loss_diff={rc_loss_diff:.4e} "
            f"logit_diff={rc_logit_diff:.4e} grad_diff={rc_max_gdiff:.4e} ok={rc_parity_ok}",
            flush=True,
        )
        assert rc_parity_ok, f"T128 regional-compile parity gate FAILED: {out['parity']['t128_regional_compile_train']}"
        del m_rc_ref, m_rc_fast, xp_rc, yp_rc, lr_rc_ref, lr_rc_fast, loss_rc_ref, loss_rc_fast
        gc.collect()
        torch.cuda.empty_cache()

        dense_rc_ms = _run_train_variant("t128_dense", "dense_128m_regional_compile", regional_compile=True)
        best_rc_ms = _run_train_variant(
            "t128_gmoe_g4", "gmoe_g4_fast_bf16_live_regional_compile",
            fast_cfg=FastGMoEConfig(use_fused_router=True, use_fast_experts=True, use_bf16_shadows=False),
            use_fast_opt=True, bf16_live_experts=True, regional_compile=True,
        )

    all_fast_cands = [
        float(v["step_ms"])
        for k, v in out["train"].items()
        if k.startswith("gmoe_g4_fast_") and isinstance(v, dict) and v.get("step_ms") is not None
    ]
    cands = all_fast_cands if all_fast_cands else [x for x in (best_eager_ms, best_cg_ms, best_rc_ms) if x is not None]
    best_overall = min(cands) if cands else 0.0
    out["summary"] = {
        "phase": phase,
        "dense_eager_ms": dense_ms,
        "dense_regional_compile_ms": dense_rc_ms,
        "gmoe_stock_ms": stock_ms,
        "gmoe_fast_best_eager_ms": best_eager_ms,
        "gmoe_fast_cudagraph_ms": best_cg_ms,
        "gmoe_fast_best_rc_ms": best_rc_ms,
        "gmoe_fast_best_overall_ms": best_overall,
        "ratio_stock_vs_dense": (stock_ms / dense_ms) if (stock_ms and dense_ms) else None,
        "ratio_fast_vs_dense_eager": (best_eager_ms / dense_ms) if (best_eager_ms and dense_ms) else None,
        "ratio_fast_cg_vs_dense_eager": (best_cg_ms / dense_ms) if (best_cg_ms and dense_ms) else None,
        "ratio_fast_rc_vs_dense_rc": (best_rc_ms / dense_rc_ms) if (best_rc_ms and dense_rc_ms) else None,
        "speedup_stock_vs_best": (stock_ms / best_overall) if (stock_ms and best_overall) else None,
        "scaling_8xb300": asdict(model_8xb300_scaling(
            workload="T128_GMoE_G4", single_gpu_step_ms=best_overall if best_overall > 0 else 85.0,
            single_gpu_opt_ms=4.5, n_moe_layers=12, tokens_per_rank=bs * 2048,
            groups=4, experts_per_group=256, d_sub=192, expert_ffn=192, top_k=8, act="swiglu",
        )),
    }
    return out


def bench_video() -> dict[str, Any]:
    """CorrGDN2-128M 8-block FFN stack: 512^2 / 640^2 / 1080p inference CUDA graphs + B=4,T=8 training step."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE
    from moe_bench.kernels import expert_ops as eo
    from moe_bench.kernels import fused_router_sort as frs
    from moe_bench.kernels import triton_grouped as tg

    torch.backends.cuda.matmul.allow_tf32 = True
    D_VID = 1024
    out: dict[str, Any] = {"infer": {}, "train_ffn_stack": {}}

    # 1. Inference 512^2 / 640^2 / 1080p across Dense vs GMoE-FS (1.02B N=256 & 3.85B N=1024)
    for rname, T in [("512sq", 1028), ("640sq", 1604), ("1080p", 8100)]:
        torch.manual_seed(0)
        x = torch.randn(T, D_VID, device="cuda", dtype=torch.bfloat16)
        dw1 = (torch.randn(5376, D_VID, device="cuda") * 0.02).bfloat16()
        dw2 = (torch.randn(D_VID, 5376, device="cuda") * 0.02).bfloat16()
        dense_1b = _graph_ms(lambda: F.linear(torch.relu(F.linear(x, dw1)).square(), dw2))
        dense_8b = dense_1b * 8.0
        res_r: dict[str, Any] = {"T": T, "dense_8b_ms": dense_8b}

        for arm_idx, (arm_name, N, i_s) in enumerate([("a1_102b_n256_m32", 256, 1152), ("fs_385b_n1024_m32", 1024, 768)]):
            torch.manual_seed(100 + arm_idx)
            G, M, k, ds, de = 4, 32, 12, 256, 256
            proj = (torch.randn(D_VID, D_VID, device="cuda") * 0.02).bfloat16()
            merge = (torch.randn(D_VID, D_VID, device="cuda") * 0.02).bfloat16()
            nw = torch.ones(D_VID, device="cuda", dtype=torch.float32)
            rw = (torch.randn(G, N, ds, device="cuda") * 0.02).float()
            ew1 = (torch.randn(G * N, de, ds, device="cuda") * 0.02).bfloat16()
            ew2 = (torch.randn(G * N, ds, de, device="cuda") * 0.02).bfloat16()
            sw1 = (torch.randn(i_s, D_VID, device="cuda") * 0.02).bfloat16()
            sw2 = (torch.randn(D_VID, i_s, device="cuda") * 0.02).bfloat16()

            def _stock_fs():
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

            def _fast_fs():
                z_pre = F.linear(x, proj)
                sh_act = torch.relu(F.linear(x, sw1)).square()
                r = fused_rmsnorm_gmoe_fs_router(
                    z_pre, rw, M, k, num_frames=1, num_prefix=0, batch_size=1,
                    norm_w=nw, scale=math.sqrt(G), compute_sort=True, sort_compact=True, with_metrics=False,
                )
                y_ = fast_expert_infer_fwd(
                    r["z_out"].reshape(T * G, ds), None, r["gate"], ew1, ew2, act="relu2",
                    route=r, active_experts=r["active_experts"], experts_per_group=N, prefer_gluon_decode=True,
                )
                return F.linear(y_.reshape(T, D_VID), merge) + F.linear(sh_act, sw2)

            with torch.no_grad():
                stock_1b, y_stock_rep = _graph_ms(_stock_fs, return_out=True)
                fast_1b, y_fast_rep = _graph_ms(_fast_fs, return_out=True)
                assert y_stock_rep is not None and y_fast_rep is not None
                mdiff = _safe_max_abs_diff(y_fast_rep, y_stock_rep)
                assert math.isfinite(mdiff) and mdiff < 2e-2, f"Video infer replay parity failed ({rname} {arm_name}): {mdiff}"
            # CorrGDN2-128M has 1 dense FFN block + 7 MoE FFN blocks (#1545 :419: compare vs dense_8b = 8 * dense_1b)
            stock_8b = dense_1b + 7.0 * stock_1b
            fast_8b = dense_1b + 7.0 * fast_1b
            res_r[arm_name] = {
                "parity_max_diff": mdiff,
                "stock_1b_ms": stock_1b,
                "fast_1b_ms": fast_1b,
                "stock_8b_ms": stock_8b,
                "fast_8b_ms": fast_8b,
                "speedup_moe_block": stock_1b / fast_1b,
                "speedup": stock_8b / fast_8b,
                "stock_vs_dense": stock_8b / dense_8b,
                "fast_vs_dense": fast_8b / dense_8b,
            }
            print(
                f"  [Video infer {rname:5s}] {arm_name:18s} | maxdiff={mdiff:.2e} | Dense={dense_8b:.3f} ms | "
                f"Stock={stock_8b:.3f} ms ({stock_8b/dense_8b:.2f}x) | "
                f"gmoe_fast={fast_8b:.3f} ms ({fast_8b/dense_8b:.2f}x vs Dense, {stock_8b/fast_8b:.2f}x faster!)",
                flush=True,
            )
            del proj, merge, nw, rw, ew1, ew2, sw1, sw2
        out["infer"][rname] = res_r
        del x, dw1, dw2
        torch.cuda.empty_cache()

    # 2. Video Training FFN Stack (B=4, T=8 -> 32,772 tokens, 7 MoE blocks, V3 N'=128 & A1 N'=256 M=32)
    B, T_f, N_f, R_pre = 4, 8, 1024, 4
    L_tot = R_pre + T_f * N_f
    for arm_lbl, n_exp, fs_m, i_s in [
        ("V3_gmoe_n128", 128, None, 1216),
        ("A1_gmoe_fs_n256_m32", 256, 32, 1152),
        ("FS_385B_n1024_m32", 1024, 32, 768),
    ]:
        torch.manual_seed(0)
        x_tr = torch.randn(B, L_tot, D_VID, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy_tr = torch.randn_like(x_tr.detach())

        # Strict parity gate before timing training block (#1545 :472 & #1549 §1/§2c)
        torch.manual_seed(0)
        m_vref = VideoGroupedMoE(
            d_model=D_VID, groups=4, experts_per_group=n_exp, top_k=12,
            expert_ffn=256, shared_ffn=i_s, frame_subset_m=fs_m, norm_affine=False,
        ).cuda()
        m_vfast = VideoGroupedMoE(
            d_model=D_VID, groups=4, experts_per_group=n_exp, top_k=12,
            expert_ffn=256, shared_ffn=i_s, frame_subset_m=fs_m, norm_affine=False,
        ).cuda()
        m_vfast.load_state_dict(m_vref.state_dict())
        pv = accelerate_gmoe_model(m_vfast, FastGMoEConfig())
        assert pv["patched_video"] == 1
        x_p = torch.randn(1, R_pre + 2 * 64, D_VID, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        x_p2 = x_p.detach().clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yr = m_vref(x_p, num_frames=2, num_prefix=R_pre)
            yf = m_vfast(x_p2, num_frames=2, num_prefix=R_pre)
        assert getattr(m_vfast, "_gmoe_fast_calls", 0) == 1, f"{arm_lbl}: fast VideoGroupedMoE path did not execute!"
        v_ydiff = _safe_max_abs_diff(yf, yr)
        (yr.float().sum() + m_vref.aux_loss).backward()
        (yf.float().sum() + m_vfast.aux_loss).backward()
        assert x_p.grad is not None and x_p2.grad is not None, f"{arm_lbl}: missing input grad"
        v_dxdiff = _safe_max_abs_diff(x_p2.grad, x_p.grad)
        v_gdiffs: list[float] = []
        for (vn1, p1), (vn2, p2) in zip(m_vref.named_parameters(), m_vfast.named_parameters()):
            assert vn1 == vn2 and ((p1.grad is None) == (p2.grad is None)), f"{arm_lbl}: grad presence mismatch on {vn1}"
            if p1.grad is not None and p2.grad is not None:
                v_gdiffs.append(_safe_max_abs_diff(p2.grad, p1.grad))
        v_max_wdiff = _safe_max_list(v_gdiffs)
        assert (
            math.isfinite(v_ydiff)
            and math.isfinite(v_dxdiff)
            and math.isfinite(v_max_wdiff)
            and v_ydiff < 5e-2
            and v_dxdiff < 5e-2
            and v_max_wdiff < 0.25
        ), f"Video train parity failed ({arm_lbl}): y={v_ydiff}, dx={v_dxdiff}, dw={v_max_wdiff}"
        out["train_ffn_stack"][f"{arm_lbl}__parity"] = {
            "y_maxdiff": v_ydiff,
            "dx_maxdiff": v_dxdiff,
            "dw_maxdiff": v_max_wdiff,
            "fast_calls": int(m_vfast._gmoe_fast_calls),
            "parity_ok": True,
        }
        # Save matched initial state_dict so both stock & fast arms start from 100% identical weights (#1545 :479)!
        base_vstate = copy.deepcopy(m_vref.state_dict())
        del m_vref, m_vfast, x_p, x_p2, yr, yf
        torch.cuda.empty_cache()

        for variant in ("stock", "gmoe_fast_bf16_opt"):
            mod = VideoGroupedMoE(
                d_model=D_VID, groups=4, experts_per_group=n_exp, top_k=12,
                expert_ffn=256, shared_ffn=i_s, frame_subset_m=fs_m, norm_affine=False,
            ).cuda()
            mod.load_state_dict(base_vstate)
            if variant == "gmoe_fast_bf16_opt":
                mod.experts.w1.data = mod.experts.w1.data.to(torch.bfloat16)
                mod.experts.w2.data = mod.experts.w2.data.to(torch.bfloat16)
                accelerate_gmoe_model(mod, FastGMoEConfig(use_bf16_shadows=False))
                opt = FusedExpertAdamW(
                    mod.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, max_grad_norm=1.0,
                )
                bias_upd = FusedBiasUpdate([mod])
            else:
                opt = torch.optim.AdamW(
                    mod.parameters(), lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True,
                )
                bias_upd = None

            def _step_1b():
                x_tr.grad = None
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y_ = mod(x_tr, num_frames=T_f, num_prefix=R_pre)
                (y_ * dy_tr).sum().add(mod.aux_loss).backward()
                if variant == "stock":
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                x_tr.grad = None
                if bias_upd is not None:
                    bias_upd.step()
                else:
                    mod.update_bias()

            ms_1b = _bench_cuda_ms(_step_1b, warm=2, iters=5)
            if variant == "gmoe_fast_bf16_opt":
                assert getattr(mod, "_gmoe_fast_calls", 0) >= 7, "VideoGroupedMoE fast path did not run during bench!"
            out["train_ffn_stack"][f"{arm_lbl}__{variant}"] = {"ms_per_block": ms_1b, "ms_7_blocks": ms_1b * 7.0}
            print(f"  [Video train 7L] {arm_lbl:20s} {variant:20s} | {ms_1b:.2f} ms/blk -> {ms_1b*7:.2f} ms (7 blocks)", flush=True)
            del mod, opt
            gc.collect()
            torch.cuda.empty_cache()
        del base_vstate

    return out


def bench_micro() -> dict[str, Any]:
    """Component-level GB300 microbenchmarks (T128 single-layer x12 scaling): router, experts, shared act, optimizer."""
    from gmoe_fast import fast_expert_ffn
    from moe_bench.kernels.expert_ops import expert_ffn
    from moe_bench.layers.routing import expert_counts, grouped_topk_route

    torch.backends.cuda.matmul.allow_tf32 = True
    out: dict[str, Any] = {}
    T, G, N, K, d_sub, Fdim = 32768, 4, 256, 8, 192, 192
    D = G * d_sub

    # 1. Router prologue fwd + bwd (T=32768, G=4, N=256, K=8, d_sub=192)
    z_pre = torch.randn(T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(D, device="cuda", dtype=torch.float32, requires_grad=True)
    rw = (torch.randn(G, N, d_sub, device="cuda", dtype=torch.float32) * 0.02).requires_grad_(True)
    rb = torch.zeros(G, N, device="cuda", dtype=torch.float32)
    dz = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    dg = torch.randn(T * G, K, device="cuda", dtype=torch.float32)

    def _stock_router():
        z_pre.grad = nw.grad = rw.grad = None
        zf = F.rms_norm(z_pre.float(), (D,), nw, 1e-6) * math.sqrt(G)
        zg = zf.view(T, G, d_sub)
        logits = torch.einsum("tgd,gnd->tgn", zg, rw)
        fidx, gate, probs = grouped_topk_route(logits, K, rb, "softmax", False)
        cnt = expert_counts(fidx, G * N).view(G, N)
        aux = 1e-3 * N * ((cnt.float() / T) * probs.mean(0)).sum()
        z_out = zf.to(torch.bfloat16)
        loss = (z_out * dz).sum() + (gate * dg).sum() + aux
        loss.backward()

    def _fast_router():
        z_pre.grad = nw.grad = rw.grad = None
        rr = fused_rmsnorm_grouped_router(
            z_pre, rw, K, norm_w=nw, route_bias=rb, scale=math.sqrt(G),
            norm_mode="global", norm_topk=False, aux_coef_base=1e-3, recalibrate_aux=False, with_stats=True,
        )
        loss = (rr["z_out"] * dz).sum() + (rr["gate"] * dg).sum() + rr["aux_loss"]
        loss.backward()

    ms_sr = _bench_cuda_ms(_stock_router, warm=3, iters=10)
    ms_fr = _bench_cuda_ms(_fast_router, warm=3, iters=10)
    out["router_prologue_fb_1L"] = {"stock_ms": ms_sr, "fast_ms": ms_fr, "x12_stock_ms": ms_sr * 12, "x12_fast_ms": ms_fr * 12, "speedup": ms_sr / ms_fr}
    print(f"  [Micro router 1L fb] stock={ms_sr:.3f} ms ({ms_sr*12:.2f} x12) | fast={ms_fr:.3f} ms ({ms_fr*12:.2f} x12) | {ms_sr/ms_fr:.2f}x", flush=True)

    # 2. Routed experts fwd + bwd (S=32768*4=131072, E=1024, K=8, D=192, F=192, SwiGLU)
    S, E = T * G, G * N
    xe = torch.randn(S, d_sub, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.randint(0, E, (S, K), device="cuda", dtype=torch.int32)
    gate = torch.rand(S, K, device="cuda", dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(E, 2 * Fdim, d_sub, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_(True)
    w2 = (torch.randn(E, d_sub, Fdim, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_(True)
    dy = torch.randn(S, d_sub, device="cuda", dtype=torch.bfloat16)

    def _stock_exp():
        xe.grad = gate.grad = w1.grad = w2.grad = None
        y = expert_ffn(xe, idx, gate, w1, w2, 0)
        y.backward(dy)

    def _fast_exp():
        xe.grad = gate.grad = w1.grad = w2.grad = None
        y = fast_expert_ffn(xe, idx, gate, w1, w2, act="swiglu", use_gluon_fc2=False)
        y.backward(dy)

    def _fast_exp_gluon():
        xe.grad = gate.grad = w1.grad = w2.grad = None
        y = fast_expert_ffn(xe, idx, gate, w1, w2, act="swiglu", use_gluon_fc2=True, use_gluon_experts=False)
        y.backward(dy)

    ms_se = _bench_cuda_ms(_stock_exp, warm=3, iters=8)
    ms_fe = _bench_cuda_ms(_fast_exp, warm=3, iters=8)
    ms_feg = _bench_cuda_ms(_fast_exp_gluon, warm=3, iters=8)
    out["experts_fb_1L"] = {
        "stock_ms": ms_se, "fast_ms": ms_fe, "fast_gluon_fc2_ms": ms_feg,
        "x12_stock_ms": ms_se * 12, "x12_fast_ms": ms_fe * 12, "x12_fast_gluon_ms": ms_feg * 12,
        "speedup": ms_se / ms_fe, "speedup_gluon": ms_se / ms_feg,
    }
    print(f"  [Micro experts 1L fb] stock={ms_se:.3f} ms ({ms_se*12:.2f} x12) | fast={ms_fe:.3f} ms ({ms_fe*12:.2f} x12, {ms_se/ms_fe:.2f}x) | +gluon_fc2={ms_feg:.3f} ms ({ms_feg*12:.2f} x12, {ms_se/ms_feg:.2f}x)", flush=True)

    # 3. Shared SwiGLU activation fwd+bwd (T=32768, I_s=448 -> H=896)
    hs = torch.randn(T, 896, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    da = torch.randn(T, 448, device="cuda", dtype=torch.bfloat16)

    def _stock_sact():
        hs.grad = None
        g_, u_ = hs.chunk(2, dim=-1)
        (F.silu(g_) * u_).backward(da)

    def _fast_sact():
        hs.grad = None
        fused_shared_act(hs, act="swiglu").backward(da)

    ms_sa = _bench_cuda_ms(_stock_sact, warm=3, iters=15)
    ms_fa = _bench_cuda_ms(_fast_sact, warm=3, iters=15)
    out["shared_act_fb_1L"] = {"stock_ms": ms_sa, "fast_ms": ms_fa, "x12_stock_ms": ms_sa * 12, "x12_fast_ms": ms_fa * 12, "speedup": ms_sa / ms_fa}
    print(f"  [Micro sh_act 1L fb] stock={ms_sa:.3f} ms ({ms_sa*12:.2f} x12) | fast={ms_fa:.3f} ms ({ms_fa*12:.2f} x12) | {ms_sa/ms_fa:.2f}x", flush=True)

    # 4. 1.36B-param optimizer step: fresh cloned params, unclipped grads, & matched betas/wd per arm (#1545 :617)!
    del z_pre, nw, rw, rb, dz, dg, xe, idx, gate, w1, w2, dy, hs, da
    torch.cuda.empty_cache()

    torch.manual_seed(42)
    base_w = [torch.randn(1024, 384, 192, device="cuda") for _ in range(12)] + [
        torch.randn(1024, 192, 192, device="cuda") for _ in range(12)
    ]
    base_g = [torch.randn_like(t) for t in base_w]

    # Arm A: Stock clip_grad_norm_ + torch.optim.AdamW(fused=True) (restore unclipped grads before each step!)
    exp_p_stock = [nn.Parameter(t.clone()) for t in base_w]
    for p, g0 in zip(exp_p_stock, base_g):
        p.grad = g0.clone()
    opt_stock = torch.optim.AdamW(exp_p_stock, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, fused=True)

    def _run_stock_opt():
        torch.nn.utils.clip_grad_norm_(exp_p_stock, 1.0)
        opt_stock.step()

    # Warmup & time stock without compounding grad decay into subsequent optimizer arms
    for _ in range(2):
        for p, g0 in zip(exp_p_stock, base_g):
            p.grad.copy_(g0)
        _run_stock_opt()
    torch.cuda.synchronize()
    tot_stock_ms = 0.0
    for _ in range(6):
        for p, g0 in zip(exp_p_stock, base_g):
            p.grad.copy_(g0)
        torch.cuda.synchronize()
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        _run_stock_opt()
        e_ev.record()
        torch.cuda.synchronize()
        tot_stock_ms += float(s_ev.elapsed_time(e_ev))
    ms_opt_stock = tot_stock_ms / 6.0
    del opt_stock, exp_p_stock
    torch.cuda.empty_cache()

    # Arm B: FusedExpertAdamW + in-kernel BF16 shadows (fresh cloned params & fresh unclipped grads!)
    exp_p_sh = [nn.Parameter(t.clone()) for t in base_w]
    for p, g0 in zip(exp_p_sh, base_g):
        p.grad = g0.clone()
    opt_fast_sh = FusedExpertAdamW(
        exp_p_sh, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, max_grad_norm=1.0, bf16_weight_shadows=True,
    )
    ms_opt_sh = _bench_cuda_ms(lambda: opt_fast_sh.step(), warm=2, iters=6)
    del opt_fast_sh, exp_p_sh
    torch.cuda.empty_cache()

    # Arm C: FusedExpertAdamW BF16-live + FP32-master (fresh BF16 params & BF16 grads from same base_w/base_g!)
    exp_p_bf = [nn.Parameter(t.to(torch.bfloat16).clone()) for t in base_w]
    for p, g0 in zip(exp_p_bf, base_g):
        p.grad = g0.to(torch.bfloat16).clone()
    opt_fast_bf = FusedExpertAdamW(
        exp_p_bf, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, max_grad_norm=1.0,
    )
    ms_opt_bf = _bench_cuda_ms(lambda: opt_fast_bf.step(), warm=2, iters=6)
    out["optimizer_1.36B_experts"] = {
        "stock_clip_adamw_ms": ms_opt_stock,
        "fused_clip_adamw_bf16_shadows_ms": ms_opt_sh,
        "fused_clip_adamw_bf16_live_ms": ms_opt_bf,
        "speedup_shadows": ms_opt_stock / ms_opt_sh,
        "speedup_bf16_live": ms_opt_stock / ms_opt_bf,
    }
    print(
        f"  [Micro opt 1.36B] stock_clip+adamw={ms_opt_stock:.2f} ms | "
        f"fused+shadows={ms_opt_sh:.2f} ms ({ms_opt_stock/ms_opt_sh:.2f}x) | "
        f"fused_bf16_live={ms_opt_bf:.2f} ms ({ms_opt_stock/ms_opt_bf:.2f}x)",
        flush=True,
    )
    del opt_fast_bf, exp_p_bf, base_w, base_g
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mode", choices=["t128", "t128_eager", "t128_compile", "video", "micro", "all"], default="all")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    payload: dict[str, Any] = {}
    if args.dry_run:
        payload = run_dry_run()
        print(json.dumps(payload, indent=2))
    else:
        props = torch.cuda.get_device_properties(0)
        payload["gpu"] = {"name": props.name, "sms": props.multi_processor_count, "cc": f"{props.major}.{props.minor}"}
        if args.mode in ("micro", "all"):
            payload["micro"] = bench_micro()
        if args.mode == "t128_eager":
            payload["t128_eager"] = bench_t128(args.batch, phase="eager")
        elif args.mode == "t128_compile":
            payload["t128_compile"] = bench_t128(args.batch, phase="compile")
        elif args.mode in ("t128", "all"):
            payload["t128"] = bench_t128(args.batch, phase="all")
        if args.mode in ("video", "all"):
            payload["video"] = bench_video()

    if args.out:
        out_abs = os.path.abspath(args.out)
        out_dir = os.path.dirname(out_abs) or "."
        os.makedirs(out_dir, exist_ok=True)
        json_text = json.dumps(payload, indent=2) + "\n"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                dir=out_dir,
                prefix=".tmp_gmoe_bench_",
                suffix=".json",
                delete=False,
                encoding="utf-8",
            ) as tf:
                tmp_path = tf.name
                tf.write(json_text)
                tf.flush()
                os.fsync(tf.fileno())
            os.replace(tmp_path, out_abs)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        print(f"Saved results to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
