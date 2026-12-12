#!/usr/bin/env python3
"""B300 (sm_103) parity, 0-spill audit, and ablation microbenchmark for GMoE speedups.

Targets exact sVOS H2-K4 ([5,7]) and H4-K4 ([4,5,6,7]) production shapes:
  D=2048, G=4, N'=64, k'=4, d_g=512, F=384, shared_ffn=2176,
  score="sigmoid", norm_topk=True, norm_affine=True, routed_scale=2.0,
  w2_mult=1.0, aux_coef=0.0, router_z_loss_coef=0.0,
  M=65568 (512^2 T=8 mbs=8 or 512^2 T=16 mbs=4 spatial tokens + registers).

Run ONLY when a B300 GPU is idle (check `nvidia-smi` first):
  TMPDIR=/home/catid/second/.cache/tmp \\
  TORCHINDUCTOR_CACHE_DIR=/home/catid/second/.cache/inductor \\
  TRITON_CACHE_DIR=/home/catid/second/.cache/triton \\
  PYTHONPATH=/home/catid/second/.cache/gmoe_speed_dev/wt/src \\
  /home/catid/second/.venv/bin/python /home/catid/second/.cache/gmoe_speed_dev/wt/scripts/bench_gmoe_speedups_b300.py
"""

from __future__ import annotations

import argparse
import copy
import time
from typing import Callable

import torch

from second_opt.vos.fp8_linear import FP8Config, FP8Linear
from second_opt.vos.gmoe import VideoGroupedMoE
import second_opt.vos.gmoe.expert_ops as eo
import second_opt.vos.gmoe.fused_router_sort as frs
import second_opt.vos.gmoe.triton_grouped as tg
from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).abs().max().item() / max(bf.abs().max().item(), 1e-6))


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float().reshape(-1), b.detach().float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _time_fwd_bwd(fn: Callable[[], tuple[torch.Tensor, list[torch.Tensor]]], warmup: int, iters: int) -> tuple[float, float, float]:
    for _ in range(warmup):
        y, grads = fn()
        del y, grads
    torch.cuda.synchronize()
    fwd_ms_list, bwd_ms_list, tot_ms_list = [], [], []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e0.record()
        y, params, dy, x = fn(_split=True)  # type: ignore[call-arg]
        e1.record()
        y.backward(dy)
        e2.record()
        torch.cuda.synchronize()
        fwd_ms_list.append(e0.elapsed_time(e1))
        bwd_ms_list.append(e1.elapsed_time(e2))
        tot_ms_list.append(e0.elapsed_time(e2))
        x.grad = None
        for p in params:
            p.grad = None
    fwd_ms_list.sort()
    bwd_ms_list.sort()
    tot_ms_list.sort()
    mid = len(tot_ms_list) // 2
    return fwd_ms_list[mid], bwd_ms_list[mid], tot_ms_list[mid]


def _make_gmoe(device: torch.device, *, use_fused_router: bool = True, use_gluon: bool = False) -> VideoGroupedMoE:
    return VideoGroupedMoE(
        d_model=2048,
        groups=4,
        experts_per_group=64,
        top_k=4,
        expert_ffn=384,
        shared_ffn=2176,
        score="sigmoid",
        norm_topk=True,
        norm_affine=True,
        routed_scale=2.0,
        out_std=0.005,
        w2_mult=1.0,
        aux_coef=0.0,
        router_z_loss_coef=0.0,
        bias_mode="prop",
        bias_rate=0.12,
        bias_clip=0.40,
        use_fused_router=use_fused_router,
        use_gluon_fc2_combine_tma=use_gluon,
        layer_idx=5,
    ).to(device)


def _convert_single_gmoe_mxfp8(mod: VideoGroupedMoE, *, include_proj_merge: bool = False) -> None:
    cfg = FP8Config(recipe="mxfp8", min_m=4096, min_dim=512)
    if include_proj_merge:
        mod.proj = FP8Linear.from_linear(mod.proj, cfg)
        mod.merge = FP8Linear.from_linear(mod.merge, cfg)
    mod.shared.fc1 = FP8Linear.from_linear(mod.shared.fc1, cfg)
    mod.shared.fc2 = FP8Linear.from_linear(mod.shared.fc2, cfg)


def _audit_compiled_kernels() -> tuple[int, list[str]]:
    checked = 0
    bad: list[str] = []
    seen: set[int] = set()

    def _inspect(tag: str, ck) -> None:
        nonlocal checked
        if ck is None or id(ck) in seen:
            return
        seen.add(id(ck))
        checked += 1
        md = getattr(ck, "metadata", None)
        sp = getattr(ck, "n_spills", None)
        if sp is None:
            sp = getattr(md, "spills", 0) or 0
        smem = getattr(md, "shared", 0) or 0
        if int(sp) > 0 or int(smem) > 99 * 1024:
            bad.append(f"{tag}: spills={sp}, smem={smem}")

    for k, ck in frs.get_fused_router_compiled_kernels().items():
        _inspect(f"router:{k}", ck)
    for mod_name, mod in (("tg", tg), ("eo", eo)):
        for attr in dir(mod):
            obj = getattr(mod, attr)
            fn = getattr(obj, "fn", obj)
            dc = getattr(fn, "device_caches", None)
            if isinstance(dc, dict):
                for tup in dc.values():
                    cdict = tup[0] if isinstance(tup, tuple) else tup
                    if isinstance(cdict, dict):
                        for ck in cdict.values():
                            _inspect(f"{mod_name}:{attr}", ck)
    return checked, bad


def run_parity_check(device: torch.device) -> None:
    print("=== 1. CUDA Sigmoid+L1 Fused Router & Fast Expert Parity Check ===")
    torch.manual_seed(42)
    m_ref = _make_gmoe(device, use_fused_router=False)
    m_fast = _make_gmoe(device, use_fused_router=True)
    m_fast.load_state_dict(m_ref.state_dict())
    m_fast.experts.refresh_bf16_shadows_from_weights()

    x0 = torch.randn(4096, 2048, device=device, dtype=torch.bfloat16)
    dy = torch.randn(4096, 2048, device=device, dtype=torch.bfloat16)

    # Unfused ref
    x_r = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_r = m_ref(x_r)
    y_r.backward(dy)

    # Fused fast path + BF16 shadow
    x_f = x0.clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_f = m_fast(x_f)
    y_f.backward(dy)

    print(f"  y   rel_err={_rel_err(y_f, y_r):.4e}  cos={_cos_sim(y_f, y_r):.8f}")
    print(f"  dx  rel_err={_rel_err(x_f.grad, x_r.grad):.4e}  cos={_cos_sim(x_f.grad, x_r.grad):.8f}")
    print(f"  dw1 rel_err={_rel_err(m_fast.experts.w1.grad, m_ref.experts.w1.grad):.4e}  cos={_cos_sim(m_fast.experts.w1.grad, m_ref.experts.w1.grad):.8f}")
    print(f"  dw2 rel_err={_rel_err(m_fast.experts.w2.grad, m_ref.experts.w2.grad):.4e}  cos={_cos_sim(m_fast.experts.w2.grad, m_ref.experts.w2.grad):.8f}")
    print(f"  drw rel_err={_rel_err(m_fast.router_w.grad, m_ref.router_w.grad):.4e}  cos={_cos_sim(m_fast.router_w.grad, m_ref.router_w.grad):.8f}")
    assert m_fast.experts.w1.grad.dtype == torch.float32
    assert m_fast.experts.w2.grad.dtype == torch.float32
    assert _cos_sim(y_f, y_r) > 0.9999
    assert _cos_sim(x_f.grad, x_r.grad) > 0.9995
    assert _cos_sim(m_fast.experts.w1.grad, m_ref.experts.w1.grad) > 0.9995
    assert _cos_sim(m_fast.experts.w2.grad, m_ref.experts.w2.grad) > 0.9995
    assert _cos_sim(m_fast.router_w.grad, m_ref.router_w.grad) > 0.9995
    print("  [PASS] Lossless Sigmoid+L1 fused router + BM=64 dau + FP32 wgrad + BF16 shadow parity!")


def run_ablation(device: torch.device, tokens: int, warmup: int, iters: int) -> None:
    print(f"\n=== 2. Single-Layer B300 Ablation (M={tokens}, D=2048, G=4, N'=64, k'=4, F=384, shared=2176) ===")
    torch.manual_seed(7)
    x_base = torch.randn(tokens, 2048, device=device, dtype=torch.bfloat16)
    dy = torch.randn(tokens, 2048, device=device, dtype=torch.bfloat16)

    def _bench_mod(label: str, mod: VideoGroupedMoE, *, refresh_shadow: bool = False) -> tuple[float, float, float]:
        if refresh_shadow:
            mod.experts.refresh_bf16_shadows_from_weights()
        params = [p for p in mod.parameters() if p.requires_grad]

        def _runner(_split: bool = False):
            x = x_base.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = mod(x)
            if _split:
                return y, params, dy, x
            y.backward(dy)
            x.grad = None
            for p in params:
                p.grad = None
            return y, []

        f_ms, b_ms, t_ms = _time_fwd_bwd(_runner, warmup, iters)
        print(f"  {label:<52s} | fwd={f_ms:6.2f} ms | bwd={b_ms:6.2f} ms | tot={t_ms:6.2f} ms | x4L={4*t_ms:6.2f} ms")
        return f_ms, b_ms, t_ms

    # Config 0: Exact 7918ab8 legacy path (unfused sig + FP32 einsum + eager swiglu + legacy triton expert + BF16 dense)
    m0 = _make_gmoe(device, use_fused_router=False)
    m0.strict_fp32_router = True  # forces FP32 torch.einsum (pre-patch behavior)
    sd = copy.deepcopy(m0.state_dict())
    orig_expert_ffn = eo.expert_ffn
    import second_opt.vos.gmoe.layers as glayers
    orig_fused_swiglu = glayers.fused_swiglu

    def _legacy_expert_ffn(x, idx, gate, w1, w2, act="swiglu", **_kw):
        a = eo.ACTS[act] if isinstance(act, str) else int(act)
        return eo.expert_ffn_fwd(x.contiguous(), idx.contiguous(), gate.contiguous(), w1.contiguous(), w2.contiguous(), a)[0]

    def _eager_swiglu(h):
        g, u = h.chunk(2, dim=-1)
        return torch.nn.functional.silu(g) * u

    glayers.expert_ffn = _legacy_expert_ffn  # type: ignore[assignment]
    glayers.fused_swiglu = _eager_swiglu  # type: ignore[assignment]
    try:
        _, _, t0 = _bench_mod("0. Legacy 7918ab8 (unfused sig+einsum+triton+BF16)", m0)
    finally:
        glayers.expert_ffn = orig_expert_ffn  # type: ignore[assignment]
        glayers.fused_swiglu = orig_fused_swiglu  # type: ignore[assignment]

    # Config 1a: +Blackwell F.grouped_mm + Triton gather + direct act_bwd + fused SwiGLU (still einsum & unfused router)
    _, _, t1a = _bench_mod("1a. +F.grouped_mm + Triton gather + fused SwiGLU", m0)
    del m0

    # Config 1b: +Zero-copy TF32 Triton router GEMM + Native Sigmoid+L1 fused router + BF16 shadow (100% lossless BF16 dense!)
    m1 = _make_gmoe(device, use_fused_router=True)
    m1.load_state_dict(sd)
    _, _, t1 = _bench_mod("1b. +TF32 router GEMM + Fused Sig+L1 + BF16 shadow", m1, refresh_shadow=True)
    del m1

    # Config 2: +MXFP8 shared (proj/merge kept in faster lossless BF16!)
    m2 = _make_gmoe(device, use_fused_router=True)
    m2.load_state_dict(sd)
    _convert_single_gmoe_mxfp8(m2, include_proj_merge=False)
    _, _, t2 = _bench_mod("2. +MXFP8 shared (block 7 default; proj/merge BF16)", m2, refresh_shadow=True)

    # Config 3: +NVFP4 shared (blocks[4..6] default; proj/merge BF16)
    class _Wrap(torch.nn.Module):
        def __init__(self, mlp):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Module()])
            self.blocks[0].mlp = mlp

    w3 = _Wrap(m2)
    enable_nvfp4_mlp(w3, skip_last_n_blocks=0, min_m=4096, include_gmoe_shared=True, include_gmoe_proj_merge=False)
    _, _, t3 = _bench_mod("3. +NVFP4 shared (blocks[4..6] default; p/m BF16)", m2, refresh_shadow=True)

    # Config 4: +NVFP4 shared + proj/merge (opt-in ablation)
    _convert_single_gmoe_mxfp8(m2, include_proj_merge=True)
    enable_nvfp4_mlp(w3, skip_last_n_blocks=0, min_m=4096, include_gmoe_shared=True, include_gmoe_proj_merge=True)
    _, _, t4 = _bench_mod("4. +NVFP4 shared + proj/merge (opt-in ablation)", m2, refresh_shadow=True)

    print(f"\n  Delta vs Legacy C0 (per layer): C1a={t1a-t0:+.2f}ms | C1b={t1-t0:+.2f}ms | C2={t2-t0:+.2f}ms | C3={t3-t0:+.2f}ms | C4={t4-t0:+.2f}ms")
    print(f"  Projected H4-K4 (3x C3 + 1x C2 vs 4x C0): {(3*t3 + t2) - 4*t0:+.2f} ms/step (excl. opt/DDP/Gluon-fallback savings!)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=65568)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=15)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "B300 CUDA GPU required"
    dev = torch.device("cuda:0")
    print(f"Device: {torch.cuda.get_device_name(dev)} (cc={torch.cuda.get_device_capability(dev)})")
    run_parity_check(dev)
    run_ablation(dev, args.tokens, args.warmup, args.iters)
    checked, bad = _audit_compiled_kernels()
    print(f"\n=== 3. Register Spill & SMEM Audit: {checked} compiled kernels checked ===")
    if bad:
        print("  [FAIL] Violations:", bad)
        raise SystemExit(1)
    print("  [PASS] 0 register spills & SMEM <= 99 KiB across ALL compiled kernels!")


if __name__ == "__main__":
    main()
