"""Verification, PTXAS Spill/SMEM Audit, & Full Walnut `H4-K4` GB300 Benchmark for `fp8_nvfp4_grouped_mm_sm103.py`.

Modes:
  1. `--cpu-only` (strictly `CUDA_VISIBLE_DEVICES=""`, zero GPU calls):
       - Imports, Triton kernel AST/syntax & int64-indexing audit
       - Capability probe CPU safety
       - Padded `ALIGN=128` routing metadata bijection + ragged/empty/sentinel edge cases
       - `SWIZZLE_32_4_4` (`2D-3D` & expert-major `2D-2D`) MXFP8 & NVFP4 roundtrip parity
       - Forward + backward (`out`, `dx`, `dgate`, `dw1`, `dw2`) autograd parity across ALL recipes + hybrids
       - `gate == 0` with `dY = inf` zero-NaN safety
       - `VideoGroupedMoE` drop-in patch/unpatch, `nn.Parameter` ID & `state_dict` preservation,
         `set_fp8_enabled(False)` / `fp8_linear.set_fp8_enabled(False)` / `model.eval()` BF16 cooldown,
         and zero stale weight caching across optimizer `.step()`!
  2. Full GPU mode (on `gemini1` GB300 `sm_103`):
       - Live `probe_scaled_grouped_mm_capabilities()`
       - Bit-exact GPU Triton quantizer vs PyTorch reference parity (MXFP8 & NVFP4, `2D-3D` & `2D-2D`)
       - Numerical parity (`cos_sim`, `rel_l2`) vs FP32 & BF16 `F.grouped_mm` across all recipes & hybrids
       - Adversarial GPU edge cases: empty experts (`count=0`), ragged counts (`M_e % 128 != 0`),
         sentinels (`idx == E`), `gate == 0` with `dY = inf`
       - PTXAS `0/0 B` register spill & `SMEM <= 99 KiB` audit across 100% of launched Triton kernels
       - `VideoGroupedMoE` GPU drop-in + cooldown test
       - Full Walnut `H4-K4` benchmark (`M=65,568, G=4, N'=64, E=256, k'=4, d_g=512, F=384`, `R=1,049,088`):
         per-recipe `fwd`, `bwd_dX`, `bwd_dW`, `total ms/layer`, `4-layer ms/step`, & `-ms/step` delta!
"""

from __future__ import annotations

import argparse
import ast
import gc
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure repo & b300_400m_scratch/src are importable when run standalone
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
_VOS_SRC = _REPO_ROOT / "b300_400m_scratch" / "src"
for _p in (str(_REPO_ROOT), str(_VOS_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import fp8_nvfp4_grouped_mm_sm103 as mod
from gb300_speedup_lab.walnut_h4k4_lab.fp8_nvfp4_grouped_mm_sm103 import (
    ScaledGroupedMoEConfig,
    build_padded_route_meta,
    clear_compiled_kernels_audit,
    dequantize_mxfp8_2d_ref,
    dequantize_nvfp4_2d_ref,
    expert_swiglu_reference,
    from_blocked_swizzle_32_4_4_ref,
    get_compiled_kernels_audit,
    patch_gmoe_scaled_grouped_mm,
    probe_scaled_grouped_mm_capabilities,
    quantize_mxfp8_2d_ref,
    quantize_mxfp8_expert_major_2d2d_ref,
    quantize_nvfp4_2d_ref,
    quantize_nvfp4_expert_major_2d2d_ref,
    scaled_grouped_expert_ffn,
    seed_grouped_nvfp4_sr,
    set_fp8_enabled,
    set_grouped_moe_fp8_enabled,
    to_blocked_swizzle_32_4_4_ref,
    unpatch_gmoe_scaled_grouped_mm,
)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    na = af.norm()
    nb = bf.norm()
    if na == 0 and nb == 0:
        return 1.0
    if na == 0 or nb == 0:
        return 0.0
    return float((af @ bf) / (na * nb))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = bf.norm()
    if denom == 0:
        return float((af - bf).norm())
    return float((af - bf).norm() / denom)


def _make_adversarial_routing(
    S: int, K: int, E: int, *, device: torch.device, include_empty: bool = True, include_sentinel: bool = True, seed: int = 123
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate skewed/ragged expert routing with explicit empty experts, non-128 counts, and optional sentinels."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, E, (S, K), generator=g, dtype=torch.int32)
    if include_empty and E >= 4:
        # Force experts 0 and E-1 (and E//2) to be completely empty (count == 0)!
        empty_ids = {0, E // 2, E - 1}
        valid_ids = [e for e in range(E) if e not in empty_ids]
        remapped = torch.tensor(valid_ids, dtype=torch.int32)
        idx = remapped[torch.randint(0, len(valid_ids), (S, K), generator=g)]
        # Make expert 1 have ragged count (e.g. 7 rows if S*K >= 20)
        flat = idx.reshape(-1)
        if flat.numel() >= 20 and len(valid_ids) >= 2:
            e1 = valid_ids[0]
            e2 = valid_ids[1]
            mask1 = flat == e1
            flat[mask1] = e2
            flat[:7] = e1
    if include_sentinel and S * K >= 10:
        # Inject sentinel id == E on a few slots
        idx.reshape(-1)[-5:] = E
    gate = torch.randn((S, K), generator=g, dtype=torch.float32) * 0.5 + 0.25
    # Force a few exact zero gates to test `gate == 0` safety
    if S >= 4:
        gate[0, 0] = 0.0
        gate[S // 2, K - 1] = 0.0
    return idx.to(device), gate.to(device)


# =============================================================================
# 1. CPU-ONLY VERIFICATION SUITE (Runs under CUDA_VISIBLE_DEVICES="")
# =============================================================================


def test_cpu_ast_and_triton_kernels() -> None:
    """Verify Python AST, Triton JIT registration, `tl.int64` indexing, and zero forbidden ops."""
    src_path = Path(mod.__file__).resolve()
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename=str(src_path))

    triton_kernels: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            is_jit = False
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src:
                    is_jit = True
            if is_jit:
                triton_kernels.append(node.name)
                fn_src = ast.get_source_segment(src_text, node) or ""
                # Helper sub-functions (_e4m3_ceil_triton, _pack64x4_e4m3_to_u32, _quant_e2m1_pack64x64_u16)
                # don't do global pointer indexing; every top-level kernel must use tl.int64!
                if "ptr" in fn_src:
                    assert "tl.int64" in fn_src, f"Triton kernel {node.name} missing tl.int64 indexing!"
                for forbidden in (".item()", "bincount", "atomic_add"):
                    assert forbidden not in fn_src, f"Forbidden op {forbidden!r} in Triton kernel {node.name}!"

    assert len(triton_kernels) >= 15, f"Expected >= 15 Triton kernels, found {len(triton_kernels)}: {triton_kernels}"
    # Verify no forbidden global sync calls in hot path helpers
    assert "bincount" not in src_text
    print(f"[PASS] AST & Triton kernel audit ({len(triton_kernels)} @triton.jit kernels verified, 100% tl.int64)")


def test_cpu_capability_probe_safe() -> None:
    rep = probe_scaled_grouped_mm_capabilities(device="cpu", use_cache=False)
    assert rep["cuda_available"] is False
    assert isinstance(rep["has_scaled_grouped_mm_v2"], bool)
    for k in ("bf16", "rowwise_fp8", "mxfp8", "nvfp4"):
        assert k in rep
    print(f"[PASS] CPU capability probe safe (torch={rep['torch_version']}, triton={rep['triton_version']}, v2={rep['has_scaled_grouped_mm_v2']})")


def test_cpu_padded_route_meta_invariants() -> None:
    """Verify ALIGN=128 padded route meta on ragged counts, empty experts, sentinels, and all-empty."""
    E, S, K = 8, 95, 4  # R = 380, ragged across experts
    idx, _ = _make_adversarial_routing(S, K, E, device=torch.device("cpu"), include_empty=True, include_sentinel=True)
    meta = build_padded_route_meta(idx, E, align=128)

    assert meta.counts[0].item() == 0 and meta.counts_pad[0].item() == 0
    assert meta.counts[E // 2].item() == 0 and meta.counts_pad[E // 2].item() == 0
    assert meta.counts[E - 1].item() == 0 and meta.counts_pad[E - 1].item() == 0
    assert (meta.counts_pad % 128 == 0).all().item()
    assert int(meta.offs_pad[-1].item()) <= meta.R_pad_alloc
    assert meta.R_pad_alloc % 128 == 0

    # Verify exact bijection of inv_pad = inv + shift_e1[idx] on all non-sentinel slots
    flat_idx = idx.reshape(-1)
    seen: set[int] = set()
    for p in range(S * K):
        e = int(flat_idx[p].item())
        if e == E:
            continue
        r_raw = int(meta.inv[p].item())
        r_pad = r_raw + int(meta.shift_e1[e].item())
        r0 = int(meta.starts_pad[e].item())
        cnt = int(meta.counts[e].item())
        assert r0 <= r_pad < r0 + cnt, f"inv_pad out of expert real range: {r_pad} not in [{r0}, {r0+cnt})"
        assert r_pad not in seen, f"duplicate inv_pad {r_pad}"
        seen.add(r_pad)
        # Verify tile map maps this padded row back to exact (e, r_raw)
        t = r_pad // 128
        in_t = r_pad % 128
        assert int(meta.tile_e[t].item()) == e
        assert in_t < int(meta.tile_valid[t].item())
        assert int(meta.tile_r_raw[t].item()) + in_t == r_raw
        assert int(meta.src[r_raw].item()) == p // K
        assert int(meta.slot[r_raw].item()) == p % K
    assert len(seen) == int(meta.offs_raw[-1].item())

    # All-sentinel (100% empty experts) edge case
    idx_all_sent = torch.full((16, 4), E, dtype=torch.int32)
    meta_empty = build_padded_route_meta(idx_all_sent, E, align=128)
    assert int(meta_empty.offs_raw[-1].item()) == 0
    assert int(meta_empty.offs_pad[-1].item()) == 0
    assert (meta_empty.tile_e == -1).all().item()
    print("[PASS] Padded ALIGN=128 route meta invariants (ragged, empty experts, sentinels, bijection)")


def test_cpu_swizzle_and_quantizers() -> None:
    """Verify `SWIZZLE_32_4_4`, MXFP8, NVFP4 (RTN + SR), and expert-major `2D-2D` scale layouts."""
    torch.manual_seed(42)
    # 1. SWIZZLE_32_4_4 exact roundtrip on non-128 & 128-aligned shapes
    for R, C_blks in ((17, 3), (128, 4), (256, 12), (384, 16)):
        s_u8 = torch.randint(1, 250, (R, C_blks), dtype=torch.uint8)
        sw = to_blocked_swizzle_32_4_4_ref(s_u8)
        rt = from_blocked_swizzle_32_4_4_ref(sw, R, C_blks)
        assert torch.equal(s_u8, rt), f"SWIZZLE_32_4_4 roundtrip mismatch on {(R, C_blks)}"

    # 2. MXFP8 quant/dequant accuracy
    x = torch.randn(128, 256, dtype=torch.float32) * 2.5
    qx, sx = quantize_mxfp8_2d_ref(x)
    x_hat = dequantize_mxfp8_2d_ref(qx, sx)
    assert _cos_sim(x_hat, x) > 0.999, f"MXFP8 cos_sim too low: {_cos_sim(x_hat, x)}"
    assert _rel_l2(x_hat, x) < 0.035

    # 3. NVFP4 RTN + unbiased SR accuracy
    sg = torch.clamp(x.abs().amax() / mod.NVFP4_MAX_PRODUCT, min=1e-12)
    q4, s4 = quantize_nvfp4_2d_ref(x, sg, use_sr=False)
    x4_hat = dequantize_nvfp4_2d_ref(q4, s4, sg)
    assert _cos_sim(x4_hat, x) > 0.985, f"NVFP4 RTN cos_sim too low: {_cos_sim(x4_hat, x)}"

    # Unbiasedness check of SR over 64 independent seeds
    acc_sr = torch.zeros_like(x)
    for k in range(64):
        qk, sk = quantize_nvfp4_2d_ref(x, sg, use_sr=True, sr_seed=1000 + k)
        acc_sr += dequantize_nvfp4_2d_ref(qk, sk, sg)
    acc_sr /= 64.0
    assert _rel_l2(acc_sr, x) < _rel_l2(x4_hat, x), "NVFP4 SR 64-sample average should beat single-sample RTN error!"

    # 4. Expert-major 2D-2D MXFP8 & NVFP4 layout matches per-expert GEMM
    E, Din, Fdim = 4, 128, 128
    counts_pad = torch.tensor([128, 0, 256, 128], dtype=torch.int32)
    starts_pad = torch.tensor([0, 128, 128, 384], dtype=torch.int32)
    offs_pad = torch.cumsum(counts_pad, dim=0, dtype=torch.int32)
    Rp = int(offs_pad[-1].item())
    A_pad = torch.randn(Rp, Fdim)
    B_pad = torch.randn(Rp, Din)
    # Zero out ragged tail rows inside expert 0 & 2
    A_pad[37:128] = 0.0
    B_pad[37:128] = 0.0
    A_pad[300:384] = 0.0
    B_pad[300:384] = 0.0
    ref = torch.zeros(E, Fdim, Din)
    for e in range(E):
        s0, m_e = int(starts_pad[e]), int(counts_pad[e])
        if m_e > 0:
            ref[e] = A_pad[s0 : s0 + m_e].t() @ B_pad[s0 : s0 + m_e]

    qa, sa = quantize_mxfp8_expert_major_2d2d_ref(A_pad, starts_pad, counts_pad)
    qb, sb = quantize_mxfp8_expert_major_2d2d_ref(B_pad, starts_pad, counts_pad)
    out_mx = mod._mxfp8_gmm_2d2d(qa, sa, qb.t(), sb, offs_pad, (counts_pad > 0).to(torch.int32))
    assert (out_mx[1] == 0).all().item(), "Empty expert must have exact 0.0 dW!"
    assert _cos_sim(out_mx, ref) > 0.999

    sg_a = torch.full((E,), max(float(A_pad.abs().max()) / mod.NVFP4_MAX_PRODUCT, 1e-12))
    sg_b = torch.full((E,), max(float(B_pad.abs().max()) / mod.NVFP4_MAX_PRODUCT, 1e-12))
    qa4, sa4 = quantize_nvfp4_expert_major_2d2d_ref(A_pad, starts_pad, counts_pad, sg_a)
    qb4, sb4 = quantize_nvfp4_expert_major_2d2d_ref(B_pad, starts_pad, counts_pad, sg_b)
    out_nv = mod._nvfp4_gmm_2d2d(qa4, sa4, sg_a, qb4.t(), sb4, sg_b, offs_pad, (counts_pad > 0).to(torch.int32))
    assert (out_nv[1] == 0).all().item()
    assert _cos_sim(out_nv, ref) > 0.99
    print("[PASS] SWIZZLE_32_4_4, MXFP8, NVFP4 (RTN+SR), & expert-major 2D-2D roundtrip parity")


def test_cpu_autograd_all_recipes() -> None:
    """Test forward + backward (`out`, `dx`, `dgate`, `dw1`, `dw2`) on CPU across all recipes & hybrids."""
    torch.manual_seed(7)
    dev = torch.device("cpu")
    S, K, E, Din, Fdim, Dout = 48, 4, 6, 64, 64, 64
    idx, gate_base = _make_adversarial_routing(S, K, E, device=dev, include_empty=True, include_sentinel=True, seed=99)
    x_base = torch.randn(S, Din, dtype=torch.bfloat16)
    w1_base = torch.randn(E, 2 * Fdim, Din, dtype=torch.float32) * 0.05
    w2_base = torch.randn(E, Dout, Fdim, dtype=torch.float32) * 0.05
    dy = torch.randn(S, Dout, dtype=torch.bfloat16)

    # Exact FP32 reference
    x_ref = x_base.float().clone().requires_grad_(True)
    g_ref = gate_base.clone().requires_grad_(True)
    w1_ref = w1_base.clone().requires_grad_(True)
    w2_ref = w2_base.clone().requires_grad_(True)
    y_ref = expert_swiglu_reference(x_ref, idx, g_ref, w1_ref, w2_ref)
    (y_ref * dy.float()).sum().backward()

    combos: list[tuple[str, str, float, float]] = [
        # (recipe, dw_recipe, min_cos_fwd_dx, min_cos_dw)
        ("bf16", "same", 0.999, 0.999),
        ("rowwise_fp8", "same", 0.995, 0.992),
        ("rowwise_fp8", "bf16", 0.995, 0.998),
        ("mxfp8", "same", 0.997, 0.995),
        ("mxfp8", "bf16", 0.997, 0.998),
        ("nvfp4", "same", 0.960, 0.950),
        ("nvfp4", "mxfp8", 0.960, 0.965),
        ("nvfp4", "bf16", 0.960, 0.965),
    ]

    for recipe, dw_recipe, thr_act, thr_dw in combos:
        seed_grouped_nvfp4_sr(2026)
        x = x_base.clone().requires_grad_(True)
        g = gate_base.clone().requires_grad_(True)
        w1 = w1_base.clone().requires_grad_(True)
        w2 = w2_base.clone().requires_grad_(True)
        y = scaled_grouped_expert_ffn(
            x, idx, g, w1, w2, recipe=recipe, dw_recipe=dw_recipe, use_bwd_sr=False  # type: ignore[arg-type]
        )
        (y * dy).sum().backward()

        c_y = _cos_sim(y, y_ref)
        c_dx = _cos_sim(x.grad, x_ref.grad)
        c_dg = _cos_sim(g.grad, g_ref.grad)
        c_dw1 = _cos_sim(w1.grad, w1_ref.grad)
        c_dw2 = _cos_sim(w2.grad, w2_ref.grad)
        assert c_y >= thr_act, f"{recipe}/{dw_recipe} y cos={c_y:.5f} < {thr_act}"
        assert c_dx >= thr_act, f"{recipe}/{dw_recipe} dx cos={c_dx:.5f} < {thr_act}"
        assert c_dg >= thr_act, f"{recipe}/{dw_recipe} dgate cos={c_dg:.5f} < {thr_act}"
        assert c_dw1 >= thr_dw, f"{recipe}/{dw_recipe} dw1 cos={c_dw1:.5f} < {thr_dw}"
        assert c_dw2 >= thr_dw, f"{recipe}/{dw_recipe} dw2 cos={c_dw2:.5f} < {thr_dw}"
        # Empty experts must have EXACT zero grad
        for empty_e in (0, E // 2, E - 1):
            assert (w1.grad[empty_e] == 0).all().item(), f"{recipe}/{dw_recipe} empty expert {empty_e} dw1 != 0"
            assert (w2.grad[empty_e] == 0).all().item(), f"{recipe}/{dw_recipe} empty expert {empty_e} dw2 != 0"
        # Sentinel slots must have EXACT zero dgate
        assert (g.grad.reshape(-1)[-5:] == 0).all().item(), f"{recipe}/{dw_recipe} sentinel dgate != 0"
        print(
            f"  [CPU {recipe:11s} dw={dw_recipe:5s}] cos: y={c_y:.5f} dx={c_dx:.5f} "
            f"dgate={c_dg:.5f} dw1={c_dw1:.5f} dw2={c_dw2:.5f}"
        )

    # Adversarial: gate == 0 with dY = inf must produce ZERO NaNs in dx, dw1, dw2!
    for recipe in ("bf16", "rowwise_fp8", "mxfp8", "nvfp4"):
        x = x_base.clone().requires_grad_(True)
        g = gate_base.clone()
        g[0, :] = 0.0  # ALL slots of token 0 have gate == 0
        g.requires_grad_(True)
        w1 = w1_base.clone().requires_grad_(True)
        w2 = w2_base.clone().requires_grad_(True)
        y = scaled_grouped_expert_ffn(x, idx, g, w1, w2, recipe=recipe, dw_recipe="same", use_bwd_sr=False)  # type: ignore[arg-type]
        dy_inf = dy.clone()
        dy_inf[0, :] = float("inf")
        y.backward(dy_inf)
        assert torch.isfinite(x.grad).all().item(), f"{recipe}: non-finite dx under gate==0 + dY=inf!"
        assert torch.isfinite(w1.grad).all().item(), f"{recipe}: non-finite dw1 under gate==0 + dY=inf!"
        assert torch.isfinite(w2.grad).all().item(), f"{recipe}: non-finite dw2 under gate==0 + dY=inf!"
    print("[PASS] CPU autograd parity across ALL 8 recipe/dw_recipe combos + gate==0/dY=inf safety")


def test_cpu_video_grouped_moe_dropin_and_cooldown() -> None:
    """Verify `VideoGroupedMoE` drop-in patch/unpatch, param IDs, `state_dict`, cooldown, & zero caching."""
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled as trunk_set_fp8_enabled
    from second_opt.vos.gmoe.layers import RoutedExperts, VideoGroupedMoE

    torch.manual_seed(11)

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Include a trunk FP8Linear sibling to verify automatic cooldown propagation!
            lin = nn.Linear(128, 128, bias=False)
            self.dense = FP8Linear.from_linear(lin, FP8Config(enabled=True, recipe="mxfp8", min_m=16, min_dim=64))
            self.moe = VideoGroupedMoE(
                d_model=256,
                groups=4,          # d_g = 64
                experts_per_group=4,  # E = 16
                top_k=2,
                expert_ffn=64,
                shared_ffn=128,
                use_fused_router=False,
                layer_idx=4,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.moe(x)

    blk = _MiniBlock()
    orig_param_ids = {name: id(p) for name, p in blk.named_parameters()}
    orig_sd_keys = list(blk.state_dict().keys())
    orig_sd_meta = {k: (tuple(v.shape), v.dtype) for k, v in blk.state_dict().items()}

    x = torch.randn(16, 256, dtype=torch.bfloat16)
    blk.train()
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_orig_bf16 = blk(x).clone()

    # Patch with MXFP8 (allow_cpu_dispatch=True for CPU verification)
    rep = patch_gmoe_scaled_grouped_mm(
        blk,
        ScaledGroupedMoEConfig(recipe="mxfp8", dw_recipe="same", min_tokens=16, fp8_eval=False),
        allow_cpu_dispatch=True,
    )
    assert rep["patched_routed_experts"] == 1
    assert rep["fp8_linear_sentinel_bound"] is True
    assert isinstance(blk.moe.experts, RoutedExperts)

    # 1. Exact parameter IDs, custom tags, and state_dict preservation
    assert {name: id(p) for name, p in blk.named_parameters()} == orig_param_ids
    assert list(blk.state_dict().keys()) == orig_sd_keys
    assert {k: (tuple(v.shape), v.dtype) for k, v in blk.state_dict().items()} == orig_sd_meta
    assert getattr(blk.moe.experts.w1, "_gmoe_expert_param", False) is True
    assert getattr(blk.moe.experts.w1, "_gmoe_layer_idx", None) == 4
    assert getattr(blk.moe.router_w, "_router_param", False) is True

    # 2. Patched forward + backward + optimizer step (verifies zero weight caching!)
    opt = torch.optim.SGD(blk.parameters(), lr=0.5)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y1 = blk(x)
    assert _cos_sim(y1, y_orig_bf16) > 0.995
    y1.float().square().mean().backward()
    assert blk.moe.experts.w1.grad is not None and blk.moe.experts.w1.grad.abs().sum().item() > 0
    assert blk.moe.experts.w2.grad is not None and blk.moe.experts.w2.grad.abs().sum().item() > 0
    w1_before = blk.moe.experts.w1.detach().clone()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert not torch.equal(blk.moe.experts.w1.detach(), w1_before)
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_after_step = blk(x)
    assert not torch.equal(y_after_step, y1.detach()), "Output did not change after in-place weight update (stale cache)!"

    # Restore original weights for exact cooldown comparisons
    with torch.no_grad():
        blk.moe.experts.w1.copy_(w1_before)
    # Recompute exact unpatched reference with current weights
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        set_grouped_moe_fp8_enabled(blk, False)
        y_cd_direct = blk(x).clone()
        set_grouped_moe_fp8_enabled(blk, True)
        # Test trunk `fp8_linear.set_fp8_enabled(blk, False)` auto-disables experts via sentinel!
        trunk_set_fp8_enabled(blk, False)
        y_cd_sentinel = blk(x).clone()
        assert torch.equal(y_cd_direct, y_cd_sentinel), "fp8_linear.set_fp8_enabled(False) must trigger BF16 cooldown!"
        # Re-enable via unified `set_fp8_enabled`
        t_rep = set_fp8_enabled(blk, True)
        assert t_rep["fp8_linears"] == 1 and t_rep["routed_experts"] == 1
        # Test `model.eval()` falls back to exact BF16 when fp8_eval=False
        blk.eval()
        y_eval = blk(x).clone()
        assert torch.equal(y_eval, y_cd_direct), "model.eval() must fall back to exact BF16!"
        blk.train()

    # 3. Clean unpatch restores everything identically
    n_restored = unpatch_gmoe_scaled_grouped_mm(blk)
    assert n_restored == 1
    assert not hasattr(blk.moe.experts, "_orig_scaled_gmm_forward")
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_unpatched = blk(x).clone()
    assert torch.equal(y_unpatched, y_cd_direct)
    print("[PASS] VideoGroupedMoE drop-in patch/unpatch, param IDs, state_dict, cooldown, & zero-cache verified!")


# =============================================================================
# 2. FULL GPU VERIFICATION, PTXAS AUDIT, & WALNUT H4-K4 BENCHMARK SUITE
# =============================================================================


def _find_ptxas_blackwell() -> str | None:
    """Locate Triton 3.9's bundled `ptxas-blackwell` (supports PTX 9.4 / sm_103a), falling back to PATH."""
    candidates: list[str] = []
    try:
        import triton

        tbin = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "bin"
        candidates.extend([str(tbin / "ptxas-blackwell"), str(tbin / "ptxas")])
    except Exception:
        pass
    for name in ("ptxas-blackwell", "ptxas"):
        p = shutil.which(name)
        if p:
            candidates.append(p)
    candidates.append("/usr/local/cuda-13.2/bin/ptxas")
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def audit_ptxas_spills_and_smem(smem_cap_bytes: int = 99 * 1024) -> dict[str, Any]:
    """Audit EVERY launched Triton kernel for `0/0 B` register spills and `SMEM <= 99 KiB`."""
    kernels = get_compiled_kernels_audit()
    assert len(kernels) > 0, "No Triton kernels recorded for audit!"
    ptxas_bin = _find_ptxas_blackwell()
    has_ptxas = ptxas_bin is not None

    report: dict[str, Any] = {"num_kernels": len(kernels), "ptxas_bin": ptxas_bin if has_ptxas else None, "kernels": {}}
    failures: list[str] = []

    for key, ck in sorted(kernels.items(), key=lambda kv: str(kv[0])):
        meta = getattr(ck, "metadata", None)
        dyn_smem = int(getattr(meta, "shared", 0)) if meta is not None else 0
        stat_smem = 0
        n_spills = int(getattr(ck, "n_spills", 0))
        n_regs = int(getattr(ck, "n_regs", 0))
        ptx_spills_st = 0
        ptx_spills_ld = 0
        ptx_checked = False
        ptx_rc = 0

        if has_ptxas and hasattr(ck, "asm") and isinstance(ck.asm, dict) and "ptx" in ck.asm:
            ptx_text = ck.asm["ptx"]
            scratch_dir = Path("/home/catid/gb300_runs/alf_128m/cache/ptxas_tmp")
            scratch_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", suffix=".ptx", dir=scratch_dir, delete=False) as tf:
                tf.write(ptx_text)
                ptx_path = tf.name
            cubin_path = ptx_path + ".cubin"
            try:
                proc = subprocess.run(
                    [ptxas_bin, "--gpu-name=sm_103a", "-v", "-o", cubin_path, ptx_path],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                ptx_rc = int(proc.returncode)
                txt = (proc.stderr or "") + "\n" + (proc.stdout or "")
                m_st = re.findall(r"(\d+)\s+bytes\s+spill\s+stores", txt)
                m_ld = re.findall(r"(\d+)\s+bytes\s+spill\s+loads", txt)
                m_sm = re.findall(r"(\d+)\s+bytes\s+smem", txt)
                m_rg = re.findall(r"Used\s+(\d+)\s+registers", txt)
                if ptx_rc == 0:
                    ptx_checked = True
                    ptx_spills_st = max((int(v) for v in m_st), default=0)
                    ptx_spills_ld = max((int(v) for v in m_ld), default=0)
                    stat_smem = max((int(v) for v in m_sm), default=0)
                    if m_rg and n_regs == 0:
                        n_regs = max(int(v) for v in m_rg)
            finally:
                for fp in (ptx_path, cubin_path):
                    try:
                        os.unlink(fp)
                    except OSError:
                        pass

        smem = dyn_smem + stat_smem
        entry = {
            "smem_bytes": smem,
            "n_regs": n_regs,
            "triton_n_spills": n_spills,
            "ptxas_spill_stores_b": ptx_spills_st,
            "ptxas_spill_loads_b": ptx_spills_ld,
            "ptxas_checked": ptx_checked,
            "ptxas_rc": ptx_rc,
        }
        report["kernels"][str(key)] = entry
        if ptx_rc != 0:
            failures.append(f"{key}: ptxas-blackwell exited with rc={ptx_rc}")
        if smem > smem_cap_bytes:
            failures.append(f"{key}: SMEM {smem} B > {smem_cap_bytes} B")
        if (ptx_checked and (ptx_spills_st > 0 or ptx_spills_ld > 0)) or ((not ptx_checked) and n_spills > 0):
            failures.append(f"{key}: spills triton={n_spills} ptxas={ptx_spills_st}/{ptx_spills_ld} B")

    report["passed"] = len(failures) == 0
    report["failures"] = failures
    print(f"[PTXAS AUDIT] Audited {len(kernels)} Triton kernels (ptxas={'YES' if has_ptxas else 'NO'})")
    for k_str, info in report["kernels"].items():
        print(
            f"  {k_str:62s} | SMEM={info['smem_bytes']:6d} B | regs={info['n_regs']:3d} | "
            f"spills={info['ptxas_spill_stores_b']}/{info['ptxas_spill_loads_b']} B (triton={info['triton_n_spills']})"
        )
    assert not failures, "PTXAS spill/SMEM audit FAILED:\n  " + "\n  ".join(failures)
    print("[PASS] 100% of launched Triton kernels pass 0/0 B spills and SMEM <= 99 KiB!")
    return report


def test_gpu_quantizers_bit_exact(dev: torch.device) -> None:
    """Verify every GPU Triton MXFP8 & NVFP4 quantizer matches pure-PyTorch reference bit-for-bit."""
    torch.manual_seed(17)
    E, S, K, Din, Fdim = 8, 257, 4, 256, 384
    idx, gate = _make_adversarial_routing(S, K, E, device=dev, include_empty=True, include_sentinel=True, seed=77)
    meta = build_padded_route_meta(idx, E, align=128)
    x = torch.randn(S, Din, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(E, 2 * Fdim, Din, device=dev, dtype=torch.float32) * 0.05

    # 1. MXFP8 3D weights (row + col)
    qr, sr, qc, sc = mod._quantize_weights_mxfp8_3d(w1, need_row=True, need_col=True, round_fp32=True)
    for e in range(E):
        qr_ref, sr_ref = quantize_mxfp8_2d_ref(w1[e], round_fp32=True)
        qc_ref, sc_ref = quantize_mxfp8_2d_ref(w1[e].t().contiguous(), round_fp32=True)
        assert torch.equal(qr[e].view(torch.uint8), qr_ref.view(torch.uint8)), f"MXFP8 w3d row mismatch e={e}"
        assert torch.equal(sr[e].view(torch.uint8), sr_ref.view(torch.uint8).reshape(-1)), f"MXFP8 w3d s_row mismatch e={e}"
        assert torch.equal(qc[e].view(torch.uint8), qc_ref.view(torch.uint8)), f"MXFP8 w3d col mismatch e={e}"
        assert torch.equal(sc[e].view(torch.uint8), sc_ref.view(torch.uint8).reshape(-1)), f"MXFP8 w3d s_col mismatch e={e}"

    # 2. MXFP8 fused gather + padded dual-axis (row + expert-major col!)
    xq_r, xs_r, xq_c, xs_c = mod._gather_mxfp8_padded(x, meta, need_row=True, need_col=True, gate=gate, mask_zero_gate_col=True)
    # Build exact CPU-formula padded x on GPU for reference
    x_pad = torch.zeros((meta.R_pad_alloc, Din), device=dev, dtype=torch.float32)
    x_pad_m = torch.zeros((meta.R_pad_alloc, Din), device=dev, dtype=torch.float32)
    sr_l, c_l, sp_l = meta.starts_raw.tolist(), meta.counts.tolist(), meta.starts_pad.tolist()
    gf = gate.reshape(-1).float()
    for e in range(E):
        cnt = c_l[e]
        if cnt <= 0:
            continue
        r0_raw, r0_pad = sr_l[e], sp_l[e]
        se = meta.src[r0_raw : r0_raw + cnt].to(torch.long)
        sle = meta.slot[r0_raw : r0_raw + cnt].to(torch.long)
        xe = x.index_select(0, se).float()
        x_pad[r0_pad : r0_pad + cnt] = xe
        gr = gf[se * K + sle]
        x_pad_m[r0_pad : r0_pad + cnt] = torch.where(gr[:, None] == 0.0, torch.zeros_like(xe), xe)
    n_used = int(meta.offs_pad[-1].item())
    qr_ref, sr_ref = quantize_mxfp8_2d_ref(x_pad[:n_used])
    assert torch.equal(xq_r[:n_used].view(torch.uint8), qr_ref.view(torch.uint8))
    assert torch.equal(xs_r[:n_used].view(torch.uint8), sr_ref.view(torch.uint8))
    qc_ref, sc_ref = quantize_mxfp8_expert_major_2d2d_ref(x_pad_m, meta.starts_pad, meta.counts_pad)
    assert torch.equal(xq_c[:, :n_used].view(torch.uint8), qc_ref[:, :n_used].view(torch.uint8))
    used_sc_bytes = mod._pad_up(Din, 128) * (n_used // 32)
    assert torch.equal(
        xs_c.view(torch.uint8).reshape(-1)[:used_sc_bytes],
        sc_ref.view(torch.uint8).reshape(-1)[:used_sc_bytes],
    )

    # 3. NVFP4 3D weights & padded dual-axis (RTN bit-exact!)
    sg_w, wq4_r, ws4_r, wq4_c, ws4_c = mod._quantize_weights_nvfp4_3d(w1, need_row=True, need_col=True, round_fp32=True)
    for e in range(E):
        qr4_ref, sr4_ref = quantize_nvfp4_2d_ref(w1[e], sg_w[e], use_sr=False, round_fp32=True)
        qc4_ref, sc4_ref = quantize_nvfp4_2d_ref(w1[e].t().contiguous(), sg_w[e], use_sr=False, round_fp32=True)
        assert torch.equal(wq4_r[e].view(torch.uint8), qr4_ref.view(torch.uint8)), f"NVFP4 w3d row mismatch e={e}"
        assert torch.equal(ws4_r[e].view(torch.uint8), sr4_ref.view(torch.uint8).reshape(-1)), f"NVFP4 w3d s_row mismatch e={e}"
        assert torch.equal(wq4_c[e].view(torch.uint8), qc4_ref.view(torch.uint8)), f"NVFP4 w3d col mismatch e={e}"
        assert torch.equal(ws4_c[e].view(torch.uint8), sc4_ref.view(torch.uint8).reshape(-1)), f"NVFP4 w3d s_col mismatch e={e}"

    sg_x = torch.clamp(x.abs().amax().float() / mod.NVFP4_MAX_PRODUCT, min=1e-12).expand(E).contiguous()
    xq4_r, xs4_r, xq4_c, xs4_c = mod._quantize_nvfp4_padded(
        x, meta, sg_x, gather_mode=True, need_row=True, need_col=True, gate=gate, mask_zero_gate_col=True, use_sr_row=False, use_sr_col=False
    )
    qc4_ref, sc4_ref = quantize_nvfp4_expert_major_2d2d_ref(x_pad_m, meta.starts_pad, meta.counts_pad, sg_x, use_sr=False)
    assert torch.equal(xq4_c.view(torch.uint8)[:, : n_used // 2], qc4_ref.view(torch.uint8)[:, : n_used // 2])
    used_sc4_bytes = mod._pad_up(Din, 128) * (n_used // 16)
    assert torch.equal(
        xs4_c.view(torch.uint8).reshape(-1)[:used_sc4_bytes],
        sc4_ref.view(torch.uint8).reshape(-1)[:used_sc4_bytes],
    )
    print("[PASS] GPU Triton MXFP8 & NVFP4 quantizers are 100% bit-exact vs PyTorch reference (2D-3D & expert-major 2D-2D)!")


def test_gpu_parity_and_adversarial(dev: torch.device, caps: dict[str, Any]) -> dict[str, Any]:
    """Verify numerical parity vs FP32 & BF16 + adversarial ragged/empty/sentinel/gate==0 tests on GPU."""
    torch.manual_seed(42)
    results: dict[str, Any] = {}
    # Walnut exact expert dimensions (`d_g=512, F=384`) with ragged counts & empty experts
    S, K, E, Din, Fdim, Dout = 2049, 4, 16, 512, 384, 512
    idx, gate_base = _make_adversarial_routing(S, K, E, device=dev, include_empty=True, include_sentinel=True, seed=321)
    x_base = torch.randn(S, Din, device=dev, dtype=torch.bfloat16)
    w1_base = torch.randn(E, 2 * Fdim, Din, device=dev, dtype=torch.float32) * 0.04
    w2_base = torch.randn(E, Dout, Fdim, device=dev, dtype=torch.float32) * 0.04
    dy = torch.randn(S, Dout, device=dev, dtype=torch.bfloat16)

    # FP32 exact reference
    x_ref = x_base.float().clone().requires_grad_(True)
    g_ref = gate_base.clone().requires_grad_(True)
    w1_ref = w1_base.clone().requires_grad_(True)
    w2_ref = w2_base.clone().requires_grad_(True)
    y_ref = expert_swiglu_reference(x_ref, idx, g_ref, w1_ref, w2_ref)
    (y_ref * dy.float()).sum().backward()

    combos: list[tuple[str, str, float, float]] = [
        ("bf16", "same", 0.999, 0.999),
        ("rowwise_fp8", "same", 0.995, 0.990),
        ("rowwise_fp8", "bf16", 0.995, 0.997),
        ("mxfp8", "same", 0.996, 0.994),
        ("mxfp8", "bf16", 0.996, 0.998),
        ("nvfp4", "same", 0.955, 0.945),
        ("nvfp4", "mxfp8", 0.955, 0.960),
        ("nvfp4", "bf16", 0.955, 0.960),
    ]

    for recipe, dw_recipe, thr_act, thr_dw in combos:
        if recipe == "nvfp4" and not caps.get("nvfp4", {}).get("2d3d_bf16", False):
            print(f"  [SKIP {recipe}/{dw_recipe}] NVFP4 scaled_grouped_mm unsupported on this GPU: {caps['nvfp4'].get('error')}")
            results[f"{recipe}_dw_{dw_recipe}"] = {"skipped": True, "reason": caps["nvfp4"].get("error")}
            continue
        if recipe == "nvfp4" and dw_recipe == "same" and not caps.get("nvfp4", {}).get("2d2d_bf16", False):
            print(f"  [SKIP {recipe}/{dw_recipe}] NVFP4 2D-2D unsupported on this GPU")
            results[f"{recipe}_dw_{dw_recipe}"] = {"skipped": True, "reason": "nvfp4 2d2d unsupported"}
            continue
        if recipe == "mxfp8" and not caps.get("mxfp8", {}).get("2d3d_bf16", False):
            print(f"  [SKIP {recipe}/{dw_recipe}] MXFP8 scaled_grouped_mm unsupported: {caps['mxfp8'].get('error')}")
            results[f"{recipe}_dw_{dw_recipe}"] = {"skipped": True, "reason": caps["mxfp8"].get("error")}
            continue

        seed_grouped_nvfp4_sr(2026)
        x = x_base.clone().requires_grad_(True)
        g = gate_base.clone().requires_grad_(True)
        w1 = w1_base.clone().requires_grad_(True)
        w2 = w2_base.clone().requires_grad_(True)
        y = scaled_grouped_expert_ffn(
            x, idx, g, w1, w2, recipe=recipe, dw_recipe=dw_recipe, use_bwd_sr=(recipe == "nvfp4")  # type: ignore[arg-type]
        )
        (y * dy).sum().backward()
        torch.cuda.synchronize(dev)

        m = {
            "cos_y": round(_cos_sim(y, y_ref), 6),
            "rel_y": round(_rel_l2(y, y_ref), 5),
            "cos_dx": round(_cos_sim(x.grad, x_ref.grad), 6),
            "rel_dx": round(_rel_l2(x.grad, x_ref.grad), 5),
            "cos_dgate": round(_cos_sim(g.grad, g_ref.grad), 6),
            "cos_dw1": round(_cos_sim(w1.grad, w1_ref.grad), 6),
            "rel_dw1": round(_rel_l2(w1.grad, w1_ref.grad), 5),
            "cos_dw2": round(_cos_sim(w2.grad, w2_ref.grad), 6),
            "rel_dw2": round(_rel_l2(w2.grad, w2_ref.grad), 5),
        }
        results[f"{recipe}_dw_{dw_recipe}"] = m
        print(
            f"  [GPU {recipe:11s} dw={dw_recipe:5s}] cos: y={m['cos_y']:.5f} dx={m['cos_dx']:.5f} "
            f"dgate={m['cos_dgate']:.5f} dw1={m['cos_dw1']:.5f} dw2={m['cos_dw2']:.5f} | "
            f"rel: y={m['rel_y']:.4f} dw1={m['rel_dw1']:.4f} dw2={m['rel_dw2']:.4f}"
        )
        assert m["cos_y"] >= thr_act, f"{recipe}/{dw_recipe} y cos={m['cos_y']} < {thr_act}"
        assert m["cos_dx"] >= thr_act, f"{recipe}/{dw_recipe} dx cos={m['cos_dx']} < {thr_act}"
        assert m["cos_dgate"] >= thr_act, f"{recipe}/{dw_recipe} dgate cos={m['cos_dgate']} < {thr_act}"
        assert m["cos_dw1"] >= thr_dw, f"{recipe}/{dw_recipe} dw1 cos={m['cos_dw1']} < {thr_dw}"
        assert m["cos_dw2"] >= thr_dw, f"{recipe}/{dw_recipe} dw2 cos={m['cos_dw2']} < {thr_dw}"
        for empty_e in (0, E // 2, E - 1):
            assert (w1.grad[empty_e] == 0).all().item(), f"GPU {recipe}/{dw_recipe}: empty expert {empty_e} dw1 != 0"
            assert (w2.grad[empty_e] == 0).all().item(), f"GPU {recipe}/{dw_recipe}: empty expert {empty_e} dw2 != 0"
        assert (g.grad.reshape(-1)[-5:] == 0).all().item(), f"GPU {recipe}/{dw_recipe}: sentinel dgate != 0"

    # Adversarial gate==0 + dY=inf on GPU
    for recipe in ("bf16", "rowwise_fp8", "mxfp8", "nvfp4"):
        if recipe == "nvfp4" and not caps.get("nvfp4", {}).get("2d2d_bf16", False):
            continue
        if recipe == "mxfp8" and not caps.get("mxfp8", {}).get("2d2d_bf16", False):
            continue
        x = x_base.clone().requires_grad_(True)
        g = gate_base.clone()
        g[0, :] = 0.0
        g.requires_grad_(True)
        w1 = w1_base.clone().requires_grad_(True)
        w2 = w2_base.clone().requires_grad_(True)
        y = scaled_grouped_expert_ffn(x, idx, g, w1, w2, recipe=recipe, dw_recipe="same")  # type: ignore[arg-type]
        dy_inf = dy.clone()
        dy_inf[0, :] = float("inf")
        y.backward(dy_inf)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(x.grad).all().item(), f"GPU {recipe}: non-finite dx under gate==0 + dY=inf!"
        assert torch.isfinite(w1.grad).all().item(), f"GPU {recipe}: non-finite dw1 under gate==0 + dY=inf!"
        assert torch.isfinite(w2.grad).all().item(), f"GPU {recipe}: non-finite dw2 under gate==0 + dY=inf!"

    print("[PASS] GPU numerical parity & adversarial edge-case suite passed!")
    return results


def test_gpu_video_grouped_moe_dropin(dev: torch.device, caps: dict[str, Any]) -> None:
    """Verify `VideoGroupedMoE` drop-in patch/unpatch & BF16 cooldown on live GPU."""
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear, set_fp8_enabled as trunk_set_fp8_enabled
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    torch.manual_seed(55)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = FP8Linear.from_linear(
                nn.Linear(2048, 2048, bias=False).to(dev),
                FP8Config(enabled=True, recipe="mxfp8", min_m=128, min_dim=256),
            )
            self.moe = VideoGroupedMoE(
                d_model=2048, groups=4, experts_per_group=64, top_k=4, expert_ffn=384, shared_ffn=2176, layer_idx=4
            ).to(dev)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.moe(x)

    blk = _Block()
    orig_ids = {n: id(p) for n, p in blk.named_parameters()}
    x = torch.randn(512, 2048, device=dev, dtype=torch.bfloat16)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_base = blk(x).clone()

    recipe = "mxfp8" if caps.get("mxfp8", {}).get("2d3d_bf16", False) else "rowwise_fp8"
    patch_gmoe_scaled_grouped_mm(blk, ScaledGroupedMoEConfig(recipe=recipe, dw_recipe="same", min_tokens=128))  # type: ignore[arg-type]
    assert {n: id(p) for n, p in blk.named_parameters()} == orig_ids

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_fp8 = blk(x)
        y_fp8.float().square().mean().backward()
    torch.cuda.synchronize(dev)
    assert _cos_sim(y_fp8, y_base) > 0.995
    assert blk.moe.experts.w1.grad is not None and torch.isfinite(blk.moe.experts.w1.grad).all().item()

    # Cooldown via trunk `fp8_linear.set_fp8_enabled(False)`
    trunk_set_fp8_enabled(blk, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_cd = blk(x).clone()
    assert _cos_sim(y_cd, y_base) > 0.9999
    unpatch_gmoe_scaled_grouped_mm(blk)
    print(f"[PASS] GPU VideoGroupedMoE drop-in ({recipe}) + BF16 cooldown verified!")


def bench_walnut_h4k4_gb300(
    dev: torch.device,
    caps: dict[str, Any],
    *,
    M: int = 65568,
    G: int = 4,
    N_prime: int = 64,
    k_prime: int = 4,
    d_g: int = 512,
    Fdim: int = 384,
    n_layers: int = 4,
    warmup: int = 5,
    iters: int = 15,
) -> dict[str, Any]:
    """Full Walnut `H4-K4` GB300 benchmark (`M=65,568, G=4, N'=64, k'=4, d_g=512, F=384`, `R=1,049,088`)."""
    S = M * G        # 262,272
    E = G * N_prime  # 256
    R = S * k_prime  # 1,049,088
    # Exact FLOPs per layer:
    #   fwd: FC1 (2*R*2F*d_g) + FC2 (2*R*d_g*F) = 6*R*F*d_g
    #   bwd: dAu + dW2 + dXs + dW1 = 2x fwd -> total = 18*R*F*d_g
    fwd_flops = 6.0 * R * Fdim * d_g
    tot_flops = 18.0 * R * Fdim * d_g

    print(
        f"\n=== Walnut H4-K4 GB300 Benchmark: M={M}, G={G}, S={S}, N'={N_prime} (E={E}), "
        f"k'={k_prime} (R={R:,}, ~{R / E:.1f} tok/expert), d_g={d_g}, F={Fdim} ==="
    )
    print(f"    Per-layer FLOPs: fwd={fwd_flops / 1e12:.3f} TF, fwd+bwd={tot_flops / 1e12:.3f} TF ({n_layers}L={n_layers * tot_flops / 1e12:.2f} TF)")

    torch.manual_seed(2026)
    # Realistic grouped routing: token group g routes strictly to experts [g*N' .. (g+1)*N'-1] with slight imbalance
    g_ids = (torch.arange(S, device=dev, dtype=torch.int32) % G).unsqueeze(1)
    # Mild Zipf-like jitter around uniform to exercise ragged counts (M_e % 128 != 0)!
    logits = torch.randn((S, N_prime), device=dev, dtype=torch.float32) * 0.35
    topk_vals, topk_local = torch.topk(logits, k_prime, dim=-1)
    idx = (g_ids * N_prime + topk_local.to(torch.int32)).contiguous()
    gate = F.softmax(topk_vals, dim=-1).to(torch.float32).contiguous()

    x_master = torch.randn((S, d_g), device=dev, dtype=torch.bfloat16)
    w1_master = torch.randn((E, 2 * Fdim, d_g), device=dev, dtype=torch.float32) * 0.02
    w2_master = torch.randn((E, d_g, Fdim), device=dev, dtype=torch.float32) * 0.02
    dout_master = torch.randn((S, d_g), device=dev, dtype=torch.bfloat16)

    bench_configs: list[tuple[str, str, str]] = [
        ("bf16_grouped_mm", "bf16", "same"),
        ("rowwise_fp8_all", "rowwise_fp8", "same"),
        ("rowwise_fp8_bf16_dw", "rowwise_fp8", "bf16"),
        ("mxfp8_all", "mxfp8", "same"),
        ("mxfp8_bf16_dw", "mxfp8", "bf16"),
        ("nvfp4_all", "nvfp4", "same"),
        ("nvfp4_mxfp8_dw", "nvfp4", "mxfp8"),
        ("nvfp4_bf16_dw", "nvfp4", "bf16"),
    ]

    out_bench: dict[str, Any] = {
        "geometry": {"M": M, "G": G, "S": S, "N_prime": N_prime, "E": E, "k_prime": k_prime, "R": R, "d_g": d_g, "F": Fdim, "n_layers": n_layers},
        "flops": {"fwd_tflop": round(fwd_flops / 1e12, 4), "total_tflop": round(tot_flops / 1e12, 4)},
        "recipes": {},
    }

    bf16_tot_ms: float | None = None

    for label, recipe, dw_recipe in bench_configs:
        if recipe == "nvfp4" and not caps.get("nvfp4", {}).get("2d3d_bf16", False):
            out_bench["recipes"][label] = {"skipped": True, "reason": caps["nvfp4"].get("error")}
            print(f"  [{label:22s}] SKIPPED (nvfp4 2d3d unsupported)")
            continue
        if recipe == "nvfp4" and dw_recipe == "same" and not caps.get("nvfp4", {}).get("2d2d_bf16", False):
            out_bench["recipes"][label] = {"skipped": True, "reason": "nvfp4 2d2d unsupported"}
            print(f"  [{label:22s}] SKIPPED (nvfp4 2d2d unsupported)")
            continue
        if recipe == "mxfp8" and not caps.get("mxfp8", {}).get("2d3d_bf16", False):
            out_bench["recipes"][label] = {"skipped": True, "reason": caps["mxfp8"].get("error")}
            print(f"  [{label:22s}] SKIPPED (mxfp8 unsupported)")
            continue

        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats(dev)

        def _time_fwd_and_bwd(compute_dw: bool) -> tuple[float, float]:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            x = x_master.detach().requires_grad_(True)
            g = gate.detach().requires_grad_(True)
            w1 = w1_master.detach().requires_grad_(compute_dw)
            w2 = w2_master.detach().requires_grad_(compute_dw)
            ev0.record()
            y = scaled_grouped_expert_ffn(
                x, idx, g, w1, w2, recipe=recipe, dw_recipe=dw_recipe, use_bwd_sr=(recipe == "nvfp4")  # type: ignore[arg-type]
            )
            ev1.record()
            y.backward(dout_master)
            ev2.record()
            torch.cuda.synchronize(dev)
            return ev0.elapsed_time(ev1), ev1.elapsed_time(ev2)

        for _ in range(warmup):
            _time_fwd_and_bwd(True)
            _time_fwd_and_bwd(False)

        fwds, bwds_all, bwds_dx = [], [], []
        for _ in range(iters):
            tf, tb = _time_fwd_and_bwd(True)
            fwds.append(tf)
            bwds_all.append(tb)
            _, tdx = _time_fwd_and_bwd(False)
            bwds_dx.append(tdx)

        def _med(xs: list[float]) -> float:
            s = sorted(xs)
            return s[len(s) // 2]

        fwd_ms = _med(fwds)
        bwd_ms = _med(bwds_all)
        dx_ms = _med(bwds_dx)
        dw_ms = max(0.0, bwd_ms - dx_ms)
        tot_ms = fwd_ms + bwd_ms
        if label == "bf16_grouped_mm":
            bf16_tot_ms = tot_ms
        step_4l_ms = tot_ms * n_layers
        delta_4l_ms = (tot_ms - bf16_tot_ms) * n_layers if bf16_tot_ms is not None else 0.0
        tflops = (tot_flops / (tot_ms * 1e-3)) / 1e12
        peak_gib = torch.cuda.max_memory_allocated(dev) / (1024**3)

        rec = {
            "recipe": recipe,
            "dw_recipe": dw_recipe,
            "fwd_ms": round(fwd_ms, 3),
            "bwd_dx_ms": round(dx_ms, 3),
            "bwd_dw_ms": round(dw_ms, 3),
            "bwd_total_ms": round(bwd_ms, 3),
            "total_ms_per_layer": round(tot_ms, 3),
            "projected_4l_ms_per_step": round(step_4l_ms, 2),
            "delta_4l_vs_bf16_ms": round(delta_4l_ms, 2),
            "speedup_vs_bf16": round(bf16_tot_ms / tot_ms, 3) if bf16_tot_ms else 1.0,
            "achieved_tflops": round(tflops, 1),
            "peak_gib": round(peak_gib, 2),
        }
        out_bench["recipes"][label] = rec
        print(
            f"  [{label:22s}] fwd={fwd_ms:5.2f} | bwd={bwd_ms:5.2f} (dX={dx_ms:5.2f}, dW={dw_ms:5.2f}) | "
            f"tot={tot_ms:5.2f} ms/L | 4L={step_4l_ms:6.2f} ms ({delta_4l_ms:+6.2f} ms, {rec['speedup_vs_bf16']:.2f}x) | "
            f"{tflops:6.1f} TF/s | peak={peak_gib:5.2f} GiB",
            flush=True,
        )

    return out_bench


def main() -> None:
    ap = argparse.ArgumentParser(description="Test & benchmark Blackwell sm_103 FP8/MXFP8/NVFP4 Grouped GEMM for Walnut H4-K4")
    ap.add_argument("--cpu-only", action="store_true", help="Run CPU-only verification suite (zero CUDA calls)")
    ap.add_argument("--skip-bench", action="store_true", help="Skip full H4-K4 M=65,568 benchmark in GPU mode")
    ap.add_argument("--M", type=int, default=65568, help="Tokens per step for benchmark (default: Walnut 65,568)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--out-json", type=str, default="", help="Optional path to save JSON capability/parity/audit/bench report")
    args = ap.parse_args()

    print("=== Phase 1: CPU-Only Verification Suite ===")
    test_cpu_ast_and_triton_kernels()
    test_cpu_capability_probe_safe()
    test_cpu_padded_route_meta_invariants()
    test_cpu_swizzle_and_quantizers()
    test_cpu_autograd_all_recipes()
    test_cpu_video_grouped_moe_dropin_and_cooldown()
    print("=== ALL CPU-ONLY TESTS PASSED! ===")

    if args.cpu_only:
        return

    assert torch.cuda.is_available(), "CUDA required for GPU test/benchmark mode (pass --cpu-only for CPU mode)"
    dev = torch.device("cuda")
    clear_compiled_kernels_audit()

    print("\n=== Phase 2: Live GPU Capability Probe ===")
    caps = probe_scaled_grouped_mm_capabilities(dev, use_cache=False, isolate_rowwise=True)
    print(json.dumps(caps, indent=2))

    print("\n=== Phase 3: GPU Bit-Exact Quantizer & Autograd Parity Tests ===")
    test_gpu_quantizers_bit_exact(dev)
    parity_rep = test_gpu_parity_and_adversarial(dev, caps)
    test_gpu_video_grouped_moe_dropin(dev, caps)

    print("\n=== Phase 4: PTXAS Spill & SMEM Audit (0/0 B Spills, SMEM <= 99 KiB) ===")
    ptxas_rep = audit_ptxas_spills_and_smem()

    bench_rep: dict[str, Any] = {}
    if not args.skip_bench:
        print("\n=== Phase 5: Full Walnut H4-K4 GB300 Benchmark ===")
        bench_rep = bench_walnut_h4k4_gb300(dev, caps, M=args.M, warmup=args.warmup, iters=args.iters)
        # Re-audit in case H4-K4 dimensions triggered new Triton kernel specializations!
        ptxas_rep = audit_ptxas_spills_and_smem()

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "capabilities": caps,
            "parity": parity_rep,
            "ptxas_audit": ptxas_rep,
            "benchmark": bench_rep,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report to {out_path}")


if __name__ == "__main__":
    main()
