"""Comprehensive CPU + Blackwell GB300 (sm_103) unit, adversarial, gradcheck, CUDAGraph, DDP/GP, & 0-spill tests for ``gmoe_fast``.

Covers 100% of audit findings across #1545 (@astra-auditor), #1549 (@bug-hunter), and #1555 (@carbon-auditor).
"""
from __future__ import annotations

import copy
import inspect
import math
import os
import re
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (REPO_ROOT, ROOT):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
_WALNUT_SRC = os.path.join(REPO_ROOT, "b300_400m_scratch", "src")
if os.path.isdir(_WALNUT_SRC) and _WALNUT_SRC not in sys.path:
    sys.path.append(_WALNUT_SRC)

from gmoe_fast import (  # noqa: E402
    AsyncExpertCommOverlap,
    FastGMoEConfig,
    FusedBiasUpdate,
    FusedExpertAdamW,
    FusedShardedExpertAdamW,
    GroupParallelGMoEDispatcher,
    PackedCountsAllReducer,
    RegionalGMoECUDAGraph,
    SharedStreamOverlap,
    SimulatedProcessGroup,
    StaticGMoEInferGraph,
    StaticGMoETrainGraph,
    accelerate_gmoe_model,
    clear_all_gmoe_fast_caches,
    compile_backbone_regional,
    compute_gmoe_roofline_schedule,
    create_fast_video_optimizer,
    expert_shard_range,
    fast_combine,
    fast_expert_ffn,
    fast_expert_infer_fwd,
    fused_horizontal_proj_shared_fc1,
    fused_merge_shared_fc2,
    fused_rmsnorm_gmoe_fs_router,
    fused_rmsnorm_grouped_router,
    fused_shared_act,
    get_all_gmoe_fast_compiled_kernels,
    model_8xb300_scaling,
    pack_video_frames_for_tcgen05,
    restore_gmoe_model,
)
from moe_bench.layers.moe_layers import GroupedMoE  # noqa: E402
from moe_bench.layers.routing import expert_counts, grouped_topk_route  # noqa: E402
from moe_bench.model import GPT, ModelConfig  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="requires CUDA GB300")


def _ref_gmoe_prologue(z_pre, norm_w, router_w, route_bias, scale, eps, norm_mode, top_k, norm_topk, aux_coef_base, recalibrate_aux=True):
    t, d = z_pre.shape
    g, n, d_sub = router_w.shape
    tensors = [z_pre, router_w] + ([norm_w] if norm_w is not None else []) + ([route_bias] if route_bias is not None else [])
    fdt = torch.float64 if any(x.dtype == torch.float64 for x in tensors) else torch.float32
    if norm_mode == "global":
        zf = z_pre.to(fdt)
        z = F.rms_norm(zf, (d,), None if norm_w is None else norm_w.to(fdt), eps) * scale
        z_out = z.to(z_pre.dtype)
    elif norm_mode == "per_group":
        zf = z_pre.to(fdt)
        zc = F.rms_norm(zf.view(t, g, d_sub), (d_sub,), eps=eps).reshape(t, d)
        z = (zc * norm_w.to(fdt) if norm_w is not None else zc) * scale
        z_out = z.to(z_pre.dtype)
    else:
        # Match moe_layers.py: z = z_pre * scale in z_pre.dtype before float promotion!
        if z_pre.dtype in (torch.bfloat16, torch.float16):
            z_out = z_pre * scale
            z = z_out.to(fdt)
        else:
            z = z_pre.to(fdt) * scale
            z_out = z.to(z_pre.dtype)
    logits = torch.einsum("tgd,gnd->tgn", z.view(t, g, d_sub), router_w.to(fdt))
    lse = torch.logsumexp(logits, dim=-1).reshape(t * g)
    probs = torch.softmax(logits, dim=-1)
    sel = probs.detach() + route_bias.detach().to(fdt).unsqueeze(0) if route_bias is not None else probs.detach()
    sel = torch.where(torch.isnan(sel), torch.full_like(sel, float("-inf")), sel)
    loc_idx = torch.sort(sel, dim=-1, descending=True, stable=True).indices[..., :top_k]
    gate = probs.gather(-1, loc_idx)
    if norm_topk:
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    goff = (torch.arange(g, device=z_pre.device, dtype=torch.int64) * n).view(1, g, 1)
    flat_idx = (loc_idx + goff).to(torch.int32).reshape(t * g, top_k)
    gate = gate.reshape(t * g, top_k)
    pmean = probs.mean(dim=0)
    counts = expert_counts(flat_idx, g * n).view(g, n)
    coef = aux_coef_base / math.sqrt(g) if recalibrate_aux else aux_coef_base
    aux = (coef * n * ((counts.to(fdt) / max(t, 1)) * pmean).sum()) if (coef > 0 and t > 0) else gate.new_zeros(())
    return z_out, flat_idx, gate, lse, pmean, counts, aux


# =============================================================================
# 1. Offline Blackwell sm_103a ptxas-blackwell 0-Spill & <=99 KiB SMEM Audit (Runs on CPU!)
# =============================================================================


def test_offline_sm103a_ptxas_zero_spills_and_smem():
    """Verify EVERY Triton kernel in ``gmoe_fast`` compiles on sm_103a with 0 B spills & SMEM <= 99 KiB,
    including both unaligned (attrs={}) and 16B-aligned (tt.divisibility=16) + equal_to_1 (T=1/G=1/K=1) specs (#1549/#1555)."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from gmoe_fast import fast_expert_ops as feo
    from gmoe_fast import fused_epilogue as fe
    from gmoe_fast import fused_expert_opt as fopt
    from gmoe_fast import fused_router_prologue as frp

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell")
    assert os.path.isfile(ptxas), f"ptxas-blackwell not found at {ptxas}"
    target = GPUTarget("cuda", 103, 32)
    smem_cap = 99 * 1024

    def _div16_attrs(fn, sig, div_names=()):
        attrs = {}
        for idx, arg_name in enumerate(fn.arg_names):
            if arg_name in sig and (sig[arg_name].startswith("*") or arg_name in div_names):
                attrs[(idx,)] = [["tt.divisibility", 16]]
        return attrs

    from concurrent.futures import ThreadPoolExecutor

    ptx_jobs: list[tuple[str, str]] = []

    def audit(name, fn, sig, constexprs, num_warps=4, num_stages=2, attrs=None):
        sig_full = dict(sig)
        for arg_n in fn.arg_names:
            if arg_n not in sig_full and arg_n not in constexprs:
                sig_full[arg_n] = "i32"
        src = ASTSource(fn, signature=sig_full, constexprs=constexprs, attrs=attrs)
        comp = triton.compile(src, target=target, options={"num_warps": num_warps, "num_stages": num_stages})
        smem = int(comp.metadata.shared)
        assert smem <= smem_cap, f"{name}: SMEM {smem} > {smem_cap}"
        # Check BOTH Triton runtime ptxas (-O3) AND explicit --regAllocOptLevel=2 (#1637 #1)!
        assert int(getattr(comp, "n_spills", 0)) == 0, f"{name} spilled {comp.n_spills} B under runtime ptxas -O3!"
        ptx_jobs.append((name, comp.asm["ptx"]))

    def _run_ptxas_pair(item: tuple[str, str]) -> None:
        name, ptx_src = item
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
            f.write(ptx_src)
            p = f.name
        try:
            for opt_flags in (("-O3",), ("-lineinfo", "--regAllocOptLevel=2")):
                flag_lbl = " ".join(opt_flags)
                out = subprocess.run(
                    [ptxas, *opt_flags, "--gpu-name=sm_103a", "-v", p, "-o", "/dev/null"],
                    capture_output=True, text=True,
                )
                assert out.returncode == 0, f"{name} ptxas ({flag_lbl}) failed:\n{out.stderr}"
                m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", out.stderr)
                assert m is not None, f"{name} ({flag_lbl}) missing spill line:\n{out.stderr}"
                _st_b, ss, sl = map(int, m.groups())
                assert ss == 0 and sl == 0, f"{name} spilled {ss}/{sl} B on sm_103a ({flag_lbl})!"
        finally:
            os.unlink(p)

    # 1A. Router prologue kernels (all NORM_MODE 0/1/2, *bf16/*fp32, N_PAD 16..256, TF32/IEEE, div16 + T=1/G=1/K=1!)
    for z_ty in ("*bf16", "*fp32"):
        for nm, bds_n in ((0, (256, 1024)), (1, (1024, 2048)), (2, (256,))):
            for bd_n in bds_n:
                bt_n = 1 if bd_n >= 2048 else (2 if bd_n >= 1024 else 4)
                nw_n = 8 if bd_n >= 1024 else 4
                sig_rn = {
                    "z_pre_ptr": z_ty, "norm_w_ptr": "*fp32", "z_out_ptr": z_ty, "inv_rms_ptr": "*fp32",
                    "zt_g_ptr": "*fp32", "T": "i32", "D": "i32", "G": "i32", "d_sub": "i32",
                    "scale": "fp32", "eps": "fp32", "stride_zp": "i32", "stride_zo": "i32",
                }
                attrs_rn = _div16_attrs(frp._rmsnorm_scale_bf16_kernel, sig_rn, ("D", "d_sub", "stride_zp", "stride_zo"))
                for w_zout, w_ztg in ((True, False), (True, True)):
                    audit(
                        f"rmsnorm_scale_{z_ty[1:]}_nm{nm}_bd{bd_n}_ztg{int(w_ztg)}",
                        frp._rmsnorm_scale_bf16_kernel,
                        sig_rn,
                        {"HAS_NORM_W": nm != 0, "NORM_MODE": nm, "WRITE_ZOUT": w_zout, "WRITE_ZTG": w_ztg,
                         "BLOCK_T": bt_n, "BLOCK_D": bd_n},
                        num_warps=nw_n, num_stages=2, attrs=attrs_rn,
                    )

    for n_pad in (16, 32, 64, 128, 256):
        bs_sm = 4 if n_pad >= 256 else 8
        for t_eq1 in (False, True):
            sig_sm = {
                "logits_gt_ptr": "*fp32", "flat_idx_ptr": "*i32", "gate_ptr": "*fp32", "dgate_ptr": "*fp32",
                "dlse_ptr": "*fp32", "dpm_ptr": "*fp32", "dlogits_gt_ptr": "*fp32",
                "T": "constexpr" if t_eq1 else "i32", "G": "i32", "N": "i32", "K": "i32",
            }
            ce_sm = {"HAS_DGATE": True, "HAS_DLSE": True, "HAS_DPMEAN": True, "NORM_TOPK": True, "BS": bs_sm, "N_PAD": n_pad}
            if t_eq1:
                ce_sm["T"] = 1
            for use_al in (False, True):
                audit(
                    f"softmax_gt_bwd_N{n_pad}_t1_{int(t_eq1)}_al{int(use_al)}",
                    frp._softmax_topk_lse_gt_bwd_kernel,
                    sig_sm, ce_sm,
                    num_warps=4 if n_pad <= 64 else 8, num_stages=2,
                    attrs=_div16_attrs(frp._softmax_topk_lse_gt_bwd_kernel, sig_sm, ("N",)) if use_al else None,
                )

        for tf32 in (True, False):
            for z_ty in ("*fp16", "*bf16", "*fp32"):
                z_dt = torch.float16 if z_ty == "*fp16" else (torch.bfloat16 if z_ty == "*bf16" else torch.float32)
                for nm in (0, 1, 2):
                    # Full #1730 #1 matrix: *fp16/*bf16/*fp32, nm in (0,1,2), all (hb, ws), ntk in (True, False), & div16(stride_zp) in (True, False)!
                    for has_bias, with_stats in ((True, True), (True, False), (False, True), (False, False)):
                        for ntk_f in (True, False):
                            bt_f, bk_f, nw_f, st_f = frp._router_fwd_tile_cfg(
                                n_pad, tf32, z_dt, nm,
                                with_stats=with_stats, has_bias=has_bias, norm_topk=ntk_f,
                            )[:4]
                            for div_zp in (True, False):
                                for s_ty in ("i32", "i64") if (div_zp and not has_bias and not tf32 and ntk_f) else ("i32",):
                                    for eq1_key in (None, "T") if (div_zp and has_bias and ntk_f and z_ty != "*fp16") else (None,):
                                        sig_f = {
                                            "z_pre_ptr": z_ty, "inv_rms_ptr": "*fp32", "norm_w_ptr": "*fp32", "router_w_ptr": "*fp32",
                                            "bias_ptr": "*fp32", "idx_ptr": "*i32", "gate_ptr": "*fp32", "lse_ptr": "*fp32",
                                            "psum_ptr": "*fp32", "pcnt_ptr": "*i32", "T": "i32", "G": "i32", "N": "i32", "d_sub": "i32",
                                            "K": "i32", "scale": "fp32", "chunk_rows": "i32", "stride_zp": s_ty, "stride_rw_g": "i32",
                                            "stride_rw_n": "i32",
                                        }
                                        ce_f = {
                                            "HAS_NORM_W": nm != 0, "HAS_BIAS": has_bias, "NORM_MODE": nm, "NORM_TOPK": ntk_f,
                                            "WITH_STATS": with_stats, "ALLOW_TF32": tf32, "BT": bt_f, "BK": bk_f, "N_PAD": n_pad,
                                        }
                                        if eq1_key is not None:
                                            sig_f[eq1_key] = "constexpr"
                                            ce_f[eq1_key] = 1
                                        div_keys = ("d_sub", "stride_zp", "stride_rw_g", "stride_rw_n") if div_zp else ("d_sub", "stride_rw_g", "stride_rw_n")
                                        attrs_f = _div16_attrs(frp._fused_rmsnorm_router_fwd_kernel, sig_f, div_keys)
                                        audit(
                                            f"router_fwd_{z_ty[1:]}_nm{nm}_N{n_pad}_tf32{int(tf32)}_hb{int(has_bias)}_ws{int(with_stats)}_ntk{int(ntk_f)}_dzp{int(div_zp)}_{s_ty}_eq{eq1_key}",
                                            frp._fused_rmsnorm_router_fwd_kernel, sig_f, ce_f,
                                            num_warps=nw_f, num_stages=st_f, attrs=attrs_f,
                                        )

                    for norm_topk in (True, False):
                        bt_b, bk_b, nw_b, st_b = frp._router_bwd_tile_cfg(
                            n_pad, tf32, torch.bfloat16 if z_ty == "*bf16" else torch.float32, nm, norm_topk=norm_topk,
                        )[:4]
                        for s_ty in ("i32", "i64") if (not norm_topk or n_pad <= 32) else ("i32",):
                            for eq1_key in (None, "T") if (norm_topk and s_ty == "i32") else (None,):
                                sig_b = {
                                    "z_pre_ptr": z_ty, "inv_rms_ptr": "*fp32", "norm_w_ptr": "*fp32", "router_w_ptr": "*fp32",
                                    "idx_ptr": "*i32", "gate_ptr": "*fp32", "dgate_ptr": "*fp32", "dlse_ptr": "*fp32",
                                    "dpm_ptr": "*fp32", "dz_tilde_ptr": "*fp32", "dw_part_ptr": "*fp32",
                                    "T": "i32", "G": "i32", "N": "i32", "d_sub": "i32", "K": "i32", "scale": "fp32",
                                    "chunk_rows": "i32", "stride_zp": s_ty, "stride_rw_g": "i32", "stride_rw_n": "i32",
                                    "stride_dzt": s_ty,
                                }
                                ce_b = {
                                    "HAS_NORM_W": nm != 0, "NORM_MODE": nm, "HAS_DGATE": True, "HAS_DLSE": True,
                                    "HAS_DPMEAN": True, "NORM_TOPK": norm_topk, "ALLOW_TF32": tf32, "BT": bt_b, "BK": bk_b, "N_PAD": n_pad,
                                }
                                if eq1_key is not None:
                                    sig_b[eq1_key] = "constexpr"
                                    ce_b[eq1_key] = 1
                                attrs_b = _div16_attrs(frp._fused_router_bwd_zero_temp_kernel, sig_b, ("d_sub", "stride_zp", "stride_rw_g", "stride_rw_n", "stride_dzt"))
                                audit(
                                    f"router_bwd_{z_ty[1:]}_nm{nm}_N{n_pad}_tf32{int(tf32)}_ntk{int(norm_topk)}_{s_ty}_eq{eq1_key}",
                                    frp._fused_router_bwd_zero_temp_kernel, sig_b, ce_b,
                                    num_warps=nw_b, num_stages=st_b, attrs=attrs_b,
                                )

    # Grouped FP32 GEMM fallback kernel (normal & transposed stride_am=1 + contig stride_bk=1, #1636 #4b)
    for tf32 in (True, False):
        bk_g = 32 if tf32 else 16
        for trans_a in (False, True):
            st_g = 1 if (not tf32 or trans_a) else 2
            for contig_b in (False, True):
                sig_gg = {
                    "a_ptr": "*fp32", "b_ptr": "*fp32", "out_ptr": "*fp32",
                    "G": "i32", "M": "i32", "N": "i32", "K": "i32",
                    "stride_ag": "i32", "stride_am": "constexpr" if trans_a else "i32", "stride_ak": "i32",
                    "stride_bg": "i32", "stride_bn": "i32", "stride_bk": "constexpr" if contig_b else "i32",
                    "stride_og": "i32", "stride_om": "i32",
                }
                ce_gg = {"ALLOW_TF32": tf32, "BM": 32, "BN": 64, "BK": bk_g}
                if trans_a:
                    ce_gg["stride_am"] = 1
                if contig_b:
                    ce_gg["stride_bk"] = 1
                audit(
                    f"grouped_fp32_gemm_tf32{int(tf32)}_ta{int(trans_a)}_cb{int(contig_b)}",
                    frp._grouped_fp32_gemm_kernel, sig_gg, ce_gg,
                    num_warps=4, num_stages=st_g,
                    attrs=_div16_attrs(frp._grouped_fp32_gemm_kernel, sig_gg, ("N", "K")),
                )

    audit(
        "reduce_dw_part", frp._reduce_dw_part_kernel,
        {"dw_part_ptr": "*fp32", "dw_out_ptr": "*fp32", "C": "i32", "G": "i32", "N": "i32", "d_sub": "i32"},
        {"BLOCK_C": 16, "BLOCK_E": 256}, num_warps=4, num_stages=2,
    )
    if hasattr(frp, "_logits_metrics_kernel"):
        for has_fs_m in (False, True):
            for n_pad_m, m_pad_m in ((16, 16), (256, 32), (1024, 64), (2048, 256)):
                nw_m = 16 if n_pad_m >= 2048 else (8 if n_pad_m > 512 else 4)
                audit(
                    f"logits_metrics_fs{int(has_fs_m)}_N{n_pad_m}_M{m_pad_m}", frp._logits_metrics_kernel,
                    {"logits_ptr": "*fp32", "active_ptr": "*i32", "part_ptr": "*fp32", "tok_miss_ptr": "*fp32",
                     "Bf": "i32", "Nf": "i32", "G": "i32", "N": "i32", "M": "i32",
                     "stride_bf": "i32", "stride_nf": "i32", "stride_g": "i32"},
                    {"HAS_FS_MISS": has_fs_m, "N_PAD": n_pad_m, "M_PAD": m_pad_m},
                    num_warps=nw_m, num_stages=1,
                )
    for nm, bds in ((0, (256, 1024)), (1, (128, 256, 512, 1024, 2048)), (2, (64, 128, 256))):
        for bd in bds:
            bt_b = 1 if bd >= 2048 else (2 if bd >= 1024 else 4)
            nw_b = 8 if bd >= 1024 else 4
            for dzr_gt in (False, True):
                audit(
                    f"rmsnorm_bwd_dual_nm{nm}_bd{bd}_gt{int(dzr_gt)}", frp._rmsnorm_scale_bwd_dual_kernel,
                    {"z_pre_ptr": "*bf16", "inv_rms_ptr": "*fp32", "norm_w_ptr": "*fp32", "dz_bf16_ptr": "*bf16",
                     "dz_router_ptr": "*fp32", "dz_pre_ptr": "*bf16", "dw_part_ptr": "*fp32",
                     "T": "i32", "D": "i32", "G": "i32", "d_sub": "i32", "scale": "fp32",
                     "stride_zp": "i32", "stride_dzb": "i32", "stride_dzr": "i32", "stride_dzp": "i32", "stride_dwp": "i32"},
                    {"HAS_NORM_W": nm != 0, "NORM_MODE": nm, "HAS_DZ_BF16": True, "HAS_DZ_ROUTER": True,
                     "DZR_IS_GT": dzr_gt, "BLOCK_T": bt_b, "BLOCK_D": bd},
                    num_warps=nw_b, num_stages=2,
                )

    # 1B. Epilogue kernels (1D scalar-row coalesced BF <= 512 + Dual-K GEMM with stride_resn & div16!)
    for act in (0, 1):
        for bf, nw in ((128, 4), (256, 4), (512, 8)):
            audit(
                f"shared_act_fwd_{act}_bf{bf}", fe._shared_act_fwd_kernel,
                {"h_ptr": "*bf16", "a_ptr": "*bf16", "T": "i32", "Fdim": "i32", "stride_h": "i32", "stride_a": "i32"},
                {"ACT": act, "BLOCK_T": 1, "BLOCK_F": bf}, num_warps=nw, num_stages=2,
            )
            audit(
                f"shared_act_bwd_{act}_bf{bf}", fe._shared_act_bwd_kernel,
                {"h_ptr": "*bf16", "da_ptr": "*bf16", "dh_ptr": "*bf16", "T": "i32", "Fdim": "i32",
                 "stride_h": "i32", "stride_da": "i32", "stride_dh": "i32"},
                {"ACT": act, "BLOCK_T": 1, "BLOCK_F": bf}, num_warps=nw, num_stages=2,
            )
    dk_args = fe._dual_k_gemm_kernel.arg_names
    for bm in (64, 128):
        for sb1n_eq1 in (False, True):
            for sb2n_eq1 in (False, True):
                for has_res in (False, True):
                    col_b = sb1n_eq1 or sb2n_eq1
                    nw_dk = 8 if (bm == 128 or col_b) else 4
                    st_dk = 2 if col_b else 3
                    sig_dk = {
                        "a1_ptr": "*bf16", "b1_ptr": "*bf16", "a2_ptr": "*bf16", "b2_ptr": "*bf16", "res_ptr": "*bf16",
                        "out_ptr": "*bf16", "M": "i32", "N": "i32", "K1": "i32", "K2": "i32",
                        "stride_a1m": "i32", "stride_a1k": "constexpr",
                        "stride_b1n": "constexpr" if sb1n_eq1 else "i32", "stride_b1k": "i32" if sb1n_eq1 else "constexpr",
                        "stride_a2m": "i32", "stride_a2k": "constexpr",
                        "stride_b2n": "constexpr" if sb2n_eq1 else "i32", "stride_b2k": "i32" if sb2n_eq1 else "constexpr",
                        "stride_resm": "i32", "stride_outm": "i32",
                    }
                    if "stride_resn" in dk_args:
                        sig_dk["stride_resn"] = "i32"
                    ce_dk = {
                        "stride_a1k": 1,
                        "stride_b1n" if sb1n_eq1 else "stride_b1k": 1,
                        "stride_a2k": 1,
                        "stride_b2n" if sb2n_eq1 else "stride_b2k": 1,
                        "HAS_RES": has_res, "BM": bm, "BN": 64, "BK": 64, "GROUP_M": 8,
                    }
                    div_dk = ["N", "K1", "K2", "stride_a1m", "stride_a2m", "stride_outm"]
                    div_dk.append("stride_b1k" if sb1n_eq1 else "stride_b1n")
                    div_dk.append("stride_b2k" if sb2n_eq1 else "stride_b2n")
                    if has_res:
                        div_dk.append("stride_resm")
                    attrs_dk = _div16_attrs(fe._dual_k_gemm_kernel, sig_dk, tuple(div_dk))
                    audit(
                        f"dual_k_gemm_{bm}_sb1n{int(sb1n_eq1)}_sb2n{int(sb2n_eq1)}_res{int(has_res)}",
                        fe._dual_k_gemm_kernel, sig_dk, ce_dk, num_warps=nw_dk, num_stages=st_dk, attrs=attrs_dk,
                    )

    # 1C. Expert ops kernels (incl. BM=128 BK=64, tile_map BLOCK_E=8192, combine *fp32 K=12, wgrad *fp32!)
    assert not hasattr(feo, "_fast_gmoe_fs_fused_infer_kernel"), "Dead spilling _fast_gmoe_fs_fused_infer_kernel must be removed (#1549 §3.3)"
    for be in (16, 256, 1024, 4096, 8192):
        audit(
            f"tile_map_be{be}", feo._fast_tile_map_kernel,
            {"offs_ptr": "*i32", "te_ptr": "*i32", "ts_ptr": "*i32", "E": "i32", "P": "i32"},
            {"BM": 64, "BLOCK_E": be, "BLOCK_J": 128},
            num_warps=8 if be >= 4096 else 4, num_stages=2,
        )
    comb_args = feo._fast_combine_kernel.arg_names
    for o_ty in ("*bf16", "*fp32"):
        for bd in (64, 128, 256):
            bs = 16 if (bd >= 256 or (bd >= 128 and o_ty == "*fp32")) else 32
            sig_cb = {
                "o_ptr": o_ty, "inv_ptr": "*i32", "gate_ptr": "*fp32", "out_ptr": o_ty, "offs_ptr": "*i32",
                "S": "i32", "D": "i32", "E": "i32", "stride_o": "i32", "stride_out": "i32",
            }
            if "O_ROWS" in comb_args:
                sig_cb["O_ROWS"] = "i32"
            audit(
                f"combine_{o_ty[1:]}_bd{bd}_k12", feo._fast_combine_kernel, sig_cb,
                {"K": 12, "HAS_GATE": True, "HAS_LIMIT": True, "BLOCK_S": bs, "BLOCK_D": bd},
                num_warps=4, num_stages=2,
            )

    fc1_args = feo._fast_gather_fc1_act_kernel.arg_names
    gr_args = feo._fast_grouped_rows_kernel.arg_names
    for bm, bk_fc1, st_fc1 in ((64, 64, 2), (128, 32, 3), (128, 64, 2)):
        for has_am in (False, True):
            for act in (0, 1):
                sig_fc1 = {
                    "x_ptr": "*bf16", "src_ptr": "*i32", "w1_ptr": "*bf16", "offs_ptr": "*i32", "te_ptr": "*i32",
                    "ts_ptr": "*i32", "active_map_ptr": "*i32", "h_ptr": "*bf16", "a_ptr": "*bf16",
                    "D": "i32", "Fdim": "i32", "stride_x": "i32", "stride_w1e": "i32", "stride_h": "i32", "stride_a": "i32",
                }
                if "nan_flag_ptr" in fc1_args:
                    sig_fc1["nan_flag_ptr"] = "*i32"
                if "E_W" in fc1_args:
                    sig_fc1["E_W"] = "i32"
                if "E_TOT" in fc1_args:
                    sig_fc1["E_TOT"] = "i32"
                attrs_fc1 = _div16_attrs(feo._fast_gather_fc1_act_kernel, sig_fc1, ("D", "Fdim", "stride_x", "stride_w1e", "stride_h", "stride_a"))
                audit(
                    f"fc1_bm{bm}_bk{bk_fc1}_am{int(has_am)}_act{act}", feo._fast_gather_fc1_act_kernel, sig_fc1,
                    {"HAS_ACTIVE_MAP": has_am, "BM": bm, "BN": 64, "BK": bk_fc1, "SAVE_H": not has_am, "ACT": act},
                    num_warps=8, num_stages=st_fc1, attrs=attrs_fc1,
                )
        for has_am in (False, True):
            for sbk_const in (True, False):
                sig_gr = {
                    "a_ptr": "*bf16", "b_ptr": "*bf16", "out_ptr": "*bf16", "offs_ptr": "*i32", "te_ptr": "*i32",
                    "ts_ptr": "*i32", "active_map_ptr": "*i32", "nan_flag_ptr": "*i32",
                    "K": "i32", "N": "i32", "R": "i32", "E": "i32",
                    "stride_a": "i32", "stride_be": "i32",
                    "stride_bk": ("constexpr" if sbk_const else "i32"),
                    "stride_bn": "i32", "stride_o": "i32",
                }
                if "E_W" in gr_args:
                    sig_gr["E_W"] = "i32"
                div_gr = ("K", "N", "stride_a", "stride_be", "stride_bn", "stride_o") if sbk_const else ("K", "N", "stride_a", "stride_be", "stride_bk", "stride_o")
                attrs_gr = _div16_attrs(feo._fast_grouped_rows_kernel, sig_gr, div_gr)
                c_gr = {"HAS_ACTIVE_MAP": has_am, "BM": bm, "BN": 64, "BK": 64}
                if sbk_const:
                    c_gr["stride_bk"] = 1
                audit(
                    f"grouped_rows_bm{bm}_bk64_am{int(has_am)}_sbk{int(sbk_const)}", feo._fast_grouped_rows_kernel, sig_gr,
                    c_gr, num_warps=4 if bm == 64 else 8, num_stages=3, attrs=attrs_gr,
                )

    dau_args = feo._fast_dau_chunked_kernel.arg_names
    for act in (0, 1):
        for comp_dg in (True, False) if ("COMPUTE_DGATE" in dau_args) else (True,):
            sig_dau = {
                "dy_ptr": "*bf16", "src_ptr": "*i32", "slot_ptr": "*i32", "w2_ptr": "*bf16", "offs_ptr": "*i32",
                "te_ptr": "*i32", "ts_ptr": "*i32", "h_ptr": "*bf16", "gate_ptr": "*fp32", "dh_ptr": "*bf16",
                "aw_ptr": "*bf16", "dgp_ptr": "*fp32", "src_w2_ptr": "*i32", "Dout": "i32", "Fdim": "i32",
                "K_slots": "i32", "stride_dy": "i32", "stride_w2e": "i32", "stride_h": "i32", "stride_dh": "i32",
                "stride_aw": "i32", "n_chunks": "i32",
            }
            if "aw_flag_ptr" in dau_args:
                sig_dau["aw_flag_ptr"] = "*i32"
            ce_dau: dict = {"BM": 64, "BN": 64, "BK": 64, "ACT": act}
            if "COMPUTE_DGATE" in dau_args:
                ce_dau["COMPUTE_DGATE"] = comp_dg
            audit(
                f"dau_chunked_act{act}_dg{int(comp_dg)}", feo._fast_dau_chunked_kernel, sig_dau,
                ce_dau, num_warps=8, num_stages=2,
                attrs=_div16_attrs(feo._fast_dau_chunked_kernel, sig_dau, ("Dout", "Fdim", "stride_dy", "stride_w2e", "stride_h", "stride_dh", "stride_aw")),
            )
    if hasattr(feo, "_zero_tail_rows_kernel"):
        for zt_ty in ("*bf16", "*fp32"):
            audit(
                f"zero_tail_rows_{zt_ty[1:]}", feo._zero_tail_rows_kernel,
                {"buf_ptr": zt_ty, "offs_ptr": "*i32", "R": "i32", "C": "i32", "E": "i32", "stride_m": "i32"},
                {"BLOCK_C": 256}, num_warps=4, num_stages=2,
            )
    if hasattr(feo, "_repair_nan_fc1_kernel"):
        for has_am_rf in (False, True):
            for bm_rf in (64, 128):
                for act_rf in (0, 1):
                    audit(
                        f"repair_nan_fc1_am{int(has_am_rf)}_bm{bm_rf}_act{act_rf}", feo._repair_nan_fc1_kernel,
                        {"x_ptr": "*bf16", "src_ptr": "*i32", "w1_ptr": "*bf16", "offs_ptr": "*i32", "te_ptr": "*i32",
                         "ts_ptr": "*i32", "active_map_ptr": "*i32", "nan_flag_ptr": "*i32", "h_ptr": "*bf16", "a_ptr": "*bf16",
                         "D": "i32", "Fdim": "i32", "S": "i32", "R": "i32", "E": "i32", "E_W": "i32", "n_tiles_m": "i32",
                         "stride_x": "i32", "stride_w1e": "i32", "stride_h": "i32", "stride_a": "i32"},
                        {"HAS_ACTIVE_MAP": has_am_rf, "BM": bm_rf, "BN": 64, "SAVE_H": not has_am_rf, "ACT": act_rf},
                        num_warps=4, num_stages=2,
                    )
    if hasattr(feo, "_repair_dau_chunked_kernel"):
        for act_rd in (0, 1):
            for comp_dg_rd in (True, False):
                audit(
                    f"repair_dau_chunked_act{act_rd}_dg{int(comp_dg_rd)}", feo._repair_dau_chunked_kernel,
                    {"dy_ptr": "*bf16", "src_ptr": "*i32", "slot_ptr": "*i32", "w2_ptr": "*bf16", "offs_ptr": "*i32",
                     "te_ptr": "*i32", "ts_ptr": "*i32", "h_ptr": "*bf16", "gate_ptr": "*fp32", "dh_ptr": "*bf16",
                     "dgp_ptr": "*fp32", "aw_flag_ptr": "*i32",
                     "Dout": "i32", "Fdim": "i32", "S": "i32", "R": "i32", "E": "i32", "K_slots": "i32", "n_tiles_m": "i32",
                     "stride_dy": "i32", "stride_w2e": "i32", "stride_h": "i32", "stride_dh": "i32", "n_chunks": "i32"},
                    {"BM": 64, "BN": 64, "ACT": act_rd, "COMPUTE_DGATE": comp_dg_rd},
                    num_warps=4, num_stages=2,
                )
    if hasattr(feo, "_repair_aw_wgrad2_kernel"):
        for out_ty_aw in ("*bf16", "*fp32"):
            for bm_aw in (64, 128):
                for act_aw in (0, 1):
                    audit(
                        f"repair_aw_wgrad2_{out_ty_aw[1:]}_bm{bm_aw}_act{act_aw}", feo._repair_aw_wgrad2_kernel,
                        {"dy_ptr": "*bf16", "h_ptr": "*bf16", "gate_ptr": "*fp32", "src_ptr": "*i32", "slot_ptr": "*i32",
                         "offs_ptr": "*i32", "out_ptr": out_ty_aw, "aw_flag_ptr": "*i32",
                         "M": "i32", "N": "i32", "R": "i32", "S": "i32", "K_slots": "i32", "E": "i32", "n_tiles_mn": "i32",
                         "stride_dy": "i32", "stride_h": "i32", "stride_oe": "i32", "stride_om": "i32"},
                        {"BM": bm_aw, "BN": 64, "ACT": act_aw},
                        num_warps=8 if bm_aw == 128 else 4, num_stages=2,
                    )
    audit(
        "dgate_reduce_scatter", feo._dgate_reduce_scatter_kernel,
        {"dgp_ptr": "*fp32", "src_ptr": "*i32", "slot_ptr": "*i32", "offs_ptr": "*i32", "dgate_out_ptr": "*fp32",
         "R": "i32", "E": "i32", "K_slots": "i32", "n_chunks": "i32"},
        {"BLOCK_R": 256, "MAX_NCH": 4}, num_warps=4, num_stages=2,
    )
    if hasattr(feo, "_fast_act_from_h_kernel"):
        for act_a in (0, 1):
            for bf_a, nw_a in ((128, 4), (256, 4), (512, 8)):
                audit(
                    f"act_from_h_{act_a}_bf{bf_a}", feo._fast_act_from_h_kernel,
                    {"h_ptr": "*bf16", "a_ptr": "*bf16", "R": "i32", "Fdim": "i32", "stride_h": "i32", "stride_a": "i32"},
                    {"ACT": act_a, "BLOCK_F": bf_a}, num_warps=nw_a, num_stages=2,
                )
    if hasattr(feo, "_fast_dgate_dot_o_kernel"):
        for br_dg, nw_dg in ((16, 4), (64, 8)):
            audit(
                f"dgate_dot_o_br{br_dg}", feo._fast_dgate_dot_o_kernel,
                {"dy_ptr": "*bf16", "o_ptr": "*bf16", "src_ptr": "*i32", "slot_ptr": "*i32", "offs_ptr": "*i32",
                 "dgate_out_ptr": "*fp32", "S": "i32", "R": "i32", "E": "i32", "Dout": "i32", "K_slots": "i32",
                 "stride_dy": "i32", "stride_o": "i32"},
                {"BLOCK_R": br_dg, "BLOCK_D": 128}, num_warps=nw_dg, num_stages=2,
            )
    if hasattr(feo, "_fast_dgate_from_inv_kernel"):
        for one_d_dg, bs_dg, bd_dg, nw_dgi in ((True, 8, 128, 4), (True, 8, 256, 8), (False, 8, 128, 4)):
            audit(
                f"dgate_from_inv_od{int(one_d_dg)}_bs{bs_dg}_bd{bd_dg}", feo._fast_dgate_from_inv_kernel,
                {"dy_ptr": "*bf16", "o_ptr": "*bf16", "inv_ptr": "*i32", "offs_ptr": "*i32",
                 "dgate_out_ptr": "*fp32", "S": "i32", "R": "i32", "E": "i32", "Dout": "i32", "K_slots": "i32",
                 "stride_dy": "i32", "stride_o": "i32"},
                {"ONE_D_TILE": one_d_dg, "BLOCK_S": bs_dg, "BLOCK_D": bd_dg}, num_warps=nw_dgi, num_stages=2,
            )
    if hasattr(feo, "_repair_nan_grouped_rows_kernel"):
        for has_am_rp in (False, True):
            for bm_rp in (64, 128):
                audit(
                    f"repair_nan_gr_{has_am_rp}_bm{bm_rp}", feo._repair_nan_grouped_rows_kernel,
                    {"a_ptr": "*bf16", "b_ptr": "*bf16", "out_ptr": "*bf16", "offs_ptr": "*i32", "te_ptr": "*i32",
                     "ts_ptr": "*i32", "active_map_ptr": "*i32", "nan_flag_ptr": "*i32",
                     "K": "i32", "N": "i32", "R": "i32", "E": "i32", "n_tiles_m": "i32",
                     "stride_a": "i32", "stride_be": "i32", "stride_bk": "i32", "stride_bn": "i32", "stride_o": "i32"},
                    {"HAS_ACTIVE_MAP": has_am_rp, "BM": bm_rp, "BN": 64}, num_warps=(8 if bm_rp == 128 else 4), num_stages=2,
                )
    if hasattr(feo, "_repair_nan_wgrad_kernel"):
        for out_ty_rw in ("*bf16", "*fp32"):
            for ga_rw, gb_rw in ((True, False), (False, True), (False, False)):
                for bm_rw in (64, 128):
                    audit(
                        f"repair_nan_wg_{out_ty_rw}_{ga_rw}_{gb_rw}_bm{bm_rw}", feo._repair_nan_wgrad_kernel,
                        {"a_ptr": "*bf16", "b_ptr": "*bf16", "srca_ptr": "*i32", "srcb_ptr": "*i32",
                         "offs_ptr": "*i32", "out_ptr": out_ty_rw, "nan_flag_ptr": "*i32",
                         "M": "i32", "N": "i32", "R": "i32", "S_A": "i32", "S_B": "i32", "E": "i32", "n_tiles_mn": "i32",
                         "stride_a": "i32", "stride_b": "i32", "stride_oe": "i32", "stride_om": "i32"},
                        {"BM": bm_rw, "BN": 64, "GA": ga_rw, "GB": gb_rw}, num_warps=(8 if bm_rw == 128 else 4), num_stages=2,
                    )
    wg_cfg_fn = getattr(feo, "_wgrad_tile_cfg", None)
    for out_ty in ("*bf16", "*fp32"):
        out_dt = torch.bfloat16 if out_ty == "*bf16" else torch.float32
        for ga, gb in ((True, False), (False, True), (False, False)):
            for bm in (64, 128):
                if callable(wg_cfg_fn):
                    bm_u, nw_wg, st_wg = wg_cfg_fn(bm, out_dt, ga=ga, gb=gb)
                    if bm_u != bm:
                        continue
                else:
                    if bm == 128 and out_ty == "*fp32" and (not ga) and (not gb):
                        continue
                    nw_wg = 4 if bm == 64 else 8
                    st_wg = 2 if (bm == 128 and out_ty == "*fp32") else 3
                sig_wg = {
                    "a_ptr": "*bf16", "b_ptr": "*bf16", "srca_ptr": "*i32", "srcb_ptr": "*i32", "offs_ptr": "*i32",
                    "out_ptr": out_ty, "nan_flag_ptr": "*i32",
                    "M": "i32", "N": "i32", "R": "i32", "S_A": "i32", "S_B": "i32", "e_base": "i32",
                    "stride_a": "i32", "stride_b": "i32", "stride_oe": "i32", "stride_om": "i32",
                }
                attrs_wg = _div16_attrs(feo._fast_wgrad_exact_kernel, sig_wg, ("M", "N", "stride_a", "stride_b", "stride_oe", "stride_om"))
                audit(
                    f"wgrad_bm{bm}_{out_ty[1:]}_ga{int(ga)}_gb{int(gb)}",
                    feo._fast_wgrad_exact_kernel, sig_wg,
                    {"BM": bm, "BN": 64, "BK": 64, "GA": ga, "GB": gb}, num_warps=nw_wg, num_stages=st_wg,
                    attrs=attrs_wg,
                )

    # 1D. Optimizer & bias update kernels (incl. N_PAD=2048 IS_PROP=True/False, inv_scale_addr i64, sync_live_bf16)
    for inv_s_ty in ("i32", "i64"):
        sig_gns = {
            "grad_ptrs_ptr": "*i64", "chunk_lens_ptr": "*i32", "is_bf16_ptr": "*i32", "is_sharded_ptr": "*i32",
            "rep_partials_ptr": "*fp32", "exp_partials_ptr": "*fp32", "n_chunks": "i32",
        }
        if "inv_scale_addr" in fopt._grad_norm_chunk_sq_kernel.arg_names:
            sig_gns["inv_scale_addr"] = inv_s_ty
        audit(
            f"grad_norm_sq_{inv_s_ty}", fopt._grad_norm_chunk_sq_kernel,
            sig_gns, {"BLOCK": 4096}, num_warps=8, num_stages=2,
        )
    audit(
        "reduce_sq_partials", fopt._reduce_sq_partials_kernel,
        {"rep_partials_ptr": "*fp32", "exp_partials_ptr": "*fp32", "rep_sq_out_ptr": "*fp32",
         "exp_sq_out_ptr": "*fp32", "n_partials": "i32"},
        {"BLOCK_P": 1024}, num_warps=4, num_stages=2,
    )
    fc_args = fopt._finalize_clip_coef_kernel.arg_names
    sig_fc = {"rep_sq_ptr": "*fp32", "exp_sq_ptr": "*fp32", "total_norm_ptr": "*fp32", "clip_coef_ptr": "*fp32"}
    if "step_ptr" in fc_args:
        sig_fc["step_ptr"] = "*i32"
    sig_fc["max_norm"] = "fp32"
    sig_fc["eps"] = "fp32"
    audit("finalize_clip_coef", fopt._finalize_clip_coef_kernel, sig_fc, {}, num_warps=1, num_stages=1)
    if hasattr(fopt, "_sanitize_clip_coef_kernel"):
        audit(
            "sanitize_clip_coef", fopt._sanitize_clip_coef_kernel,
            {"ext_coef_ptr": "*fp32", "out_coef_ptr": "*fp32", "step_ptr": "*i32"},
            {}, num_warps=1, num_stages=1,
        )
    if hasattr(fopt, "_sanitize_ext_with_norm_kernel"):
        sig_sen = {
            an: ("*i32" if "step" in an else "*fp32")
            for an in fopt._sanitize_ext_with_norm_kernel.arg_names
        }
        audit("sanitize_ext_with_norm", fopt._sanitize_ext_with_norm_kernel, sig_sen, {}, num_warps=1, num_stages=1)
    if hasattr(fopt, "_advance_param_steps_kernel"):
        audit(
            "advance_param_steps", fopt._advance_param_steps_kernel,
            {"param_steps_ptr": "*i32", "param_has_grad_ptr": "*i32", "chunk_pidx_ptr": "*i32",
             "chunk_steps_ptr": "*i32", "clip_coef_ptr": "*fp32", "n_params": "i32", "n_chunks": "i32"},
            {"BLOCK": 1024}, num_warps=4, num_stages=2,
        )
    if hasattr(fopt, "_step_inc_kernel"):
        for hc_si in (False, True):
            audit(
                f"step_inc_hc{int(hc_si)}", fopt._step_inc_kernel,
                {"step_ptr": "*i32", "clip_coef_ptr": "*fp32"},
                {"HAS_CLIP": hc_si}, num_warps=1, num_stages=1,
            )

    adam_args = fopt._fused_adamw_chunk_kernel.arg_names
    for hc_ad in (True, False):
        for zg_ad in (True, False):
            for sl_eq1 in (False, True) if ("sync_live_bf16" in adam_args) else (False,):
                sig_adam = {
                    "master_ptrs_ptr": "*i64", "live_ptrs_ptr": "*i64", "grad_ptrs_ptr": "*i64", "m_ptrs_ptr": "*i64",
                    "v_ptrs_ptr": "*i64", "chunk_lens_ptr": "*i32", "group_ids_ptr": "*i32", "flags_ptr": "*i32",
                    "lr_buf_ptr": "*fp32", "wd_buf_ptr": "*fp32", "b1_buf_ptr": "*fp32", "b2_buf_ptr": "*fp32",
                    "eps_buf_ptr": "*fp32", "clip_coef_ptr": "*fp32",
                }
                if "chunk_steps_ptr" in adam_args:
                    sig_adam["chunk_steps_ptr"] = "*i32"
                elif "param_steps_ptr" in adam_args:
                    sig_adam["param_steps_ptr"] = "*i32"
                    sig_adam["chunk_pidx_ptr"] = "*i32"
                elif "step_ptr" in adam_args:
                    sig_adam["step_ptr"] = "*i32"
                sig_adam["n_chunks"] = "i32"
                ce_adam: dict = {"HAS_CLIP": hc_ad, "ZERO_GRAD": zg_ad, "BLOCK": 1024}
                if "sync_live_bf16" in adam_args:
                    if sl_eq1:
                        sig_adam["sync_live_bf16"] = "constexpr"
                        ce_adam["sync_live_bf16"] = 1
                    else:
                        sig_adam["sync_live_bf16"] = "i32"
                audit(
                    f"fused_adamw_hc{int(hc_ad)}_zg{int(zg_ad)}_sl{int(sl_eq1)}",
                    fopt._fused_adamw_chunk_kernel, sig_adam, ce_adam, num_warps=4, num_stages=2,
                )
    for is_prop in (False, True):
        for n_pad_b in (16, 256, 2048):
            audit(
                f"bias_update_prop{int(is_prop)}_npad{n_pad_b}", fopt._fused_multilayer_bias_update_kernel,
                {"bias_ptrs_ptr": "*i64", "count_ptrs_ptr": "*i64", "rates_ptr": "*fp32", "clips_ptr": "*fp32",
                 "G": "i32", "N": "i32"},
                {"IS_PROP": is_prop, "N_PAD": n_pad_b}, num_warps=4, num_stages=2,
            )

    assert len(ptx_jobs) >= 1600, f"Expected >= 1600 kernel variants (3200+ PTXAS checks), got {len(ptx_jobs)}"
    with ThreadPoolExecutor(max_workers=32) as pool:
        for _ in pool.map(_run_ptxas_pair, ptx_jobs):
            pass


# =============================================================================
# 2. Fused Router Prologue Parity, Edge Cases, & FP64 Gradcheck (CPU + CUDA)
# =============================================================================


@pytest.mark.parametrize("norm_mode", ["global", "per_group", "none"])
@pytest.mark.parametrize("norm_topk", [False, True])
@pytest.mark.parametrize("has_nw", [True, False])
def test_fused_router_prologue_fp64_gradcheck_cpu(norm_mode, norm_topk, has_nw):
    torch.manual_seed(42)
    t, g, d_sub, n, k = 5, 2, 4, 6, 2
    d = g * d_sub
    z_pre = torch.randn(t, d, dtype=torch.float64, requires_grad=True)
    nw = torch.randn(d, dtype=torch.float64, requires_grad=True) if (has_nw and norm_mode != "none") else None
    rw = torch.randn(g, n, d_sub, dtype=torch.float64, requires_grad=True)
    rb = torch.randn(g, n, dtype=torch.float64) * 0.05

    out = fused_rmsnorm_grouped_router(
        z_pre, rw, k, norm_w=nw, route_bias=rb, norm_mode=norm_mode,
        norm_topk=norm_topk, aux_coef_base=0.01, allow_tf32=False,
    )
    rz, ridx, rgate, rlse, rpm, rcnt, raux = _ref_gmoe_prologue(
        z_pre, nw, rw, rb, math.sqrt(g), 1e-6, norm_mode, k, norm_topk, 0.01,
    )
    torch.testing.assert_close(out["z_out"], rz, rtol=1e-12, atol=1e-12)
    assert torch.equal(out["flat_idx"], ridx)
    torch.testing.assert_close(out["gate"], rgate, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(out["lse"], rlse, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(out["probs_mean"], rpm, rtol=1e-12, atol=1e-12)
    assert torch.equal(out["counts"], rcnt)
    torch.testing.assert_close(out["aux_loss"], raux, rtol=1e-12, atol=1e-12)

    def fn(z_, rw_, *opt_nw):
        nw_ = opt_nw[0] if opt_nw else None
        res = fused_rmsnorm_grouped_router(
            z_, rw_, k, norm_w=nw_, route_bias=rb, norm_mode=norm_mode,
            norm_topk=norm_topk, aux_coef_base=0.05, allow_tf32=False,
        )
        return res["z_out"], res["gate"], res["lse"], res["aux_loss"]

    inputs = (z_pre, rw, nw) if nw is not None else (z_pre, rw)
    assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-4)


def test_p1_router_precision_empty_counts_fs_pbar_and_compact_order():
    """#1545 :825, :845, :1429, :1584, :1673, :1686 & #1549 §2b/§2c."""
    # 1. Empty T == 0 returns ZERO counts & probs_mean (NEVER uninitialized INT64_MAX!)
    z0 = torch.empty(0, 16, dtype=torch.float32, requires_grad=True)
    rw = torch.randn(2, 8, 8, dtype=torch.float32, requires_grad=True)
    out0 = fused_rmsnorm_grouped_router(z0, rw, 2, with_stats=True, allow_tf32=False)
    assert out0["counts"].shape == (2, 8) and torch.all(out0["counts"] == 0)
    assert out0["probs_mean"].shape == (2, 8) and torch.all(out0["probs_mean"] == 0.0)
    (out0["z_out"].sum() + out0["gate"].sum()).backward()
    assert z0.grad is not None and rw.grad is not None

    # 2. Prefix-only GMoE-FS (N_frame == 0 with t_tot > 0) raises ValueError; t_tot == 0 keeps gate connected & valid active IDs!
    with pytest.raises(ValueError):
        fused_rmsnorm_gmoe_fs_router(torch.randn(2, 16), rw, frame_m=4, top_k=2, num_frames=1, num_prefix=2, batch_size=1)
    z_fs0 = torch.empty(0, 16, dtype=torch.float32, requires_grad=True)
    rw_fs0 = torch.randn(2, 8, 8, dtype=torch.float32, requires_grad=True)
    rr_fs0 = fused_rmsnorm_gmoe_fs_router(z_fs0, rw_fs0, frame_m=4, top_k=2, num_frames=1, num_prefix=0, batch_size=1)
    assert rr_fs0["gate"].requires_grad
    assert bool(((rr_fs0["active_experts"] >= 0) & (rr_fs0["active_experts"] < 8)).all())
    (rr_fs0["z_out"].sum() + rr_fs0["gate"].sum()).backward()
    assert rw_fs0.grad is not None

    # 3. BF16 inner_norm=False (norm_mode="none") matches stock GroupedMoE (z_pre * scale in BF16 before float!)
    torch.manual_seed(1234)
    m_nin = GroupedMoE(32, 4, 8, 2, 16, shared_ffn=0, inner_norm=False).bfloat16()
    m_nin.router_w = nn.Parameter(m_nin.router_w.float())
    m_nin.route_bias = m_nin.route_bias.float()
    m_nin_f = copy.deepcopy(m_nin)
    accelerate_gmoe_model(m_nin_f, FastGMoEConfig(allow_tf32_router=False))
    x_bf = torch.randn(16, 32, dtype=torch.bfloat16)
    torch.testing.assert_close(m_nin_f(x_bf), m_nin(x_bf), rtol=1e-3, atol=1e-3)

    # 4. Mixed FP32 z_pre + FP64 router_w promotes to FP64 without losing precision!
    z_mix = torch.randn(6, 16, dtype=torch.float32, requires_grad=True)
    rw_fp64 = torch.randn(2, 8, 8, dtype=torch.float64, requires_grad=True)
    out_mix = fused_rmsnorm_grouped_router(z_mix, rw_fp64, 2, norm_mode="none", allow_tf32=False)
    _, ridx_m, rgate_m, *_ = _ref_gmoe_prologue(z_mix, None, rw_fp64, None, math.sqrt(2.0), 1e-6, "none", 2, False, 0.0)
    assert torch.equal(out_mix["flat_idx"], ridx_m)
    torch.testing.assert_close(out_mix["gate"], rgate_m, rtol=1e-12, atol=1e-12)

    # 5. Invalid norm_w shape rejected even when norm_mode="none"
    with pytest.raises(ValueError):
        fused_rmsnorm_grouped_router(torch.randn(4, 16), rw, 2, norm_w=torch.ones(5), norm_mode="none")

    # 6. General GMoE-FS (CPU & R > 0): frame_pbar stays differentiable & compact_idx / active_experts match fused_gmoe_fs_route!
    from moe_bench.kernels.fused_router_sort import fused_gmoe_fs_route

    torch.manual_seed(55)
    z_fs = torch.randn(12, 16, dtype=torch.float32, requires_grad=True)
    rw_fs = torch.randn(2, 8, 8, dtype=torch.float32, requires_grad=True)
    rr_gen = fused_rmsnorm_gmoe_fs_router(z_fs, rw_fs, frame_m=4, top_k=2, num_frames=1, num_prefix=0, batch_size=1)
    assert rr_gen["frame_pbar"].requires_grad, "frame_pbar must remain differentiable (#1545 :1673)!"
    # Compare active_experts & compact_idx directly against fused_gmoe_fs_route on exact same logits
    zf_ref = F.rms_norm(z_fs, (16,), None, 1e-6) * math.sqrt(2.0)
    logits_4d = torch.einsum("tgd,gnd->tgn", zf_ref.view(12, 2, 8), rw_fs).unsqueeze(0)
    rr_peer = fused_gmoe_fs_route(logits_4d, 4, 2)
    assert torch.equal(rr_gen["active_experts"], rr_peer["active_experts"])
    assert torch.equal(rr_gen["compact_idx"], rr_peer["compact_idx"])
    assert torch.equal(rr_gen["global_idx"], rr_peer["global_idx"])
    rr_gen["frame_pbar"].sum().backward()
    assert z_fs.grad is not None and rw_fs.grad is not None


# =============================================================================
# 3. Fused Epilogue: Broadcast Residual, T=1 Backward No-Alias, & Opcheck (#1545 P0 #2)
# =============================================================================


@pytest.mark.parametrize("act", ["swiglu", "relu2"])
def test_fused_shared_act_and_epilogues_fp64_gradcheck_cpu(act):
    torch.manual_seed(7)
    t, d, f = 6, 8, 6
    h = torch.randn(t, (2 if act == "swiglu" else 1) * f, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda h_: fused_shared_act(h_, act=act), (h,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Broadcast residuals: [1, d_out], [t, 1], and 0-D scalar () (#1545 P0 #2)!
    d_out = d + 2
    yr = torch.randn(t, d, dtype=torch.float64, requires_grad=True)
    sa = torch.randn(t, f, dtype=torch.float64, requires_grad=True)
    wm = torch.randn(d_out, d, dtype=torch.float64, requires_grad=True)
    ws2 = torch.randn(d_out, f, dtype=torch.float64, requires_grad=True)
    for res_shape in ((t, d_out), (1, d_out), (t, 1), ()):
        res = torch.randn(res_shape, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(fused_merge_shared_fc2, (yr, sa, wm, ws2, res), eps=1e-6, atol=1e-5, rtol=1e-4)

    # Contraction width mismatch must raise ValueError (#1545 P0 #2)
    with pytest.raises(ValueError):
        fused_merge_shared_fc2(yr, sa, torch.randn(d_out, d + 1, dtype=torch.float64), ws2)

    # T=1 merge backward must NOT raise custom-op alias error (#1545 P1 :471)!
    yr1 = torch.randn(1, 16, dtype=torch.float32, requires_grad=True)
    sa1 = torch.randn(1, 16, dtype=torch.float32, requires_grad=True)
    wm1 = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    ws1 = torch.randn(16, 16, dtype=torch.float32, requires_grad=True)
    out1 = fused_merge_shared_fc2(yr1, sa1, wm1, ws1)
    out1.sum().backward()
    assert yr1.grad is not None and sa1.grad is not None and yr1.grad.data_ptr() != sa1.grad.data_ptr()


# =============================================================================
# 4. Optimizer, BF16 Resume, Bias Update, & DDP/ZeRO-1/GP Regressions (#1545 & #1555)
# =============================================================================


def test_p0_optimizer_load_state_dict_bf16_precision_and_shard_validation():
    """#1545 P0 #1: load_state_dict must preserve exact FP32 master/exp_avg/exp_avg_sq on BF16 params & BF16 shadow on FP32 params."""
    p_bf = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
    opt1 = FusedExpertAdamW([p_bf], lr=1e-3)
    p_bf.grad = torch.full_like(p_bf, 0.1)
    opt1.step()
    # Inject exact FP32 sub-BF16 value 0.99967 (which BF16 rounds to 1.0!)
    opt1.state[p_bf]["master_param"].fill_(0.99967)
    opt1.state[p_bf]["exp_avg"].fill_(0.99967)
    opt1.state[p_bf]["exp_avg_sq"].fill_(0.99967)
    sd = copy.deepcopy(opt1.state_dict())

    p_bf2 = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))
    opt2 = FusedExpertAdamW([p_bf2], lr=1e-3)
    opt2.load_state_dict(sd)
    st2 = opt2.state[p_bf2]
    assert st2["master_param"].dtype == torch.float32 and st2["exp_avg"].dtype == torch.float32 and st2["exp_avg_sq"].dtype == torch.float32
    assert st2["master_param"].numel() == 16
    assert torch.allclose(st2["master_param"], torch.full((16,), 0.99967, dtype=torch.float32), rtol=0, atol=1e-7)
    assert torch.allclose(st2["exp_avg"], torch.full((16,), 0.99967, dtype=torch.float32), rtol=0, atol=1e-7)
    # Subsequent step must run cleanly without corruption
    p_bf2.grad = torch.full_like(p_bf2, 0.05)
    opt2.step()
    assert torch.isfinite(p_bf2).all()

    # FP32 3D param with bf16_shadow: load_state_dict must keep bf16_shadow as torch.bfloat16!
    p_fp = nn.Parameter(torch.randn(4, 4, 4, dtype=torch.float32))
    opt_sh1 = FusedExpertAdamW([p_fp], lr=1e-3, bf16_weight_shadows=True)
    p_fp.grad = torch.randn_like(p_fp)
    opt_sh1.step()
    sd_sh = copy.deepcopy(opt_sh1.state_dict())
    p_fp2 = nn.Parameter(p_fp.detach().clone())
    opt_sh2 = FusedExpertAdamW([p_fp2], lr=1e-3, bf16_weight_shadows=True)
    opt_sh2.load_state_dict(sd_sh)
    assert opt_sh2.state[p_fp2]["bf16_shadow"].dtype == torch.bfloat16
    assert p_fp2._gmoe_bf16_shadow.dtype == torch.bfloat16

    # Mismatched shard length in state_dict must raise ValueError!
    bad_sd = copy.deepcopy(sd)
    first_key = next(iter(bad_sd["state"]))
    bad_sd["state"][first_key]["exp_avg"] = torch.zeros(3, dtype=torch.float32)
    opt_bad = FusedExpertAdamW([nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))], lr=1e-3)
    with pytest.raises(ValueError):
        opt_bad.load_state_dict(bad_sd)


def test_p0_fused_bias_update_bf16_dynamic_attrs_and_global_counts():
    """#1545 P0 #3 & P1 :1047, :1070: BF16 route_bias safety, dynamic mode/rate/clip, and PackedCountsAllReducer preservation."""
    # 1. GroupedMoE.bfloat16() converts route_bias to BF16 -> FusedBiasUpdate must NOT cast BF16 ptr to *fp32!
    m_bf = GroupedMoE(32, 4, 8, 2, 16, bias_rate=1e-2).bfloat16()
    assert m_bf.route_bias.dtype == torch.bfloat16
    m_bf.last_counts = torch.tensor([[10, 0, 0, 0, 0, 0, 0, 0]] * 4, dtype=torch.int64)
    m_bf_ref = copy.deepcopy(m_bf)
    m_bf_ref.last_counts = m_bf.last_counts.clone()
    bu_bf = FusedBiasUpdate([m_bf])
    bu_bf.step()
    m_bf_ref.update_bias()
    torch.testing.assert_close(m_bf.route_bias, m_bf_ref.route_bias)

    # 2. Dynamic bias_mode / bias_rate / bias_clip mutated AFTER FusedBiasUpdate.__init__ must take effect!
    m_dyn = GroupedMoE(32, 2, 4, 2, 16, bias_rate=0.0)
    bu_dyn = FusedBiasUpdate([m_dyn])
    m_dyn.bias_rate = 0.05
    m_dyn.bias_mode = "prop"
    m_dyn.bias_clip = 0.01
    m_dyn.last_counts = torch.tensor([[20, 0, 0, 0], [0, 20, 0, 0]], dtype=torch.int64)
    m_dyn_ref = copy.deepcopy(m_dyn)
    m_dyn_ref.last_counts = m_dyn.last_counts.clone()
    bu_dyn.step()
    m_dyn_ref.update_bias()
    torch.testing.assert_close(m_dyn.route_bias, m_dyn_ref.route_bias, rtol=1e-6, atol=1e-6)

    # 3. PackedCountsAllReducer + FusedBiasUpdate: globally reduced last_counts [5, 7] must NOT be overwritten by local _pending_counts!
    pg2 = SimulatedProcessGroup(2)
    local_c = [torch.tensor([[5, 0]], dtype=torch.int64), torch.tensor([[0, 7]], dtype=torch.int64)]

    def _run_rank_bias(rank, pg):
        m = GroupedMoE(16, 1, 2, 1, 8, bias_rate=0.1)
        m.last_counts = local_c[rank].clone()
        m._pending_counts = local_c[rank].clone()
        red = PackedCountsAllReducer([m], process_group=pg)
        red.launch_async()
        red.wait_and_unpack()
        bu = FusedBiasUpdate([m])
        bu.step()
        return m.last_counts.clone(), m.route_bias.clone()

    outs = pg2.run_all_ranks(_run_rank_bias)
    for r in range(2):
        assert torch.equal(outs[r][0], torch.tensor([[5, 7]], dtype=torch.int64))
    assert torch.equal(outs[0][1], outs[1][1])


def test_p1_optimizer_unfreeze_add_group_per_param_step_and_default_nan_skip():
    """#1545 P1 :515, :522, :799, :849, :904 & #1555 item 3."""
    # 1. Unfreezing requires_grad_(True) & add_param_group must update params!
    p_frozen = nn.Parameter(torch.ones(8, 4), requires_grad=False)
    p_live = nn.Parameter(torch.ones(8, 4), requires_grad=True)
    opt = FusedExpertAdamW([p_frozen, p_live], lr=0.1, weight_decay=0.0)
    p_live.grad = torch.ones_like(p_live)
    opt.step()
    p_frozen.requires_grad_(True)
    p_frozen.grad = torch.ones_like(p_frozen)
    p_live.grad = torch.ones_like(p_live)
    opt.step()
    assert not torch.equal(p_frozen.detach(), torch.ones(8, 4)), "Unfrozen param was skipped!"

    p_added = nn.Parameter(torch.ones(4, 4))
    opt.add_param_group({"params": [p_added], "lr": 0.1, "weight_decay": 0.0})
    p_added.grad = torch.ones_like(p_added)
    opt.step()
    assert not torch.equal(p_added.detach(), torch.ones(4, 4)), "add_param_group param was skipped!"

    # 2. Per-param Adam step clock: p2 with grad=None on step 1 must use step=1 (0.900000), NOT step=2 (0.925586)!
    p1_f = nn.Parameter(torch.ones(4))
    p2_f = nn.Parameter(torch.ones(4))
    p1_r = nn.Parameter(torch.ones(4))
    p2_r = nn.Parameter(torch.ones(4))
    opt_f = FusedExpertAdamW([p1_f, p2_f], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    opt_r = torch.optim.AdamW([p1_r, p2_r], lr=0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    # Step 1: p2.grad is None
    p1_f.grad, p2_f.grad = torch.ones(4), None
    p1_r.grad, p2_r.grad = torch.ones(4), None
    opt_f.step()
    opt_r.step()
    # Step 2: p2 gets its VERY FIRST gradient!
    p1_f.grad, p2_f.grad = torch.ones(4), torch.ones(4)
    p1_r.grad, p2_r.grad = torch.ones(4), torch.ones(4)
    opt_f.step()
    opt_r.step()
    torch.testing.assert_close(p2_f, p2_r, rtol=1e-6, atol=1e-6)

    # 3. Default optimizer (max_grad_norm=0.0!) MUST skip NaN/Inf grads AND external NaN clip_coef!
    p_def = nn.Parameter(torch.tensor([2.0, 3.0]))
    opt_def = FusedExpertAdamW([p_def], lr=0.1, weight_decay=0.1)  # default max_grad_norm=0.0!
    p_def.grad = torch.tensor([float("nan"), 1.0])
    opt_def.step()
    assert torch.equal(p_def.detach(), torch.tensor([2.0, 3.0])), "Default max_grad_norm=0.0 corrupted param on NaN grad!"
    p_def.grad = torch.tensor([1.0, 1.0])
    opt_def.step(external_clip_coef=torch.tensor([float("nan")]))
    assert torch.equal(p_def.detach(), torch.tensor([2.0, 3.0])), "External NaN clip_coef corrupted param!"

    # 4. create_fast_video_optimizer (#1555 item 3): forwards **kwargs & puts CorrGDN2 2D no-decay params in wd=0!
    m_vid = nn.Module()
    m_vid.router_w = nn.Parameter(torch.randn(4, 8, 8))
    m_vid.A_log = nn.Parameter(torch.randn(4, 8))
    m_vid.register_tokens = nn.Parameter(torch.randn(4, 16))
    m_vid.proj = nn.Linear(16, 16, bias=False)
    vopt = create_fast_video_optimizer(
        m_vid, expert_opt_kind="fused_adamw", lr=1e-3, weight_decay=0.05,
        betas=(0.8, 0.9), bf16_weight_shadows=True, zero_grad_in_step=True,
    )
    assert vopt.bf16_weight_shadows is True and vopt.zero_grad_in_step is True
    assert vopt.defaults["betas"] == (0.8, 0.9)
    for g in vopt.param_groups:
        if any(p is m_vid.A_log or p is m_vid.register_tokens for p in g["params"]):
            assert g["weight_decay"] == 0.0, "2D CorrGDN2 A_log / register_tokens must have weight_decay=0.0!"


def test_p1_ddp_ep_overlap_real_pg_uneven_shards_fixed_order_and_prefetch(monkeypatch):
    """#1545 P1 DDP/EP: real ProcessGroup all_to_all, uneven shards (3 experts / 2 ranks), reversed hook order,
    missing hook flush, router_w unsharded, full zero_grad_in_step, missing-PG RuntimeError, & prefetch freshness."""
    from gmoe_fast.ddp_ep_overlap import _pg_all_to_all

    # 1. Real dist.ProcessGroup subclass must dispatch dist.all_to_all_single(..., group=pg), NOT pg.all_to_all_single(out, in)!
    called_dist = {"ok": False}

    class _FakeRealPG:
        def all_to_all_single(self, *args):
            raise TypeError("C++ ProcessGroup.all_to_all_single signature mismatch!")

    monkeypatch.setattr(dist, "ProcessGroup", _FakeRealPG)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    def _fake_a2a(out_t, in_t, group=None):
        called_dist["ok"] = isinstance(group, _FakeRealPG)
        out_t.copy_(in_t)

    monkeypatch.setattr(dist, "all_to_all_single", _fake_a2a)
    t_in = torch.randn(2, 4)
    t_out = torch.empty_like(t_in)
    _pg_all_to_all(t_out, t_in, _FakeRealPG())
    assert called_dist["ok"] and torch.equal(t_out, t_in)
    monkeypatch.undo()

    # 2. Missing collective guard on FusedShardedExpertAdamW(world_size=2, process_group=None) -> RuntimeError!
    p_uninit = nn.Parameter(torch.randn(4, 4, 4))
    p_uninit.grad = torch.randn_like(p_uninit)
    opt_uninit = FusedShardedExpertAdamW([p_uninit], rank=0, world_size=2, process_group=None, max_grad_norm=1.0)
    with pytest.raises(RuntimeError):
        opt_uninit.step()

    # 3. Uneven shards (E=3 across 2 ranks -> 1, 2) + router_w NOT sharded + 2-step zero_grad_in_step (1.0, NEVER 1.5!)
    pg2 = SimulatedProcessGroup(2)
    m_base = GroupedMoE(16, 2, 2, 1, 8, shared_ffn=0)  # router_w is [2, 2, 8] (3D!), experts.w1 is [4, 16, 8]
    w_uneven_0 = torch.randn(3, 4, 4)  # E=3 uneven across 2 ranks!
    rw_0 = m_base.router_w.detach().clone()

    # Reference single-rank 2-step update with unit grad
    p_exp_ref = nn.Parameter(w_uneven_0.clone())
    p_rw_ref = nn.Parameter(rw_0.clone())
    opt_ref = FusedExpertAdamW([p_exp_ref, p_rw_ref], lr=1e-2, weight_decay=0.0)
    for _ in range(2):
        p_exp_ref.grad = torch.ones_like(p_exp_ref)
        p_rw_ref.grad = torch.full_like(p_rw_ref, 2.0)
        opt_ref.step()

    def _run_uneven_and_router(rank, pg):
        m_loc = copy.deepcopy(m_base)
        p_exp = nn.Parameter(w_uneven_0.clone())
        p_exp._gmoe_is_expert = True
        comm = AsyncExpertCommOverlap([p_exp], rank=rank, world_size=2, process_group=pg, comm_dtype=torch.float32)
        # Note: m_loc is UNPATCHED, yet m_loc.router_w must NOT be sharded!
        opt = FusedShardedExpertAdamW(
            [p_exp, m_loc.router_w], rank=rank, world_size=2, process_group=pg,
            sync_params_after_step=True, zero_grad_in_step=True, lr=1e-2, weight_decay=0.0,
        )
        comm.attach_backward_hooks()
        for _ in range(2):
            (p_exp * 1.0).sum().backward()
            m_loc.router_w.grad = torch.full_like(m_loc.router_w, 2.0)
            comm.finish_reduce_scatters()
            opt.step()
        comm.remove_hooks()
        return p_exp.detach().clone(), m_loc.router_w.detach().clone(), opt._is_param_sharded(m_loc.router_w)

    u_outs = pg2.run_all_ranks(_run_uneven_and_router)
    for r in range(2):
        assert u_outs[r][2] is False, "3D router_w must NEVER be sharded across ZeRO-1 ranks!"
        torch.testing.assert_close(u_outs[r][0], p_exp_ref.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(u_outs[r][1], p_rw_ref.detach(), rtol=1e-5, atol=1e-5)

    # 4. Reversed backward hook arrival order (1 & 10 -> must stay 1 & 10, NEVER 5.5!) + missing branch on rank 1 (no deadlock!)
    def _run_reversed_and_missing(rank, pg):
        p_a = nn.Parameter(torch.zeros(4, 2, 2))
        p_b = nn.Parameter(torch.zeros(4, 2, 2))
        p_c = nn.Parameter(torch.zeros(4, 2, 2))  # unused on rank 1!
        comm = AsyncExpertCommOverlap([p_a, p_b, p_c], rank=rank, world_size=2, process_group=pg, comm_dtype=torch.float32)
        comm.attach_backward_hooks()
        if rank == 0:
            (p_a * 1.0).sum().backward()
            (p_b * 10.0).sum().backward()
            (p_c * 4.0).sum().backward()
        else:
            # Reversed order: p_b finishes BEFORE p_a, and p_c never receives a grad!
            (p_b * 10.0).sum().backward()
            (p_a * 1.0).sum().backward()
        comm.finish_reduce_scatters()
        comm.remove_hooks()
        e0, e1 = expert_shard_range(4, rank, 2)
        return p_a.grad[e0:e1].clone(), p_b.grad[e0:e1].clone(), p_c.grad[e0:e1].clone()

    rev_outs = pg2.run_all_ranks(_run_reversed_and_missing)
    for r in range(2):
        torch.testing.assert_close(rev_outs[r][0], torch.full((2, 2, 2), 1.0))
        torch.testing.assert_close(rev_outs[r][1], torch.full((2, 2, 2), 10.0))
        torch.testing.assert_close(rev_outs[r][2], torch.full((2, 2, 2), 2.0))  # (4 + 0) / 2 = 2.0!

    # 5. wait_weight_prefetch with NO pending gather must NOT stamp stale shadow fresh (#1545 :392)!
    p_pf = nn.Parameter(torch.ones(4, 2, 2))
    comm_pf = AsyncExpertCommOverlap([p_pf], rank=0, world_size=1, comm_dtype=torch.bfloat16)
    with torch.no_grad():
        p_pf.add_(5.0)  # bumps p_pf._version while shadow is still 1.0!
    assert p_pf._gmoe_bf16_shadow_ver != p_pf._version
    _ = comm_pf.wait_weight_prefetch(p_pf)
    assert p_pf._gmoe_bf16_shadow_ver != p_pf._version, "wait_weight_prefetch falsely stamped stale shadow fresh!"


# =============================================================================
# 5. Expert Ops Regressions: Combine 0*Inf/inv=-1, Sentinel NaN, Infer Route/FP32, Opcheck
# =============================================================================


def test_p1_fast_expert_ops_combine_nan_sentinel_infer_and_opcheck():
    """#1545 :113, :399, :852, :989, :1177, :1201, :1232 & #1549 §4."""
    from gmoe_fast import fast_expert_ops as feo
    from moe_bench.kernels.fused_router_sort import fused_gmoe_fs_route

    # 1. fast_combine: inv == -1 (no OOB!) and gate == 0.0 with o == Inf -> exact 0.0 (no NaN!)
    o_inf = torch.tensor([[float("inf"), -float("inf")], [2.0, 3.0]], dtype=torch.float32)
    inv_neg = torch.tensor([[0, -1], [1, 0]], dtype=torch.int32)
    gate_z = torch.tensor([[0.0, 0.5], [1.0, 0.0]], dtype=torch.float32)
    y_cb = fast_combine(o_inf, inv_neg, gate_z, 2, 2, torch.float32)
    assert not torch.isnan(y_cb).any()
    torch.testing.assert_close(y_cb, torch.tensor([[0.0, 0.0], [2.0, 3.0]]))

    # 2. Sentinel NaN in unrouted expert weights & unrouted x row must NOT poison dW / dx (#1545 :852)!
    x_s = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    idx_s = torch.tensor([[0, 4], [1, 4], [0, 1], [4, 4]], dtype=torch.int32)  # expert 2,3 unrouted; 4 is sentinel; tok 3 all-sentinel!
    gate_s = torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], dtype=torch.float32, requires_grad=True)
    w1_s = torch.randn(4, 32, 16, dtype=torch.float32)
    w2_s = torch.randn(4, 16, 16, dtype=torch.float32)
    w1_s[3].fill_(float("nan"))  # unrouted expert 3 has NaN weights!
    w1_s = w1_s.requires_grad_(True)
    w2_s = w2_s.requires_grad_(True)
    y_s = fast_expert_ffn(x_s, idx_s, gate_s, w1_s, w2_s, act="swiglu")
    assert not torch.isnan(y_s).any()
    y_s.sum().backward()
    assert not torch.isnan(x_s.grad).any() and not torch.isnan(w1_s.grad).any() and not torch.isnan(w2_s.grad).any()

    # 3. CPU fast_expert_infer_fwd: route-only + compact IDs + out-of-range invalid IDs (-3, E, E+5 -> 0.0!)
    T, G, N, M, kv, d = 6, 2, 8, 4, 2, 16
    xv = torch.randn(T * G, d, dtype=torch.float32)
    w1v = torch.randn(G * N, d, d, dtype=torch.float32)
    w2v = torch.randn(G * N, d, d, dtype=torch.float32)
    logits = torch.randn(1, T, G, N, dtype=torch.float32)
    rr_c = fused_gmoe_fs_route(logits, M, kv)
    rr_c["sort_is_compact"] = True
    y_cpu_route = fast_expert_infer_fwd(
        xv, None, rr_c["gate"], w1v, w2v, act="relu2",
        route=rr_c, active_experts=rr_c["active_experts"], experts_per_group=N,
    )
    y_cpu_ref = fast_expert_ffn(xv, rr_c["global_idx"], rr_c["gate"], w1v, w2v, act="relu2")
    torch.testing.assert_close(y_cpu_route, y_cpu_ref, rtol=1e-5, atol=1e-5)

    # Invalid negative & >= E IDs must produce exact 0.0 (NEVER clamped onto expert 0 or E-1!)
    bad_idx = torch.tensor([[-5, G * N], [G * N + 3, -1]], dtype=torch.int32)
    y_bad = fast_expert_infer_fwd(torch.ones(2, d), bad_idx, torch.ones(2, 2), w1v, w2v, act="relu2")
    assert torch.all(y_bad == 0.0)

    # 4. Presorted opcheck at s=40, k=2, e=4 (r=80 > 64, r//e = 20 < 128 -> catches BM=64 vs 128 FakeTensor bug #1549 §4!)
    xe40 = torch.randn(40, 16, dtype=torch.float64, requires_grad=True)
    idx40 = torch.randint(0, 4, (40, 2), dtype=torch.int32)
    gate40 = torch.rand(40, 2, dtype=torch.float64, requires_grad=True)
    w1_40 = torch.randn(4, 32, 16, dtype=torch.float64, requires_grad=True)
    w2_40 = torch.randn(4, 16, 16, dtype=torch.float64, requires_grad=True)
    perm40 = torch.argsort(idx40.reshape(-1), stable=True)
    src40 = (perm40 // 2).to(torch.int32)
    slot40 = (perm40 % 2).to(torch.int32)
    inv40 = torch.empty_like(perm40, dtype=torch.int32)
    inv40[perm40] = torch.arange(80, dtype=torch.int32)
    cnt40 = torch.zeros(4, dtype=torch.int32).scatter_add_(0, idx40.reshape(-1).long(), torch.ones(80, dtype=torch.int32))
    offs40 = torch.cumsum(cnt40, 0, dtype=torch.int32)
    torch.library.opcheck(
        feo._fast_expert_ffn_presorted_fwd_op,
        (xe40, gate40, w1_40, w2_40, perm40, src40, slot40, inv40, offs40, 0, False),
    )


# =============================================================================
# 6. VideoGroupedMoE Fast Path, Checkpointing, inner_norm=False, A1_fg, & Unpatch (#1549 & #1555)
# =============================================================================


def test_p0_video_gmoe_fast_path_ckpt_inner_norm_prompt_blend_and_unpatch():
    """#1549 §1, §2a-d, §4 & #1555 item 4."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE, collect_moe_routing_stats

    # 1. Default V3 (fs_m=None) & A1 (fs_m=4, fs_selector="mean") MUST execute _run_fast_video_gmoe_forward!
    for fs_m in (None, 4):
        for in_norm in (True, False):
            torch.manual_seed(17)
            vm_ref = VideoGroupedMoE(
                d_model=64, groups=4, experts_per_group=8, top_k=2, expert_ffn=32, shared_ffn=32,
                frame_subset_m=fs_m, inner_norm=in_norm, norm_affine=in_norm,
            )
            # Also test non-zero shared bias preservation (#1549 §2d)!
            sh1 = vm_ref.shared.fc1 if hasattr(vm_ref.shared, "fc1") else vm_ref.shared.w1
            sh2 = vm_ref.shared.fc2 if hasattr(vm_ref.shared, "fc2") else vm_ref.shared.w2
            sh1.bias = nn.Parameter(torch.randn(32) * 0.1)
            sh2.bias = nn.Parameter(torch.randn(64) * 0.1)
            vm_fast = copy.deepcopy(vm_ref)
            accelerate_gmoe_model(vm_fast, FastGMoEConfig(allow_tf32_router=False))
            xv = torch.randn(2, 2 + 2 * 6, 64, requires_grad=True)
            xv2 = xv.detach().clone().requires_grad_(True)
            yr = vm_ref(xv, num_frames=2, num_prefix=2)
            yf = vm_fast(xv2, num_frames=2, num_prefix=2)
            assert getattr(vm_fast, "_gmoe_fast_calls", 0) == 1, f"Fast path bypassed on fs_m={fs_m}, inner_norm={in_norm}!"
            torch.testing.assert_close(yf, yr, rtol=1e-4, atol=1e-4)
            (yr.sum() + vm_ref.aux_loss).backward()
            (yf.sum() + vm_fast.aux_loss).backward()
            torch.testing.assert_close(xv2.grad, xv.grad, rtol=1e-4, atol=1e-4)
            # Runner telemetry check (#1555 item 4): wrap in holder.blocks[0].mlp matching CorrGDN2 structure!
            holder = nn.Module()
            blk_h = nn.Module()
            blk_h.mlp = vm_fast
            holder.blocks = nn.ModuleList([blk_h])
            stats = collect_moe_routing_stats(holder)
            assert stats["num_moe_layers"] == 1 and stats["mean_zrms"] is not None
            assert stats["mean_pmax"] is not None and stats["mean_router_entropy"] is not None
            if fs_m is not None:
                assert vm_fast.last_subset_miss_rate is not None
                assert vm_fast.last_token_subset_miss is not None and vm_fast.last_token_subset_miss.shape == (2, 2, 6)
                assert vm_fast.last_subset_churn is not None
            else:
                assert vm_fast.last_frame_counts is None and vm_fast.last_subset_miss_rate is None

    # 2. A1_fg (fs_selector="prompt_blend" + set_prompt_cue AND fg_weights) executes fast path & matches stock!
    import inspect

    v_init_params = inspect.signature(VideoGroupedMoE.__init__).parameters
    torch.manual_seed(29)
    cue = torch.rand(2, 2, 6)
    xv_fg = torch.randn(2, 2 + 2 * 6, 64)
    if "fs_selector" in v_init_params:
        vm_fg_ref = VideoGroupedMoE(
            d_model=64, groups=4, experts_per_group=8, top_k=2, expert_ffn=32, shared_ffn=32,
            frame_subset_m=4, fs_selector="prompt_blend",
        )
        vm_fg_fast = copy.deepcopy(vm_fg_ref)
        accelerate_gmoe_model(vm_fg_fast, FastGMoEConfig(allow_tf32_router=False))
        vm_fg_ref.set_prompt_cue(cue)
        vm_fg_fast.set_prompt_cue(cue)
        torch.testing.assert_close(
            vm_fg_fast(xv_fg, num_frames=2, num_prefix=2),
            vm_fg_ref(xv_fg, num_frames=2, num_prefix=2),
            rtol=1e-4, atol=1e-4,
        )
    else:
        vm_fg_fast = VideoGroupedMoE(
            d_model=64, groups=4, experts_per_group=8, top_k=2, expert_ffn=32, shared_ffn=32, frame_subset_m=4,
        )
        vm_fg_fast.fs_selector = "prompt_blend"  # type: ignore[attr-defined]
        vm_fg_fast._ctx_prompt_cue = cue  # type: ignore[attr-defined]
        accelerate_gmoe_model(vm_fg_fast, FastGMoEConfig(allow_tf32_router=False))
        y_fg_cue = vm_fg_fast(xv_fg, num_frames=2, num_prefix=2)
        vm_fg_fast._ctx_prompt_cue = None  # type: ignore[attr-defined]
        y_fg_kw = vm_fg_fast(xv_fg, num_frames=2, num_prefix=2, fg_weights=cue)
        torch.testing.assert_close(y_fg_kw, y_fg_cue, rtol=1e-4, atol=1e-4)
    assert vm_fg_fast._gmoe_fast_calls >= 1

    # 3. Activation checkpointing (#1549 §2a): non-reentrant replays cleared set_frame_context; reentrant raises RuntimeError!
    vm_ck_ref = VideoGroupedMoE(
        d_model=64, groups=4, experts_per_group=8, top_k=2, expert_ffn=32, shared_ffn=32,
        frame_subset_m=4, aux_coef_base=1e-2,
    )
    vm_ck_fast = copy.deepcopy(vm_ck_ref)
    accelerate_gmoe_model(vm_ck_fast, FastGMoEConfig(allow_tf32_router=False))
    x_ck1 = torch.randn(2, 2 + 2 * 6, 64, requires_grad=True)
    x_ck2 = x_ck1.detach().clone().requires_grad_(True)
    vm_ck_ref.set_frame_context(num_frames=2, num_prefix=2)
    vm_ck_fast.set_frame_context(num_frames=2, num_prefix=2)
    if hasattr(vm_ck_ref, "_ckpt_ctx_cache"):
        y_ck1 = checkpoint(vm_ck_ref, x_ck1, use_reentrant=False)
        vm_ck_ref.set_frame_context(num_frames=None, num_prefix=0)
    else:
        y_ck1 = checkpoint(lambda z: vm_ck_ref(z, num_frames=2, num_prefix=2), x_ck1, use_reentrant=False)
    y_ck2 = checkpoint(vm_ck_fast, x_ck2, use_reentrant=False)
    # Clear frame context BEFORE backward on vm_ck_fast (just like VOSModel!)
    vm_ck_fast.set_frame_context(num_frames=None, num_prefix=0)
    (y_ck1.sum() + vm_ck_ref.aux_loss).backward()
    (y_ck2.sum() + vm_ck_fast.aux_loss).backward()
    torch.testing.assert_close(x_ck2.grad, x_ck1.grad, rtol=1e-4, atol=1e-4)

    with pytest.raises(RuntimeError):
        _ = checkpoint(vm_ck_fast, x_ck2.detach().requires_grad_(True), use_reentrant=True)

    # 4. Clean unpatch (#1549 §4): cleans _gmoe_counts_buf/_gmoe_fast_qcache & preserves outer forward wrapper!
    assert hasattr(vm_ck_fast, "_gmoe_counts_buf")
    outer_called = {"n": 0}
    prev_fwd = vm_ck_fast.forward

    def _outer_wrap(*a, **kw):
        outer_called["n"] += 1
        return prev_fwd(*a, **kw)

    vm_ck_fast.forward = _outer_wrap  # type: ignore[method-assign]
    assert restore_gmoe_model(vm_ck_fast) == 1
    assert not hasattr(vm_ck_fast, "_gmoe_counts_buf")
    _ = vm_ck_fast(torch.randn(2, 12, 64), num_frames=2, num_prefix=0)
    assert outer_called["n"] == 1, "restore_gmoe_model clobbered outer forward wrapper!"


# =============================================================================
# 7. Roofline, Compile Key Hygiene, & Multi-Rank DDP/ZeRO-1/GP Parity (CPU)
# =============================================================================


def test_roofline_compile_keys_and_ddp_gp_packed_counts_parity_cpu():
    # Roofline exact math.ceil & L2 BF16/NVFP4 residency (#1545 :322, :335, :351)
    p_a1 = compute_gmoe_roofline_schedule(
        workload="A1_GMoE_FS", tokens_per_step=1028, groups=4, experts_per_group=256,
        top_k=12, d_sub=256, expert_ffn=256, n_moe_layers=7, act="relu2", frame_subset_m=32,
    )
    assert not p_a1.fits_gb300_l2_bf16  # 308 MiB > 115.5 MiB across 7 layers!
    assert p_a1.fits_gb300_l2_nvfp4 and p_a1.unique_expert_weights_nvfp4_mib < 95.0
    p_frac = compute_gmoe_roofline_schedule(
        workload="frac_ceil", tokens_per_step=321, groups=1, experts_per_group=5,
        top_k=1, d_sub=64, expert_ffn=64, n_moe_layers=1,
    )
    # avg_rows = 321 / 5 = 64.2 -> math.ceil(64.2 / 64) == 2 tiles -> eff = 64.2 / 128 < 0.6!
    assert p_frac.tcgen05_m_tile_efficiency == pytest.approx(64.2 / 128.0)

    # compile_backbone_regional MUST NOT add _orig_mod. to state_dict() keys (#1545 :261)!
    cfg = ModelConfig(
        vocab_size=64, d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=16, seq_len=16,
        dense_ffn=64, first_moe_layer=0, moe="gmoe", groups=4, num_experts=8, top_k=2, expert_ffn=16, shared_ffn=16,
    )
    m_rc = GPT(cfg)
    keys_before = list(m_rc.state_dict().keys())
    n_comp = compile_backbone_regional(m_rc, mode="default")
    assert n_comp > 0
    assert list(m_rc.state_dict().keys()) == keys_before
    assert all("_orig_mod" not in k for k in m_rc.state_dict().keys())

    frames = torch.randn(2, 3, 10, 16)
    packed, meta = pack_video_frames_for_tcgen05(frames, pad_to_multiple=64)
    assert packed.shape[0] % 64 == 0 and meta["orig_rows"] == 60 and meta["pad_rows"] == 4

    # PackedCountsAllReducer bit-exact parity + zero-fill when a layer has last_counts=None (#1545 :84)
    pg_sim = SimulatedProcessGroup(4)
    layer_counts_per_rank = [
        [torch.randint(0, 50, (4, 16), dtype=torch.int64) for _ in range(4)]
        for _ in range(4)
    ]
    expected_sums = [sum(layer_counts_per_rank[r][l] for r in range(4)) for l in range(4)]

    def _run_packed(rank, pg):
        layers = [GroupedMoE(32, 4, 16, 2, 16, shared_ffn=0) for _ in range(5)]
        red = PackedCountsAllReducer(layers, process_group=pg)
        # Populate buffer with non-zero counts on step 1, then set layer 4's last_counts = None on rank 0!
        for l in range(4):
            layers[l].last_counts = layer_counts_per_rank[rank][l].clone()
        layers[4].last_counts = torch.full((4, 16), 10, dtype=torch.int64)
        red.launch_async()
        red.wait_and_unpack()
        for l in range(4):
            layers[l].last_counts = layer_counts_per_rank[rank][l].clone()
        layers[4].last_counts = None if rank == 0 else torch.ones((4, 16), dtype=torch.int64)
        red.launch_async()
        red.wait_and_unpack()
        return [m.last_counts.clone() for m in layers]

    rank_outs = pg_sim.run_all_ranks(_run_packed)
    for r in range(4):
        for l in range(4):
            assert torch.equal(rank_outs[r][l], expected_sums[l])
        # Layer 4 had None (0) on rank 0 and 1 on ranks 1..3 -> exact sum is 3!
        assert torch.all(rank_outs[r][4] == 3)

    # AsyncExpertCommOverlap + no_sync() accum=2 + single-rank reference parity (#1545 :745)
    w_init = torch.randn(16, 4, 4, dtype=torch.float32)
    grads_r = [torch.randn(16, 4, 4, dtype=torch.float32) for _ in range(4)]
    p_single = nn.Parameter(w_init.clone())
    opt_single = FusedExpertAdamW([p_single], lr=1e-2, weight_decay=0.1)
    g_avg = sum(g.to(torch.bfloat16).float() for g in grads_r) / 4.0
    p_single.grad = g_avg.to(torch.bfloat16).float()
    opt_single.step()

    def _run_zero1(rank, pg):
        p = nn.Parameter(w_init.clone())
        comm = AsyncExpertCommOverlap([p], rank=rank, world_size=4, process_group=pg, comm_dtype=torch.bfloat16)
        opt = FusedShardedExpertAdamW([p], rank=rank, world_size=4, process_group=pg, lr=1e-2, weight_decay=0.1)
        comm.attach_backward_hooks()
        with comm.no_sync():
            (p * (grads_r[rank] * 0.5)).sum().backward()
        (p * (grads_r[rank] * 0.5)).sum().backward()
        comm.finish_reduce_scatters()
        opt.step()
        e0, e1 = expert_shard_range(16, rank, 4)
        master_before = opt.state[p]["master_param"].clone()
        comm.prefetch_weight_async(p, opt=opt)
        shadow = comm.wait_weight_prefetch(p)
        assert torch.equal(opt.state[p]["master_param"], master_before)
        comm.remove_hooks()
        return shadow.clone(), p.detach()[e0:e1].clone(), (e0, e1)

    z1_outs = pg_sim.run_all_ranks(_run_zero1)
    for r in range(4):
        assert torch.equal(z1_outs[r][0], z1_outs[0][0])
        e0, e1 = z1_outs[r][2]
        torch.testing.assert_close(z1_outs[r][1], p_single.detach()[e0:e1], rtol=2e-2, atol=2e-2)

    rep = model_8xb300_scaling(
        workload="T128_GMoE_G4", single_gpu_step_ms=100.0, single_gpu_opt_ms=7.0,
        n_moe_layers=12, tokens_per_rank=32768, groups=4, experts_per_group=256,
        d_sub=192, expert_ffn=192, top_k=8, act="swiglu",
    )
    assert rep.gp_vs_ep8_comm_reduction > 8.0


# =============================================================================
# 8. Live GB300 (sm_103) CUDA Tests: Parity, AutocastCUDA, CUDAGraph, 0 Syncs!
# =============================================================================


@requires_cuda
@pytest.mark.parametrize("norm_mode", ["global", "per_group", "none"])
@pytest.mark.parametrize("n_exp", [19, 64, 128, 256, 512])
def test_cuda_fused_router_parity_low_and_high_t_and_autocast(norm_mode, n_exp):
    torch.manual_seed(0)
    # Test BOTH T <= 128 (low-batch fused zero-logits-HBM kernel!) AND T > 128 (cuBLASLt bmm path!)
    for t in (19, 131):
        g, d_sub, k = 4, 64, 4
        d = g * d_sub
        big = torch.randn(t, d + 32, device="cuda", dtype=torch.bfloat16)
        z_pre = big[:, :d].detach().requires_grad_(True)
        nw = torch.randn(d, device="cuda", dtype=torch.float32, requires_grad=True) if norm_mode != "none" else None
        rw = (torch.randn(g, n_exp, d_sub, device="cuda", dtype=torch.float32) * 0.05).detach().requires_grad_(True)
        rb = torch.randn(g, n_exp, device="cuda", dtype=torch.float32) * 0.01

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fused_rmsnorm_grouped_router(
                z_pre, rw, k, norm_w=nw, route_bias=rb, norm_mode=norm_mode,
                aux_coef_base=0.01, allow_tf32=False,
            )
        assert torch.backends.cuda.matmul.allow_tf32 == prev_tf32
        assert out["gate"].dtype == torch.float32 and out["lse"].dtype == torch.float32

        z_ref = z_pre.detach().clone().requires_grad_(True)
        nw_ref = nw.detach().clone().requires_grad_(True) if nw is not None else None
        rw_ref = rw.detach().clone().requires_grad_(True)
        rz, ridx, rgate, rlse, _rpm, rcnt, raux = _ref_gmoe_prologue(
            z_ref, nw_ref, rw_ref, rb, math.sqrt(g), 1e-6, norm_mode, k, False, 0.01,
        )
        torch.testing.assert_close(out["z_out"], rz, rtol=1e-2, atol=1e-2)
        assert torch.equal(out["flat_idx"], ridx)
        torch.testing.assert_close(out["gate"], rgate, rtol=1e-3, atol=1e-4)
        assert torch.equal(out["counts"], rcnt)

        gz = torch.randn_like(out["z_out"])
        gg = torch.randn_like(out["gate"])
        (out["z_out"] * gz).sum().add((out["gate"] * gg).sum()).add(out["aux_loss"]).backward()
        (rz * gz).sum().add((rgate * gg).sum()).add(raux).backward()
        torch.testing.assert_close(z_pre.grad, z_ref.grad, rtol=2e-2, atol=2e-2)
        if nw is not None and nw_ref is not None:
            torch.testing.assert_close(nw.grad, nw_ref.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(rw.grad, rw_ref.grad, rtol=2e-2, atol=2e-2)

    # FP32 z_pre under BF16 autocast MUST NOT downcast z_pre before router (#1545 :1429)!
    z_fp32 = torch.randn(8, 256, device="cuda", dtype=torch.float32)
    rw_fp32 = torch.randn(4, 16, 64, device="cuda", dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        r_ac = fused_rmsnorm_grouped_router(z_fp32, rw_fp32, 2, allow_tf32=False)
    r_noac = fused_rmsnorm_grouped_router(z_fp32, rw_fp32, 2, allow_tf32=False)
    assert torch.equal(r_ac["flat_idx"], r_noac["flat_idx"])
    torch.testing.assert_close(r_ac["gate"], r_noac["gate"], rtol=1e-6, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("act", ["swiglu", "relu2"])
def test_cuda_fast_expert_ops_parity_sentinels_fp32_infer_and_broadcast_epilogue(act):
    from moe_bench.kernels import fused_router_sort as frs
    from moe_bench.kernels.expert_ops import expert_ffn

    torch.manual_seed(3)
    s, k, e, d, f = 256, 8, 64, 192, 192
    x = torch.randn(s, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.randint(0, e, (s, k), device="cuda", dtype=torch.int32)
    gate = torch.rand(s, k, device="cuda", dtype=torch.float32, requires_grad=True)
    w1 = (torch.randn(e, (2 if act == "swiglu" else 1) * f, d, device="cuda", dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)
    w2 = (torch.randn(e, d, f, device="cuda", dtype=torch.bfloat16) * 0.05).detach().requires_grad_(True)

    idx_e = idx.clone()
    idx_e[:8, 0] = e
    gate_e = gate.detach().clone()
    gate_e[8:16, 1] = 0.0
    gate_e.requires_grad_(True)

    y_fast = fast_expert_ffn(x, idx_e, gate_e, w1, w2, act=act)
    x_r = x.detach().clone().requires_grad_(True)
    g_r = gate_e.detach().clone().requires_grad_(True)
    w1_r = w1.detach().clone().requires_grad_(True)
    w2_r = w2.detach().clone().requires_grad_(True)
    y_ref = expert_ffn(x_r, idx_e, g_r, w1_r, w2_r, act)
    torch.testing.assert_close(y_fast, y_ref, rtol=2e-2, atol=2e-2)

    dy = torch.randn_like(y_fast)
    y_fast.backward(dy)
    y_ref.backward(dy)
    torch.testing.assert_close(x.grad, x_r.grad, rtol=3e-2, atol=3e-2)
    # fast_expert_ffn rounds BOTH activation a_rnd AND FC2 output o_bf16 to BF16 (#1545 :216, #1813 #3b),
    # whereas peer expert_ffn uses unrounded FP32 intermediates (up to ~1 BF16 ULP * sum difference on relu^2):
    torch.testing.assert_close(gate_e.grad, g_r.grad, rtol=5e-2, atol=0.10)
    torch.testing.assert_close(w1.grad, w1_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(w2.grad, w2_r.grad, rtol=5e-2, atol=0.10)
    # Verify < 0.5% relative L2 error against full FP32 reference across all 2.36M elements:
    x_f32 = x.detach().float().requires_grad_(True)
    g_f32 = gate_e.detach().float().requires_grad_(True)
    w1_f32 = w1.detach().float().requires_grad_(True)
    w2_f32 = w2.detach().float().requires_grad_(True)
    y_f32 = fast_expert_ffn(x_f32, idx_e, g_f32, w1_f32, w2_f32, act=act)
    y_f32.backward(dy.float())
    rel_l2 = float((w2.grad.float() - w2_f32.grad).norm() / w2_f32.grad.norm().clamp_min(1e-12))
    assert rel_l2 < 5e-3, f"w2.grad relative L2 error {rel_l2:.6f} >= 5e-3"

    # CUDA fast_combine: inv == -1 & 0 * Inf -> exact 0.0 (#1545 :399)!
    o_inf = torch.full((4, 64), float("inf"), device="cuda", dtype=torch.bfloat16)
    inv_neg = torch.tensor([[0, -1], [-1, 1]], device="cuda", dtype=torch.int32)
    gate_z = torch.zeros((2, 2), device="cuda", dtype=torch.float32)
    y_cb = fast_combine(o_inf, inv_neg, gate_z, 2, 2, torch.bfloat16)
    assert not torch.isnan(y_cb).any() and torch.all(y_cb == 0)

    # CUDA fast_expert_infer_fwd: FP32 inputs NOT downcast to BF16 (#1545 :1232), and invalid IDs -> 0.0!
    x_fp = torch.randn(16, 64, device="cuda", dtype=torch.float32)
    w1_fp = torch.randn(8, 128 if act == "swiglu" else 64, 64, device="cuda", dtype=torch.float32)
    w2_fp = torch.randn(8, 64, 64, device="cuda", dtype=torch.float32)
    idx_fp = torch.randint(0, 8, (16, 2), device="cuda", dtype=torch.int32)
    gate_fp = torch.rand(16, 2, device="cuda", dtype=torch.float32)
    y_fp_inf = fast_expert_infer_fwd(x_fp, idx_fp, gate_fp, w1_fp, w2_fp, act=act)
    y_fp_ref = expert_ffn(x_fp, idx_fp, gate_fp, w1_fp, w2_fp, act)
    torch.testing.assert_close(y_fp_inf, y_fp_ref, rtol=1e-4, atol=1e-4)

    bad_cuda_idx = torch.tensor([[-2, 8], [99, -1]], device="cuda", dtype=torch.int32)
    y_bad_cu = fast_expert_infer_fwd(
        torch.ones(2, 64, device="cuda", dtype=torch.bfloat16), bad_cuda_idx,
        torch.ones(2, 2, device="cuda"), w1_fp.bfloat16(), w2_fp.bfloat16(), act=act, prefer_gluon_decode=False,
    )
    assert torch.all(y_bad_cu == 0)

    # CUDA Dual-K epilogue broadcast residual [1, 64], [8, 1], & scalar () (#1545 P0 #2)!
    yr_cu = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
    sa_cu = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
    wm_cu = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    ws_cu = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
    for r_sh in ((1, 64), (8, 1), ()):
        res_cu = torch.randn(r_sh, device="cuda", dtype=torch.bfloat16)
        y_ep = fused_merge_shared_fc2(yr_cu, sa_cu, wm_cu, ws_cu, res_cu)
        y_ep_exact = (F.linear(yr_cu.float(), wm_cu.float()) + F.linear(sa_cu.float(), ws_cu.float()) + res_cu.float()).bfloat16()
        torch.testing.assert_close(y_ep, y_ep_exact, rtol=1e-2, atol=2e-2)

    # Zero-copy GMoE-FS compact inference parity
    T, G, N, M, kv = 128, 4, 64, 16, 4
    xv = torch.randn(T * G, d, device="cuda", dtype=torch.bfloat16)
    w1v = torch.randn(G * N, (2 if act == "swiglu" else 1) * f, d, device="cuda", dtype=torch.bfloat16) * 0.05
    w2v = torch.randn(G * N, d, f, device="cuda", dtype=torch.bfloat16) * 0.05
    logits = torch.randn(1, T, G, N, device="cuda", dtype=torch.float32)
    rr = frs.fused_gmoe_fs_route(logits, M, kv, compute_sort=True, sort_compact=True)
    with torch.no_grad():
        y_zc = fast_expert_infer_fwd(
            xv, None, rr["gate"], w1v, w2v, act=act,
            route=rr, active_experts=rr["active_experts"], experts_per_group=N, prefer_gluon_decode=False,
        )
        w1a = frs.gather_active_expert_weights(w1v, rr["active_experts"], N)
        w2a = frs.gather_active_expert_weights(w2v, rr["active_experts"], N)
        y_gath = expert_ffn(xv, rr["compact_idx"], rr["gate"], w1a, w2a, act)
    torch.testing.assert_close(y_zc, y_gath, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_cuda_cudagraph_step0_restore_regional_bwd_and_optimizer_nan_resume():
    """#1545 P0 #1, P1 CUDAGraph & Optimizer on live GB300, 0 host syncs!"""
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=256, d_model=128, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=64, seq_len=64,
        dense_ffn=256, first_moe_layer=0, moe="gmoe", groups=4, num_experts=16, top_k=2, expert_ffn=64, shared_ffn=64,
        bias_rate=1e-3, bias_mode="prop",
    )
    model_cg = GPT(cfg).cuda()
    model_eager = copy.deepcopy(model_cg).cuda()
    accelerate_gmoe_model(model_cg, FastGMoEConfig(use_horiz_proj=True, use_horiz_merge=False, use_bf16_shadows=True))
    accelerate_gmoe_model(model_eager, FastGMoEConfig(use_horiz_proj=True, use_horiz_merge=False, use_bf16_shadows=True))

    opt_cg = FusedExpertAdamW(
        [{"params": list(model_cg.parameters()), "weight_decay": 0.1}],
        lr=1e-3, max_grad_norm=1.0, bf16_weight_shadows=True, zero_grad_in_step=True,
    )
    opt_eager = FusedExpertAdamW(
        [{"params": list(model_eager.parameters()), "weight_decay": 0.1}],
        lr=1e-3, max_grad_norm=1.0, bf16_weight_shadows=True, zero_grad_in_step=True,
    )
    x = torch.randint(0, 256, (4, 64), device="cuda")
    y = torch.randint(0, 256, (4, 64), device="cuda")

    w_init = model_cg.blocks[0].ffn.experts.w1.detach().clone()
    b_init = model_cg.blocks[0].ffn.route_bias.detach().clone()
    train_graph = StaticGMoETrainGraph(model_cg, opt_cg, x, y, use_bf16_autocast=True, warmup=3)
    # Verify __init__ warmup restored exact Step-0 state (#1545 :192)!
    assert torch.equal(model_cg.blocks[0].ffn.experts.w1, w_init)
    assert torch.equal(model_cg.blocks[0].ffn.route_bias, b_init)

    # Eager Step 1 from identical initial state
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, loss_e1 = model_eager(x, y)
        (loss_e1 + model_eager.aux_loss()).backward()
    opt_eager.step()
    FusedBiasUpdate(model_eager.moe_layers()).step()

    # Graph Step 1 & Step 2 with 0 host syncs & non-aliasing loss scalars (#1545 :909)!
    v_before = model_cg.blocks[0].ffn.experts.w1._version
    torch.cuda.set_sync_debug_mode("error")
    try:
        loss1 = train_graph.step(x, y)
        loss2 = train_graph.step(x, y)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert loss1.data_ptr() != loss2.data_ptr()
    torch.testing.assert_close(loss1, loss_e1.detach(), rtol=1e-3, atol=1e-3)
    assert model_cg.blocks[0].ffn.experts.w1._version == v_before + 2
    with pytest.raises(ValueError):
        train_graph.set_lrs([1e-3, 2e-3])  # strict=True length mismatch!

    # RegionalGMoECUDAGraph WITH autograd backward (#1545 :134) + shape check (#1549 §4)!
    reg_mod = GroupedMoE(128, 4, 16, 2, 64, shared_ffn=64).cuda().train()
    reg_ref = copy.deepcopy(reg_mod).cuda().train()
    accelerate_gmoe_model(reg_mod, FastGMoEConfig(use_bf16_shadows=False))
    accelerate_gmoe_model(reg_ref, FastGMoEConfig(use_bf16_shadows=False))
    xr_ex = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reg_g = RegionalGMoECUDAGraph(reg_mod, xr_ex, use_bf16_autocast=True, warmup=2, allow_backward=True)
    with pytest.raises(ValueError):
        _ = reg_g(torch.randn(1, 128, device="cuda", dtype=torch.bfloat16))
    xr_in = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xr_in_ref = xr_in.detach().clone().requires_grad_(True)
    y_rg = reg_g(xr_in)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_rf = reg_ref(xr_in_ref)
    torch.testing.assert_close(y_rg, y_rf, rtol=1e-2, atol=1e-2)
    dy_r = torch.randn_like(y_rg)
    (y_rg * dy_r).sum().add(reg_mod.aux_loss).backward()
    (y_rf * dy_r).sum().add(reg_ref.aux_loss).backward()
    torch.testing.assert_close(xr_in.grad, xr_in_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(reg_mod.experts.w1.grad, reg_ref.experts.w1.grad, rtol=2e-2, atol=2e-2)

    # CUDA BF16 optimizer resume + default NaN skip + per-param step clock (#1545 P0 #1 & P1)!
    p_bf_cu = nn.Parameter(torch.ones(16, 16, device="cuda", dtype=torch.bfloat16))
    opt_cu = FusedExpertAdamW([p_bf_cu], lr=1e-2)  # default max_grad_norm=0.0!
    p_bf_cu.grad = torch.full_like(p_bf_cu, float("nan"))
    opt_cu.step()
    assert torch.all(p_bf_cu == 1.0), "CUDA default FusedExpertAdamW corrupted BF16 param on NaN grad!"
    p_bf_cu.grad = torch.full_like(p_bf_cu, 0.1)
    opt_cu.step()
    opt_cu.state[p_bf_cu]["master_param"].fill_(0.99967)
    sd_cu = copy.deepcopy(opt_cu.state_dict())
    p_bf_cu2 = nn.Parameter(torch.ones(16, 16, device="cuda", dtype=torch.bfloat16))
    opt_cu2 = FusedExpertAdamW([p_bf_cu2], lr=1e-2)
    opt_cu2.load_state_dict(sd_cu)
    assert opt_cu2.state[p_bf_cu2]["master_param"].dtype == torch.float32
    assert torch.allclose(opt_cu2.state[p_bf_cu2]["master_param"], torch.full((256,), 0.99967, device="cuda"), atol=1e-7)
    p_bf_cu2.grad = torch.full_like(p_bf_cu2, 0.1)
    opt_cu2.step()
    assert torch.isfinite(p_bf_cu2).all()

    # Inference static CUDAGraph
    model_cg.eval()
    x_inf = torch.randint(0, 256, (1, 16), device="cuda")
    ref_inf = model_cg(x_inf)
    ref_inf_t = ref_inf[0] if isinstance(ref_inf, tuple) else ref_inf
    infer_graph = StaticGMoEInferGraph(
        lambda inp: (lambda r: r[0] if isinstance(r, tuple) else r)(model_cg(inp)), x_inf, warmup=2,
    )
    torch.cuda.set_sync_debug_mode("error")
    try:
        out_inf = infer_graph.run(x_inf)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert out_inf.shape == ref_inf_t.shape == (1, 16, 256) and torch.isfinite(out_inf).all()
    torch.testing.assert_close(out_inf, ref_inf_t, rtol=1e-4, atol=1e-4)


def test_zloss_and_pending_counts_no_grad_parity():
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE

    torch.manual_seed(77)
    m_ref = GroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, aux_coef_base=1e-2)
    had_g_zloss = hasattr(m_ref, "zloss_coef")
    if had_g_zloss:
        m_ref.zloss_coef = 5e-3
    m_fast = copy.deepcopy(m_ref)
    accelerate_gmoe_model(m_fast, FastGMoEConfig())
    x = torch.randn(3, 5, 64, requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    y_ref = m_ref(x)
    y_fast = m_fast(x2)
    torch.testing.assert_close(y_fast, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(m_fast.aux_loss, m_ref.aux_loss, rtol=1e-5, atol=1e-5)
    if not had_g_zloss:
        m_fast.zloss_coef = 5e-3  # type: ignore[attr-defined]
        _ = m_fast(x2.detach().clone().requires_grad_(True))
        assert float(m_fast.aux_loss.detach()) > float(m_ref.aux_loss.detach())
    # Eval with bias_rate=0 must STILL update last_counts (#1545 :198)!
    m_fast.eval()
    with torch.no_grad():
        _ = m_fast(torch.randn(2, 3, 64))
    assert m_fast.last_counts is not None and int(m_fast.last_counts.sum().item()) == 2 * 3 * 4 * 2

    import inspect

    has_rzl = "router_zloss" in inspect.signature(VideoGroupedMoE.__init__).parameters
    for fs_m in (None, 4):
        v_kw = {"router_zloss": 5e-3} if has_rzl else {}
        v_ref = VideoGroupedMoE(
            d_model=64, groups=4, experts_per_group=8, top_k=2,
            expert_ffn=32, shared_ffn=32, frame_subset_m=fs_m,
            aux_coef_base=1e-2, **v_kw,
        )
        v_fast = copy.deepcopy(v_ref)
        accelerate_gmoe_model(v_fast, FastGMoEConfig())
        xv = torch.randn(2, 2 + 2 * 4, 64, requires_grad=True)
        xv2 = xv.detach().clone().requires_grad_(True)
        with torch.no_grad():
            _ = v_fast(xv2, num_frames=2, num_prefix=2)
        assert v_fast._pending_counts is None
        yv_r = v_ref(xv, num_frames=2, num_prefix=2)
        yv_f = v_fast(xv2, num_frames=2, num_prefix=2)
        assert getattr(v_fast, "_gmoe_fast_calls", 0) >= 2
        torch.testing.assert_close(yv_f, yv_r, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(v_fast.aux_loss, v_ref.aux_loss, rtol=1e-5, atol=1e-5)
        if not has_rzl:
            v_fast.router_zloss = 5e-3  # type: ignore[attr-defined]
            _ = v_fast(xv2.detach().clone().requires_grad_(True), num_frames=2, num_prefix=2)
            assert float(v_fast.aux_loss.detach()) > float(v_ref.aux_loss.detach())
            v_fast._pending_counts = v_ref._pending_counts.clone()
        assert v_fast._pending_counts is not None and torch.equal(v_fast._pending_counts, v_ref._pending_counts)
        if fs_m is not None:
            assert torch.equal(v_fast.last_eligible_counts, v_ref.last_eligible_counts)


def test_all_custom_ops_opcheck_and_deepcopy_cpu():
    """Verify 5/5 custom_ops pass torch.library.opcheck (incl. T=0, T=1, strided) + fullgraph torch.compile."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE
    from gmoe_fast import fast_expert_ops as feo
    from gmoe_fast import fused_epilogue as fe
    from gmoe_fast import fused_router_prologue as frp

    torch.manual_seed(11)
    z = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    nw = torch.randn(16, dtype=torch.float64, requires_grad=True)
    rw = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    rb = torch.randn(2, 4, dtype=torch.float64)
    torch.library.opcheck(
        frp._fused_rmsnorm_grouped_router_fwd_op,
        (z, nw, True, rw, rb, True, math.sqrt(2.0), 1e-6, 1, 2, True, True, False, False),
    )

    h = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    torch.library.opcheck(fe._fused_shared_act_fwd_op, (h, 0))

    for t_op in (0, 1, 4):
        yr = torch.randn(t_op, 16, dtype=torch.float64)[:, :8].detach().requires_grad_(True)
        sa = torch.randn(t_op, 12, dtype=torch.float64)[:, :6].detach().requires_grad_(True)
        wm = torch.randn(8, 8, dtype=torch.float64, requires_grad=True)
        ws = torch.randn(8, 6, dtype=torch.float64, requires_grad=True)
        torch.library.opcheck(fe._fused_merge_shared_fc2_fwd_op, (yr, sa, wm, ws, yr.new_empty(0, 8), False))

    xe = torch.randn(8, 16, dtype=torch.float64, requires_grad=True)
    idx = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2], [2, 0], [3, 1]], dtype=torch.int32)
    gate = torch.rand(8, 2, dtype=torch.float64, requires_grad=True)
    w1 = torch.randn(4, 32, 16, dtype=torch.float64, requires_grad=True)
    w2 = torch.randn(4, 16, 16, dtype=torch.float64, requires_grad=True)
    torch.library.opcheck(feo._fast_expert_ffn_fwd_op, (xe, idx, gate, w1, w2, 0, False))

    perm = torch.argsort(idx.reshape(-1), stable=True)
    src = (perm // 2).to(torch.int32)
    slot = (perm % 2).to(torch.int32)
    inv = torch.empty_like(perm, dtype=torch.int32)
    inv[perm] = torch.arange(16, dtype=torch.int32)
    offs = torch.tensor([4, 8, 12, 16], dtype=torch.int32)
    torch.library.opcheck(feo._fast_expert_ffn_presorted_fwd_op, (xe, gate, w1, w2, perm, src, slot, inv, offs, 0, False))
    if hasattr(feo, "_fast_expert_infer_alias_fwd_op"):
        am_op = torch.arange(4, dtype=torch.int32)
        torch.library.opcheck(
            feo._fast_expert_infer_alias_fwd_op,
            (xe.detach(), idx, idx, True, idx, False, am_op, 4, gate.detach(), w1.detach(), w2.detach(), 0, False),
        )

    import gmoe_fast.fast_gmoe_module as fgm

    torch.manual_seed(101)
    zv_op = torch.randn(6, 16, dtype=torch.float64, requires_grad=True)
    nw_op = torch.randn(16, dtype=torch.float64, requires_grad=True)
    rw_op = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    tb_op = torch.zeros(2, 5, dtype=torch.float64)
    fb_op = torch.zeros(2, 5, dtype=torch.float64)
    fg_op = torch.empty(0, dtype=torch.float64)
    q_op = torch.zeros(1, 2, 2, dtype=torch.float32)
    vfm_op = torch.tensor([[True, False]])
    torch.library.opcheck(
        fgm._video_compiled_resolve_ctx_op,
        (zv_op.detach(), q_op, True, vfm_op, True, fg_op, False, 0, 3, 1, 6, 0, True, 2, 2, False, 0, False, 0, True, 1),
    )
    # Non-aliasing edge case (#1813 #1c): R=0, N_frame=1 where cue_use & vfm have exact output numel!
    zv_r0_op = torch.randn(2, 16, dtype=torch.float64, requires_grad=True)
    q_r0_op = torch.ones(2, 1, 1, dtype=torch.float32)
    vfm_r0_op = torch.tensor([[True], [False]], dtype=torch.bool)
    torch.library.opcheck(
        fgm._video_compiled_resolve_ctx_op,
        (zv_r0_op.detach(), q_r0_op, True, vfm_r0_op, True, q_r0_op, True, 0, 3, 2, 1, 0, True, 1, 0, False, 0, False, 0, True, 2, 0),
    )
    tv_op, cue_op, cg_op = fgm._video_compiled_resolve_ctx_op(
        zv_op.detach(), q_op, True, vfm_op, True, fg_op, False, 0, 3, 1, 6, 0, True, 2, 2, False, 0, False, 0, True, 1,
    )
    torch.library.opcheck(fgm._video_compiled_mask_in_op, (zv_op, tv_op))
    zv_strided_op = torch.randn(16, 6, dtype=torch.float64).t().detach().requires_grad_(True)
    torch.library.opcheck(fgm._video_compiled_mask_in_op, (zv_strided_op, tv_op))
    torch.library.opcheck(
        fgm._hop_publish_state_op,
        (torch.tensor(0.1, dtype=torch.float32), torch.empty(0, dtype=torch.float32), False, torch.zeros((2, 5), dtype=torch.int64), True, 0, 0, True, True, False, 1),
    )
    empty_tv = torch.empty(0, dtype=torch.bool)
    empty_cue = torch.empty(0, dtype=torch.float32)
    empty_cg = torch.empty(0, dtype=torch.int64)
    for fs_m_op in (0, 3):
        torch.library.opcheck(
            fgm._video_compiled_router_fwd_op,
            (
                zv_op, nw_op, True, rw_op, tb_op, True, fb_op, fs_m_op > 0, fg_op, False,
                empty_tv, empty_cue, empty_cg,
                0, 1, 6, True, 2, True, 2,
                2, fs_m_op, False, math.sqrt(2.0), 1e-6, 1, True, 1e-2, 1e-3, 5, 0,
            ),
        )
        torch.library.opcheck(
            fgm._video_compiled_router_fwd_op,
            (
                zv_op, nw_op, True, rw_op, tb_op, True, fb_op, fs_m_op > 0, fg_op, False,
                tv_op, cue_op, cg_op,
                0, 1, 6, True, 2, True, 2,
                2, fs_m_op, True, math.sqrt(2.0), 1e-6, 1, True, 1e-2, 1e-3, 5, 0,
            ),
        )
    # Also opcheck _video_compiled_router_bwd_op on both unmasked (has_vfm=0) and masked (has_vfm=1)!
    z_out_op, fidx_op, gate_op, _aux_op, lse_op, cnt_op, ls_op, bgeom_op = fgm._video_compiled_router_fwd_op(
        zv_op, nw_op, True, rw_op, tb_op, True, fb_op, False, fg_op, False,
        tv_op, cue_op, cg_op,
        0, 1, 6, True, 2, True, 2,
        2, 0, False, math.sqrt(2.0), 1e-6, 1, True, 1e-2, 1e-3, 5, 0,
    )
    dz_b = torch.randn_like(z_out_op)
    dg_b = torch.randn_like(gate_op)
    da_b = torch.tensor(1.0, dtype=torch.float64)
    for vfm_flag in (0, 1):
        bg_flag = bgeom_op.clone()
        bg_flag[4] = vfm_flag
        torch.library.opcheck(
            fgm._video_compiled_router_bwd_op,
            (
                dz_b, True, dg_b, True, da_b, True,
                zv_op.detach(), nw_op.detach(), True, rw_op.detach(), fidx_op, gate_op.detach(),
                lse_op, cnt_op, ls_op, tv_op, bg_flag,
                math.sqrt(2.0), 1e-6, 1, True, 1e-2, 1e-3, 5, 0,
            ),
        )

    torch._dynamo.reset()
    mc_comp = GroupedMoE(64, 4, 8, 2, 16, shared_ffn=16)
    accelerate_gmoe_model(mc_comp, FastGMoEConfig(allow_tf32_router=False))
    fn_g = torch.compile(lambda inp: mc_comp(inp), fullgraph=True, backend="aot_eager")
    xg = torch.randn(2, 4, 64, requires_grad=True)
    yg = fn_g(xg)
    (yg.sum() + mc_comp.aux_loss).backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()

    import inspect

    v_comp_kw = {"router_zloss": 1e-3} if "router_zloss" in inspect.signature(VideoGroupedMoE.__init__).parameters else {}
    vm = VideoGroupedMoE(
        d_model=64, groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=16,
        frame_subset_m=4, aux_coef_base=1e-2, **v_comp_kw,
    )
    vm_ref_e = copy.deepcopy(vm)
    accelerate_gmoe_model(vm, FastGMoEConfig(allow_tf32_router=False))
    fn_v = torch.compile(lambda inp: vm(inp, num_frames=2, num_prefix=2), fullgraph=True, backend="aot_eager")
    xv = torch.randn(2, 10, 64, requires_grad=True)
    xv_r = xv.detach().clone().requires_grad_(True)
    yv = fn_v(xv)
    yv_r = vm_ref_e(xv_r, num_frames=2, num_prefix=2)
    torch.testing.assert_close(yv, yv_r, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(vm.aux_loss, vm_ref_e.aux_loss, rtol=1e-4, atol=1e-4)
    (yv.sum() + vm.aux_loss).backward()
    (yv_r.sum() + vm_ref_e.aux_loss).backward()
    torch.testing.assert_close(xv.grad, xv_r.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(vm.router_w.grad, vm_ref_e.router_w.grad, rtol=1e-4, atol=1e-4)
    assert getattr(vm, "_gmoe_fast_calls", 0) >= 1


@requires_cuda
def test_cuda_quant_cache_w4a8_cg_safety_and_gluon_experts_parity():
    """Verify ExpertWeightCache W4A8 inference (incl. CUDAGraph weight mutation safety #1545 :284) & 2-CTA Gluon experts."""
    torch.manual_seed(21)
    m = GroupedMoE(256, 4, 8, 2, 64, shared_ffn=64).cuda().eval()
    m_w4 = copy.deepcopy(m).cuda().eval()
    accelerate_gmoe_model(m_w4, FastGMoEConfig(infer_wfmt="w4a8"))
    x = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y_ref = m(x)
        y_w4 = m_w4(x)
    assert y_w4.shape == y_ref.shape and torch.isfinite(y_w4).all()
    assert (y_w4.float() - y_ref.float()).abs().mean().item() < 0.2

    # CUDAGraph capture with W4A8: mutating w1.data after capture MUST reflect in graph replay (#1545 :284)!
    g_w4 = StaticGMoEInferGraph(m_w4, x, use_bf16_autocast=True, warmup=2)
    y_before = g_w4.run(x).clone()
    with torch.no_grad():
        m_w4.experts.w1.zero_()
        m_w4.experts.w2.zero_()
    y_after = g_w4.run(x).clone()
    assert not torch.allclose(y_before, y_after), "W4A8 CUDAGraph replay read stale frozen quantized weights!"

    m_tr = GroupedMoE(256, 4, 8, 2, 64, shared_ffn=64).cuda().train()
    m_tr_f = copy.deepcopy(m_tr).cuda().train()
    accelerate_gmoe_model(m_tr_f, FastGMoEConfig(use_gluon_experts=True))
    xt = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xt2 = xt.detach().clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yr = m_tr(xt)
        yf = m_tr_f(xt2)
    torch.testing.assert_close(yf, yr, rtol=3e-2, atol=3e-2)
    (yr.float().sum() + m_tr.aux_loss).backward()
    (yf.float().sum() + m_tr_f.aux_loss).backward()
    torch.testing.assert_close(xt2.grad, xt.grad, rtol=3e-2, atol=3e-2)


@requires_cuda
def test_cuda_live_compiled_kernels_zero_spills_audit():
    """Verify every live-executed Triton kernel recorded during CUDA tests has 0 B spills & SMEM <= 99 KiB."""
    import triton

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas-blackwell")
    compiled = get_all_gmoe_fast_compiled_kernels()
    assert len(compiled) > 0, "Expected recorded live compiled kernels"
    for key, ck in compiled.items():
        smem = int(ck.metadata.shared)
        assert smem <= 99 * 1024, f"{key}: SMEM {smem} > 99 KiB"
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Live kernel {key} spilled {ck.n_spills} B under runtime ptxas -O3!"
        with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
            f.write(ck.asm["ptx"])
            p = f.name
        try:
            out = subprocess.run(
                [ptxas, "--regAllocOptLevel=2", "--gpu-name=sm_103a", "-v", p, "-o", "/dev/null"],
                capture_output=True, text=True,
            )
        finally:
            os.unlink(p)
        assert out.returncode == 0, f"{key} ptxas error:\n{out.stderr}"
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", out.stderr)
        assert m is not None
        _, ss, sl = map(int, m.groups())
        assert ss == 0 and sl == 0, f"Live kernel {key} spilled {ss}/{sl} B on sm_103a!"
    clear_all_gmoe_fast_caches()


def test_cpu_autocast_fullgraph_parity():
    """Verify AutocastCPU registrations match FakeTensorMode / torch.compile(aot_eager, fullgraph=True) (#1600)."""
    torch.manual_seed(91)
    x = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
    wp = torch.randn(32, 32, dtype=torch.float32, requires_grad=True)
    ws1 = torch.randn(32, 32, dtype=torch.float32, requires_grad=True)
    nw = torch.randn(32, dtype=torch.float32, requires_grad=True)
    rw = torch.randn(2, 4, 16, dtype=torch.float32, requires_grad=True)
    w1 = torch.randn(8, 32, 16, dtype=torch.float32, requires_grad=True)
    w2 = torch.randn(8, 16, 16, dtype=torch.float32, requires_grad=True)
    wm = torch.randn(32, 32, dtype=torch.float32, requires_grad=True)
    ws2 = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)

    def _fn(x_, wp_, ws1_, nw_, rw_, w1_, w2_, wm_, ws2_):
        zp, sh = fused_horizontal_proj_shared_fc1(x_, wp_, ws1_)
        rr = fused_rmsnorm_grouped_router(zp, rw_, 2, norm_w=nw_, allow_tf32=False)
        yr = fast_expert_ffn(rr["z_out"].reshape(8, 16), rr["flat_idx"], rr["gate"], w1_, w2_, act="swiglu").reshape(4, 32)
        sa = fused_shared_act(sh, act="swiglu")
        return fused_merge_shared_fc2(yr, sa, wm_, ws2_, residual=x_), rr["gate"]

    c_fn = torch.compile(_fn, backend="aot_eager", fullgraph=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_e, g_e = _fn(x, wp, ws1, nw, rw, w1, w2, wm, ws2)
        y_c, g_c = c_fn(x, wp, ws1, nw, rw, w1, w2, wm, ws2)
    assert y_e.dtype == torch.bfloat16 and y_c.dtype == torch.bfloat16
    assert g_e.dtype == torch.float32 and g_c.dtype == torch.float32
    torch.testing.assert_close(y_c, y_e, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(g_c, g_e, rtol=1e-4, atol=1e-4)
    (y_c.float().sum() + g_c.sum()).backward()
    assert x.grad is not None and x.grad.dtype == torch.float32


def test_v3_module_pickle_wraps_nested_ckpt_compile_and_fg_telemetry():
    """#1635 #6, #1636 #3a, #1637 #2: pickle, @functools.wraps repatch, nested ckpt, compiled ckpt, & fg_weights telemetry."""
    import functools
    import pickle
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE
    from gmoe_fast import create_fast_video_optimizer

    # 1. Whole-module pickle & SharedStreamOverlap deepcopy (#1635 #6b, #1637 #2)
    m_g = GroupedMoE(64, 4, 8, 2, 32, shared_ffn=32)
    accelerate_gmoe_model(m_g, FastGMoEConfig(allow_tf32_router=False))
    x_g = torch.randn(2, 4, 64)
    y_g = m_g(x_g)
    m_g_unpickled = pickle.loads(pickle.dumps(m_g))
    torch.testing.assert_close(m_g_unpickled(x_g), y_g, rtol=1e-4, atol=1e-4)
    assert isinstance(copy.deepcopy(SharedStreamOverlap()), SharedStreamOverlap)

    # 2. patch -> @functools.wraps(foreign) -> restore -> patch -> collect_stats=True -> restore (#1635 #6b, #1637)
    m_w = GroupedMoE(64, 4, 8, 2, 32, shared_ffn=32)
    accelerate_gmoe_model(m_w, FastGMoEConfig(allow_tf32_router=False))
    wrap_calls = [0]
    inner_disp = m_w.forward

    @functools.wraps(inner_disp)
    def _foreign_fwd(inp, *a, **kw):
        wrap_calls[0] += 1
        return inner_disp(inp, *a, **kw)

    m_w.forward = _foreign_fwd  # type: ignore[method-assign]
    restore_gmoe_model(m_w)
    _ = m_w(x_g)
    assert wrap_calls[0] == 1
    accelerate_gmoe_model(m_w, FastGMoEConfig(allow_tf32_router=False))
    m_w.collect_stats = True
    _ = m_w(x_g)  # Must NOT raise RecursionError!
    m_w.collect_stats = False
    restore_gmoe_model(m_w)
    y_after = m_w(x_g)
    assert wrap_calls[0] == 3 and y_after.shape == (2, 4, 64)
    assert not hasattr(m_w.experts.w1, "_gmoe_is_expert")

    # 3. Eval last_counts non-aliasing (#1635 P2)
    m_ev = GroupedMoE(64, 4, 8, 2, 32, shared_ffn=32).eval()
    accelerate_gmoe_model(m_ev, FastGMoEConfig(allow_tf32_router=False))
    _ = m_ev(torch.randn(1, 3, 64))
    c_snap1 = m_ev.last_counts
    _ = m_ev(torch.randn(1, 5, 64))
    c_snap2 = m_ev.last_counts
    assert c_snap1 is not c_snap2 and int(c_snap1.sum()) != int(c_snap2.sum())

    # 4. Nested non-reentrant checkpointing on VideoGroupedMoE (#1635 #6a)
    import inspect

    v_sig_p = inspect.signature(VideoGroupedMoE.__init__).parameters
    torch.manual_seed(42)
    vm_ref = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, frame_subset_m=4, aux_coef_base=1e-2)
    vm_fast = copy.deepcopy(vm_ref)
    vm_c = copy.deepcopy(vm_ref)
    accelerate_gmoe_model(vm_fast, FastGMoEConfig(allow_tf32_router=False))
    xn1 = torch.randn(2, 2 + 2 * 6, 64, requires_grad=True)
    xn2 = xn1.detach().clone().requires_grad_(True)
    vm_ref.set_frame_context(num_frames=2, num_prefix=2)
    vm_fast.set_frame_context(num_frames=2, num_prefix=2)
    if hasattr(vm_ref, "_ckpt_ctx_cache"):
        yn1 = checkpoint(lambda z: checkpoint(vm_ref, z, use_reentrant=False), xn1, use_reentrant=False)
        vm_ref.set_frame_context(num_frames=None, num_prefix=0)
    else:
        yn1 = checkpoint(
            lambda z: checkpoint(lambda w: vm_ref(w, num_frames=2, num_prefix=2), z, use_reentrant=False),
            xn1, use_reentrant=False,
        )
    yn2 = checkpoint(lambda z: checkpoint(vm_fast, z, use_reentrant=False), xn2, use_reentrant=False)
    vm_fast.set_frame_context(num_frames=None, num_prefix=0)
    (yn1.sum() + vm_ref.aux_loss).backward()
    (yn2.sum() + vm_fast.aux_loss).backward()
    torch.testing.assert_close(xn2.grad, xn1.grad, rtol=1e-4, atol=1e-4)

    # 5. checkpoint(torch.compile(m)) + compiled _pending_counts + reentrant guard (#1635 #6a)
    torch._dynamo.reset()
    accelerate_gmoe_model(vm_c, FastGMoEConfig(allow_tf32_router=False))
    vm_c_comp = torch.compile(vm_c, backend="aot_eager")
    xc_in = xn1.detach().clone().requires_grad_(True)
    vm_c.set_frame_context(num_frames=2, num_prefix=2)
    with torch.no_grad():
        _ = vm_c_comp(xc_in.detach())
    assert vm_c._pending_counts is None, "Compiled no_grad forward must NOT accumulate _pending_counts!"
    yc = checkpoint(vm_c_comp, xc_in, use_reentrant=False)
    assert vm_c._pending_counts is not None and int(vm_c._pending_counts.sum()) > 0
    pc_once = vm_c._pending_counts.clone()
    vm_c.set_frame_context(num_frames=None, num_prefix=0)
    (yc.sum() + vm_c.aux_loss).backward()
    assert torch.equal(vm_c._pending_counts, pc_once), "Compiled recompute must NOT double-accumulate _pending_counts!"
    torch.testing.assert_close(xc_in.grad, xn1.grad, rtol=1e-4, atol=1e-4)
    with pytest.raises(RuntimeError, match="use_reentrant=False"):
        _ = checkpoint(vm_c_comp, xn1.detach().clone().requires_grad_(True), use_reentrant=True)

    # 6. fg_weights FG/BG subset-miss telemetry & stale cue override (#1636 #3a)
    stale_cue = torch.ones(2, 2, 6)
    cue = torch.zeros(2, 2, 6)
    cue[:, 0, :3] = 1.0
    xv_q = torch.randn(2, 2 + 2 * 6, 64)
    if "fs_selector" in v_sig_p:
        vm_fg = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, frame_subset_m=4, fs_selector="prompt_blend")
        vm_fg_del = copy.deepcopy(vm_fg)
        accelerate_gmoe_model(vm_fg, FastGMoEConfig(allow_tf32_router=False, use_fused_router=True))
        accelerate_gmoe_model(vm_fg_del, FastGMoEConfig(allow_tf32_router=False, use_fused_router=False))
        vm_fg.set_prompt_cue(stale_cue)
        vm_fg_del.set_prompt_cue(stale_cue)
        _ = vm_fg(xv_q, num_frames=2, num_prefix=2, fg_weights=cue)
        _ = vm_fg_del(xv_q, num_frames=2, num_prefix=2, fg_weights=cue)
        assert vm_fg.last_subset_miss_rate_fg is not None and vm_fg.last_subset_miss_rate_bg is not None
        assert math.isfinite(float(vm_fg.last_subset_miss_rate_bg))
        torch.testing.assert_close(vm_fg.last_subset_miss_rate_fg, vm_fg_del.last_subset_miss_rate_fg)
        torch.testing.assert_close(vm_fg.last_subset_miss_rate_bg, vm_fg_del.last_subset_miss_rate_bg)
    else:
        vm_fg = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, frame_subset_m=4)
        vm_fg.fs_selector = "prompt_blend"  # type: ignore[attr-defined]
        vm_fg._ctx_prompt_cue = stale_cue  # type: ignore[attr-defined]
        accelerate_gmoe_model(vm_fg, FastGMoEConfig(allow_tf32_router=False, use_fused_router=True))
        _ = vm_fg(xv_q, num_frames=2, num_prefix=2, fg_weights=cue)
        assert vm_fg.last_subset_miss_rate_fg is not None and vm_fg.last_subset_miss_rate_bg is not None
        assert math.isfinite(float(vm_fg.last_subset_miss_rate_bg))

    # 7. Conv1d non-sharding in create_fast_video_optimizer (#1635 #5b)
    toy_vid = nn.Module()
    toy_vid.conv1d = nn.Conv1d(16, 16, kernel_size=3)
    toy_blk = nn.Module()
    toy_blk.mlp = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32)
    toy_vid.blocks = nn.ModuleList([toy_blk])
    v_opt = create_fast_video_optimizer(toy_vid, shard_3d_experts=True, rank=0, world_size=1)
    assert not v_opt._is_param_sharded(toy_vid.conv1d.weight)
    assert v_opt._is_param_sharded(toy_blk.mlp.experts.w1)


def test_v3_zero1_shadows_cross_mode_resume_packed_counts_and_bias_update():
    """#1635 #4–#5, #1636 #1 & #4a, #1637 #3–#4: ZeRO-1 shadows, cross-mode load_state_dict, PackedCounts, FusedBiasUpdate."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE

    # 1. ZeRO-1 shadow coherence (#1636 #1): torn shadow invalidated until prefetch; CPU +2 _version preserves prefetch; no split-brain!
    pg2 = SimulatedProcessGroup(2)
    w_init = torch.arange(4 * 4 * 4, dtype=torch.float32).reshape(4, 4, 4) * 0.01
    p_single = nn.Parameter(w_init.clone())
    opt_single = FusedExpertAdamW([p_single], lr=0.1, weight_decay=0.1, bf16_weight_shadows=True)
    for si in range(2):
        p_single.grad = torch.full_like(p_single, 1.0 + si)
        opt_single.step()

    def _zero1_worker(rank: int, pg: SimulatedProcessGroup):
        p = nn.Parameter(w_init.clone())
        opt = FusedShardedExpertAdamW(
            [p], rank=rank, world_size=2, process_group=pg,
            sync_params_after_step=False, bf16_weight_shadows=True, lr=0.1, weight_decay=0.1,
        )
        # Construct AsyncExpertCommOverlap AFTER opt -> must reuse SAME bf16_shadow (#1636 #1c)!
        comm = AsyncExpertCommOverlap([p], rank=rank, world_size=2, process_group=pg, comm_dtype=torch.float32)
        assert opt.state[p]["bf16_shadow"] is p._gmoe_bf16_shadow
        comm.attach_backward_hooks()
        (p * 1.0).sum().backward()
        comm.finish_reduce_scatters()
        opt.step()
        # Before prefetch, shadow is torn -> _gmoe_bf16_shadow_ver MUST be -1 (#1636 #1a)!
        assert getattr(p, "_gmoe_bf16_shadow_ver", -1) != p._version
        comm.prefetch_weight_async(p, opt=opt)
        sh1 = comm.wait_weight_prefetch(p).clone()
        assert p._gmoe_bf16_shadow_ver == p._version
        opt.zero_grad()
        (p * 2.0).sum().backward()
        comm.finish_reduce_scatters()
        opt.step()
        assert getattr(p, "_gmoe_bf16_shadow_ver", -1) != p._version
        comm.prefetch_weight_async(p, opt=opt)
        sh2 = comm.wait_weight_prefetch(p).clone()
        comm.remove_hooks()
        return sh1, sh2

    res_z1 = pg2.run_all_ranks(_zero1_worker)
    torch.testing.assert_close(res_z1[0][1], res_z1[1][1])
    torch.testing.assert_close(res_z1[0][1], p_single._gmoe_bf16_shadow)

    # 2. Cross-mode resume & atomic load_state_dict (#1635 #4, #1637 #4)
    with pytest.raises(ValueError):
        _ = FusedExpertAdamW([nn.Parameter(torch.ones(4))], amsgrad=True)
    with pytest.raises(ValueError):
        _ = FusedExpertAdamW([nn.Parameter(torch.ones(4))], maximize=True)

    # 2a. BF16-live -> FP32 recovers exact FP32 master_param (0.880625 vs BF16 0.87890625)
    p_bf = nn.Parameter(torch.tensor([0.87890625], dtype=torch.bfloat16))
    opt_bf = FusedExpertAdamW([p_bf], lr=1e-3, fp32_master_for_bf16=True)
    p_bf.grad = torch.zeros_like(p_bf)
    opt_bf.step()
    opt_bf.state[p_bf]["master_param"].fill_(0.880625)
    sd_bf = opt_bf.state_dict()
    p_fp32_dst = nn.Parameter(p_bf.detach().float())
    opt_fp32_dst = FusedExpertAdamW([p_fp32_dst], lr=1e-3, bf16_weight_shadows=False)
    opt_fp32_dst.load_state_dict(sd_bf)
    assert math.isclose(float(p_fp32_dst.item()), 0.880625, rel_tol=0.0, abs_tol=1e-7)

    # 2b. FP32-with-shadow -> BF16-live & EMA model.load_state_dict(10.0) NEVER freeze stale bf16_shadow!
    p_src_sh = nn.Parameter(torch.full((2, 4, 4), 0.8984375, dtype=torch.float32))
    opt_src_sh = FusedExpertAdamW([p_src_sh], lr=0.1, bf16_weight_shadows=True)
    p_src_sh.grad = torch.ones_like(p_src_sh)
    opt_src_sh.step()
    sd_sh = opt_src_sh.state_dict()

    p_bf_dst3 = nn.Parameter(torch.full((2, 4, 4), 0.8984375, dtype=torch.bfloat16))
    opt_bf_dst3 = FusedExpertAdamW([p_bf_dst3], lr=0.1, bf16_weight_shadows=True)
    opt_bf_dst3.load_state_dict(sd_sh)
    assert not hasattr(p_bf_dst3, "_gmoe_bf16_shadow")

    p_ema = nn.Parameter(torch.full((2, 4, 4), 10.0, dtype=torch.float32))
    opt_ema = FusedExpertAdamW([p_ema], lr=0.1, bf16_weight_shadows=False)
    opt_ema.load_state_dict(sd_sh)
    assert not hasattr(p_ema, "_gmoe_bf16_shadow") and float(p_ema.detach()[0, 0, 0]) == 10.0

    # 2c. Rank 1 rejects Rank 0's slice_start=0 checkpoint atomically without corrupting warmed state!
    p_r0 = nn.Parameter(torch.randn(4, 4, 4))
    opt_r0 = FusedShardedExpertAdamW([p_r0], rank=0, world_size=2, process_group=SimulatedProcessGroup(2), sync_params_after_step=False)
    p_r0.grad = torch.ones_like(p_r0)
    opt_r0.step()
    sd_r0 = opt_r0.state_dict()

    p_r1 = nn.Parameter(torch.randn(4, 4, 4))
    opt_r1 = FusedShardedExpertAdamW([p_r1], rank=1, world_size=2, process_group=SimulatedProcessGroup(2), sync_params_after_step=False)
    p_r1.grad = torch.ones_like(p_r1)
    opt_r1.step()
    with pytest.raises(ValueError):
        opt_r1.load_state_dict(sd_r0)
    # Warmed state on opt_r1 MUST remain intact and steppable!
    assert opt_r1.state[p_r1]["slice_start"] == 2
    p_r1.grad = torch.ones_like(p_r1)
    opt_r1.step()

    # 3. PackedCountsAllReducer static layout on n_zero=2 & _pending_counts preservation (#1635 #5a)
    pg_cnt = SimulatedProcessGroup(2)

    def _cnt_worker(rank: int, pg: SimulatedProcessGroup):
        vm = VideoGroupedMoE(32, 2, 4, 2, 16, frame_subset_m=3, num_zero_experts=2)
        if rank == 0:
            vm._pending_counts = torch.ones((2, 6), dtype=torch.int64) * 3
            vm._pending_frame_counts = torch.ones((2, 4), dtype=torch.int64)
            vm._pending_eligible_counts = None
            vm.last_eligible_counts = None
        else:
            vm._pending_counts = torch.ones((2, 6), dtype=torch.int64) * 5
            vm._pending_frame_counts = torch.ones((2, 4), dtype=torch.int64) * 2
            vm._pending_eligible_counts = torch.ones((2, 6), dtype=torch.int64) * 4
            vm.last_eligible_counts = vm._pending_eligible_counts.clone()
        red = PackedCountsAllReducer([vm], process_group=pg, include_fs_counts=True)
        red.launch_async()
        red.wait_and_apply()
        return vm._pending_counts.clone(), vm._pending_eligible_counts.clone()

    c_r0, c_r1 = pg_cnt.run_all_ranks(_cnt_worker)
    assert torch.equal(c_r0[0], torch.full((2, 6), 8, dtype=torch.int64))
    assert torch.equal(c_r0[1], torch.full((2, 6), 4, dtype=torch.int64))
    assert torch.equal(c_r0[0], c_r1[0]) and torch.equal(c_r0[1], c_r1[1])

    # 4. Global-unused expert bank does NOT advance AdamW step or decay (#1635 #5c)
    pg_unused = SimulatedProcessGroup(2)

    def _unused_worker(rank: int, pg: SimulatedProcessGroup):
        p_used = nn.Parameter(torch.ones(4, 4, 4))
        p_idle = nn.Parameter(torch.ones(4, 4, 4))
        comm = AsyncExpertCommOverlap([p_used, p_idle], rank=rank, world_size=2, process_group=pg)
        opt = FusedShardedExpertAdamW([p_used, p_idle], rank=rank, world_size=2, process_group=pg, sync_params_after_step=False, lr=0.1, weight_decay=0.1)
        comm.attach_backward_hooks()
        (p_used * 2.0).sum().backward()  # p_idle is globally unused on BOTH ranks!
        comm.finish_reduce_scatters()
        assert p_idle.grad is None, "Globally unused expert bank must keep grad=None!"
        opt.step()
        comm.remove_hooks()
        return p_idle.detach().clone(), opt.state[p_idle]["step"]

    u0, u1 = pg_unused.run_all_ranks(_unused_worker)
    assert torch.equal(u0[0], torch.ones(4, 4, 4)) and u0[1] == 0 and u1[1] == 0

    # 5. FusedBiasUpdate VideoGroupedMoE eval no-op & partial-fallback preservation (#1636 #4a, #1637 #3)
    vm_ev = VideoGroupedMoE(32, 2, 4, 2, 16, bias_rate=0.05).eval()
    _ = vm_ev(torch.randn(1, 4, 32), num_frames=1, num_prefix=0)
    FusedBiasUpdate([vm_ev]).step()
    assert float(vm_ev.route_bias.abs().max()) == 0.0


def test_v3_kernels_presorted_oob_dout0_norm_none_fs_empty_and_dynamic_compile():
    """#1635 #1–#3, #1636 #3b, #1637 #5: presorted bounds, dout=0 FP16 Inf, NORM_NONE bwd, empty FS, & dynamic FakeTensor."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from gmoe_fast import fused_router_prologue as frp
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE

    # 1. FP16 ReLU^2 with x=300 (overflowing h/a to Inf) and dout=0 -> exact 0.0 grads, ZERO NaNs (#1635 #2b)!
    x16 = torch.full((4, 16), 300.0, dtype=torch.float16, requires_grad=True)
    idx16 = torch.zeros((4, 2), dtype=torch.int32)
    g16 = torch.ones((4, 2), dtype=torch.float32, requires_grad=True)
    w1_16 = torch.ones((4, 16, 16), dtype=torch.float16, requires_grad=True)
    w2_16 = torch.ones((4, 16, 16), dtype=torch.float16, requires_grad=True)
    y16 = fast_expert_ffn(x16, idx16, g16, w1_16, w2_16, act="relu2")
    y16.backward(torch.zeros_like(y16))
    assert not torch.isnan(w2_16.grad).any() and not torch.isnan(w1_16.grad).any() and not torch.isnan(x16.grad).any()

    # 2. fast_expert_infer_fwd FP32 w2=70000 under ambient FP16 CPU autocast -> no overflow (#1635 #2d)!
    with torch.amp.autocast("cpu", dtype=torch.float16):
        y_big = fast_expert_infer_fwd(
            torch.ones((2, 16), dtype=torch.float32),
            torch.zeros((2, 1), dtype=torch.int32),
            torch.ones((2, 1), dtype=torch.float32),
            torch.ones((2, 16, 16), dtype=torch.float32) * (1.0 / 16.0),
            torch.ones((2, 16, 16), dtype=torch.float32) * (70000.0 / 16.0),
            act="relu2",
        )
    assert torch.isfinite(y_big).all() and torch.allclose(y_big, torch.full_like(y_big, 70000.0), rtol=1e-4)

    # 3. Invalid compact expert + Inf/NaN gate -> exact 0.0 (#1635 #2c), & int64 2**32 route check (#1635 #1)!
    bad_ae = torch.tensor([[-1, -5]], dtype=torch.int32)
    route_bad = {
        "sort_is_compact": True, "sort_num_experts": 2,
        "sorted_tok": torch.tensor([0, 1], dtype=torch.int64),
        "sorted_slot": torch.tensor([0, 0], dtype=torch.int64),
        "inv": torch.tensor([0, 1], dtype=torch.int64),
        "offs": torch.tensor([1, 2], dtype=torch.int64),
    }
    y_inv_ae = fast_expert_infer_fwd(
        torch.ones((2, 16), dtype=torch.float32), None,
        torch.full((2, 1), float("inf"), dtype=torch.float32),
        torch.ones((4, 16, 16), dtype=torch.float32),
        torch.ones((4, 16, 16), dtype=torch.float32),
        act="relu2", route=route_bad, active_experts=bad_ae, experts_per_group=4,
    )
    assert not torch.isnan(y_inv_ae).any() and torch.all(y_inv_ae == 0.0)

    # 4. NORM_NONE BF16 backward precision parity vs z = z_pre * scale (#1635 #3a)
    torch.manual_seed(7)
    zp_bf = torch.randn((4, 32), dtype=torch.bfloat16, requires_grad=True)
    zp_ref = zp_bf.detach().clone().requires_grad_(True)
    rw_nn = (torch.randn((2, 4, 16), dtype=torch.float32) * 1e-4).detach().requires_grad_(True)
    rw_ref = rw_nn.detach().clone().requires_grad_(True)
    rr_nn = fused_rmsnorm_grouped_router(zp_bf, rw_nn, 2, norm_mode="none", scale=2.0, allow_tf32=False)
    (rr_nn["gate"].sum() * 1e-3).backward()
    z_ref = zp_ref * 2.0
    logits_ref = torch.einsum("tgd,gnd->tgn", z_ref.float().view(4, 2, 16), rw_ref)
    p_ref = torch.softmax(logits_ref, dim=-1)
    top_ref = torch.topk(p_ref, 2, dim=-1).values
    (top_ref.sum() * 1e-3).backward()
    torch.testing.assert_close(zp_bf.grad, zp_ref.grad, rtol=0.0, atol=0.0)

    # 5. Empty FS t_tot == 0 returns zero frame_counts (#1635 #3b)
    rr_e0 = fused_rmsnorm_gmoe_fs_router(
        torch.empty((0, 32), dtype=torch.float32), torch.randn(2, 4, 16), 2, 1, num_frames=2, num_prefix=0, batch_size=2,
    )
    assert int(rr_e0["frame_counts"].sum()) == 0

    # 6. allow_tf32_router forwarded to fused_rmsnorm_gmoe_fs_router (#1636 #3b)
    seen_tf32: list[bool] = []
    orig_gmm = frp._grouped_fp32_matmul
    frp._grouped_fp32_matmul = lambda a, b, allow_tf32: (seen_tf32.append(bool(allow_tf32)), orig_gmm(a, b, allow_tf32))[1]
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        for glob_v, cfg_v in ((False, True), (True, False)):
            torch.backends.cuda.matmul.allow_tf32 = glob_v
            vm_t = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, frame_subset_m=4)
            accelerate_gmoe_model(vm_t, FastGMoEConfig(allow_tf32_router=cfg_v))
            seen_tf32.clear()
            _ = vm_t(torch.randn(1, 8, 64), num_frames=2, num_prefix=0)
            assert seen_tf32 == [cfg_v]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        frp._grouped_fp32_matmul = orig_gmm

    # 7. FakeTensor CUDA fullgraph=True & dynamic contraction/token dims (#1635 #3c)
    with FakeTensorMode():
        xf = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16)
        idxf = torch.zeros(8, 2, device="cuda", dtype=torch.int32)
        gf = torch.ones(8, 2, device="cuda", dtype=torch.float32)
        w1f = torch.randn(4, 64, 32, device="cuda", dtype=torch.bfloat16)
        w2f = torch.randn(4, 32, 32, device="cuda", dtype=torch.bfloat16)
        yf_inf = fast_expert_infer_fwd(xf, idxf, gf, w1f, w2f, act="swiglu", prefer_gluon_decode=False)
        assert yf_inf.shape == (8, 32)
        with torch.no_grad():
            rr_fk = fused_rmsnorm_gmoe_fs_router(
                torch.randn(8, 64, device="cuda", dtype=torch.bfloat16),
                torch.randn(4, 8, 16, device="cuda", dtype=torch.float32),
                4, 2, num_frames=2, num_prefix=0, batch_size=1,
            )
            assert rr_fk["z_out"].shape == (8, 64)


@requires_cuda
def test_cuda_v3_cudagraph_leak_regional_overlap_and_presorted_bounds():
    """Live GB300 verification for #1635 #1 & #7, #1636 #2, and #1637 #2 & #3."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE

    # 1. StaticGMoETrainGraph set_lrs atomic check, _gmoe_shadow_cg_active cleanup, & pre-replay shadow sync (#1635 #7a, #1636 #2)
    cfg = ModelConfig(
        vocab_size=128, d_model=64, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=32, seq_len=32,
        dense_ffn=128, first_moe_layer=0, moe="gmoe", groups=2, num_experts=8, top_k=2, expert_ffn=32, shared_ffn=32,
    )
    m_cg = GPT(cfg).cuda()
    accelerate_gmoe_model(m_cg, FastGMoEConfig(use_bf16_shadows=True))
    p_all = list(m_cg.parameters())
    opt_cg = FusedExpertAdamW(
        [{"params": p_all[:2], "lr": 0.1}, {"params": p_all[2:], "lr": 0.2}],
        bf16_weight_shadows=True, zero_grad_in_step=True,
    )
    x_cg = torch.randint(0, 128, (2, 32), device="cuda")
    y_cg = torch.randint(0, 128, (2, 32), device="cuda")
    tg = StaticGMoETrainGraph(m_cg, opt_cg, x_cg, y_cg, warmup=2)
    for p in m_cg.parameters():
        assert not hasattr(p, "_gmoe_shadow_cg_active"), "_gmoe_shadow_cg_active leaked past StaticGMoETrainGraph.__init__!"
    with pytest.raises(ValueError):
        tg.set_lrs([0.3])
    assert opt_cg.param_groups[0]["lr"] == 0.1 and opt_cg.param_groups[1]["lr"] == 0.2

    # Subsequent StaticGMoEInferGraph must cast live p dynamically after w1.add_(5.0) (#1636 #2a)!
    m_cg.eval()
    x_i = torch.randint(0, 128, (1, 16), device="cuda")
    ig = StaticGMoEInferGraph(lambda inp: (lambda r: r[0] if isinstance(r, tuple) else r)(m_cg(inp)), x_i, warmup=2)
    with torch.no_grad():
        m_cg.blocks[0].ffn.experts.w1.add_(5.0)
    out_ig = ig.run(x_i)
    ref_ig = m_cg(x_i)
    ref_ig_t = ref_ig[0] if isinstance(ref_ig, tuple) else ref_ig
    torch.testing.assert_close(out_ig, ref_ig_t, rtol=2e-2, atol=2e-2)

    # deepcopy after low-batch decode with side-stream overlap (#1637 #2)!
    _ = m_cg(torch.randint(0, 128, (1, 1), device="cuda"))
    m_cg_clone = copy.deepcopy(m_cg)
    assert isinstance(m_cg_clone, GPT)

    # 2. RegionalGMoECUDAGraph: 2 outstanding forwards, .eval() + detached x param grads, counts republish, & param swap guard (#1635 #7b)
    gmoe_reg = GroupedMoE(64, 2, 8, 2, 32, shared_ffn=32).cuda().train()
    accelerate_gmoe_model(gmoe_reg, FastGMoEConfig())
    xr1 = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xr2 = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reg = RegionalGMoECUDAGraph(gmoe_reg, xr1, use_bf16_autocast=True, warmup=2, allow_backward=True)

    gmoe_ref = copy.deepcopy(gmoe_reg).cuda().train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        yr1_ref = gmoe_ref(xr1.detach().clone())
        yr2_ref = gmoe_ref(xr2.detach().clone())
    (yr1_ref.float().sum() + 2.0 * yr2_ref.float().sum()).backward()

    yr1 = reg(xr1)
    yr2 = reg(xr2)  # 2nd outstanding forward before backward!
    (yr1.float().sum() + 2.0 * yr2.float().sum()).backward()
    torch.testing.assert_close(gmoe_reg.proj.weight.grad, gmoe_ref.proj.weight.grad, rtol=3e-2, atol=3e-2)
    assert gmoe_reg.last_counts is not None and int(gmoe_reg.last_counts.sum()) > 0

    # .eval() + detached x still produces parameter grads!
    gmoe_reg.zero_grad(set_to_none=True)
    gmoe_reg.eval()
    yd_ev = reg(xr1.detach())
    yd_ev.float().sum().backward()
    assert gmoe_reg.proj.weight.grad is not None and float(gmoe_reg.proj.weight.grad.abs().max()) > 0.0

    # Replaced parameter raises RuntimeError!
    gmoe_reg.proj.weight = nn.Parameter(gmoe_reg.proj.weight.detach().clone())
    with pytest.raises(RuntimeError):
        _ = reg(xr1.detach())

    # 3. Corrupted / non-monotonic presorted_route metadata on CUDA does NOT OOB-write (#1635 P0 #1)!
    xb = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gb = torch.ones(8, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    w1b = torch.randn(4, 64, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2b = torch.randn(4, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    corrupt_route = {
        "perm": torch.zeros(16, device="cuda", dtype=torch.int64),
        "sorted_tok": torch.tensor([999999, -5] * 8, device="cuda", dtype=torch.int32),
        "sorted_slot": torch.tensor([99, -3] * 8, device="cuda", dtype=torch.int32),
        "inv": torch.full((16,), -999, device="cuda", dtype=torch.int32),
        "offs": torch.tensor([1000, 0, -50, 999999], device="cuda", dtype=torch.int32),
    }
    yb = fast_expert_ffn(xb, None, gb, w1b, w2b, act="swiglu", presorted_route=corrupt_route)
    yb.sum().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(yb).all()

    # 4. VideoGroupedMoE V3 eval FusedBiasUpdate no-op on CUDA (#1637 #3)!
    vm_cu = VideoGroupedMoE(64, 2, 8, 2, 32, bias_rate=0.05).cuda().eval()
    accelerate_gmoe_model(vm_cu, FastGMoEConfig())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = vm_cu(torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16), num_frames=2, num_prefix=0)
    FusedBiasUpdate([vm_cu]).step()
    assert float(vm_cu.route_bias.abs().max().item()) == 0.0




def test_v4_video_vfm_cse_sac_5d_dp_hooks_and_walnut_compat():
    """#1714 #1, #1716 #3, #1730 #2, #1709: valid_frame_mask (NaN & finite, eager & compile), AOT CSE, SAC, 5D/2D, HOP ckpt, DP replica, hooks, & Walnut compat."""
    import pickle
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE

    torch.manual_seed(0)
    v_sig_p = inspect.signature(VideoGroupedMoE.__init__).parameters
    extra_kw: dict[str, Any] = {}
    if "router_zloss" in v_sig_p:
        extra_kw["router_zloss"] = 1e-3

    # 1. set_valid_frame_mask with NaN & finite padding frames (#1714 #1 & #1730 #2: both with & without aux_loss!)
    for fs_m in (None, 4):
        vm_ref = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, frame_subset_m=fs_m, aux_coef_base=1e-2, norm_affine=True, **extra_kw)
        vm_eag = copy.deepcopy(vm_ref)
        vm_cmp = copy.deepcopy(vm_ref)
        accelerate_gmoe_model(vm_eag, FastGMoEConfig(allow_tf32_router=False))
        accelerate_gmoe_model(vm_cmp, FastGMoEConfig(allow_tf32_router=False))
        vm_c_fn = torch.compile(vm_cmp, backend="aot_eager", fullgraph=True)

        vfm = torch.tensor([[True, False]])
        for pad_val in (float("nan"), 50.0):
            for use_aux_in_loss in (True, False):
                x_base = torch.randn(1, 2 + 2 * 4, 64)
                x_base[:, 6:, :] = pad_val
                xr = x_base.clone().requires_grad_(True)
                xe = x_base.clone().requires_grad_(True)
                xc = x_base.clone().requires_grad_(True)

                for m in (vm_ref, vm_eag, vm_cmp):
                    m.zero_grad(set_to_none=True)
                    if hasattr(m, "clear_pending_bias_counts"):
                        m.clear_pending_bias_counts()
                    else:
                        m._pending_counts = None
                    m.set_frame_context(num_frames=2, num_prefix=2)
                    if hasattr(m, "set_valid_frame_mask"):
                        m.set_valid_frame_mask(vfm.clone())
                    else:
                        m._ctx_valid_frame_mask = vfm.clone()

                if hasattr(vm_ref, "set_valid_frame_mask"):
                    yr = vm_ref(xr)
                else:
                    xr_clean = xr.clone()
                    xr_clean.data[:, 6:, :] = 0.0
                    yr = vm_ref(xr_clean)
                ye = vm_eag(xe)
                yc = vm_c_fn(xc)

                assert ye[:, 6:].abs().max().item() == 0.0
                assert yc[:, 6:].abs().max().item() == 0.0
                assert torch.isfinite(vm_eag.aux_loss) and torch.isfinite(vm_cmp.aux_loss)
                assert int(vm_eag._pending_counts.sum()) == 48
                assert int(vm_cmp._pending_counts.sum()) == 48
                if hasattr(vm_ref, "set_valid_frame_mask"):
                    torch.testing.assert_close(ye, yr, rtol=1e-4, atol=1e-4)
                    torch.testing.assert_close(yc, yr, rtol=1e-4, atol=1e-4)
                    torch.testing.assert_close(vm_cmp.aux_loss, vm_ref.aux_loss, rtol=1e-4, atol=1e-4)

                le = ye[:, :6].sum() + (vm_eag.aux_loss if use_aux_in_loss else 0.0)
                lc = yc[:, :6].sum() + (vm_cmp.aux_loss if use_aux_in_loss else 0.0)
                le.backward()
                lc.backward()
                assert torch.isfinite(vm_cmp.proj.weight.grad).all(), "proj.weight.grad NaN on padded NaN frame!"
                assert torch.isfinite(vm_cmp.shared.fc1.weight.grad).all(), "shared.fc1.weight.grad NaN on padded NaN frame!"
                assert torch.isfinite(xc.grad).all() and xc.grad[:, 6:].abs().max().item() == 0.0
                torch.testing.assert_close(xc.grad, xe.grad, rtol=1e-4, atol=1e-4)

    # 2. AOT CSE count preservation (#1716 #3a): (vm(x) * vm(x)).sum() -> 32, NOT 16!
    torch._dynamo.reset()
    vm_cse = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32)
    accelerate_gmoe_model(vm_cse, FastGMoEConfig(allow_tf32_router=False))
    x_cse = torch.randn(1, 2, 64, requires_grad=True)
    fn_cse = torch.compile(lambda z: (vm_cse(z) * vm_cse(z)).sum(), backend="aot_eager", fullgraph=True)
    _ = fn_cse(x_cse)
    assert int(vm_cse._pending_counts.sum()) == 32

    # 3. 5D & 2D shapes + compile(checkpoint(m), fullgraph=True) (#1716 #3b)
    vm_5d = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, frame_subset_m=3, aux_coef_base=1e-2)
    vm_5d_ref = copy.deepcopy(vm_5d)
    accelerate_gmoe_model(vm_5d, FastGMoEConfig(allow_tf32_router=False))
    x5 = torch.randn(2, 3, 2, 2, 64, requires_grad=True)
    x5_r = x5.detach().clone().requires_grad_(True)
    y5_r = vm_5d_ref(x5_r)
    y5_c = torch.compile(vm_5d, backend="aot_eager", fullgraph=True)(x5)
    torch.testing.assert_close(y5_c, y5_r, rtol=1e-4, atol=1e-4)
    assert int(vm_5d.last_frame_counts.sum()) == 2 * 3 * 4 * 3

    y2d = torch.compile(vm_5d, backend="aot_eager", fullgraph=True)(torch.randn(7, 64, requires_grad=True))
    assert y2d.shape == (7, 64)

    fn_hop = torch.compile(lambda z: checkpoint(vm_5d, z, use_reentrant=False), backend="aot_eager", fullgraph=True)
    xh = torch.randn(2, 3, 2, 2, 64, requires_grad=True)
    fn_hop(xh).sum().backward()
    assert xh.grad is not None and torch.isfinite(xh.grad).all()

    # 4. In-place cue/vfm mutation + SAC mixed MUST_SAVE / PREFER_RECOMPUTE (#1716 #3c)
    if "fs_selector" in v_sig_p and hasattr(vm_5d, "set_valid_frame_mask"):
        vm_sac = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, frame_subset_m=4, fs_selector="prompt_blend", aux_coef_base=1e-2)
        vm_sac_ref = copy.deepcopy(vm_sac)
        accelerate_gmoe_model(vm_sac, FastGMoEConfig(allow_tf32_router=False))
        vm_sac_c = torch.compile(vm_sac, backend="aot_eager", fullgraph=True)

        q1 = torch.zeros(1, 2, 4); q1[:, 0, :2] = 1.0
        q2 = torch.zeros(1, 2, 4); q2[:, 1, 2:] = 1.0
        vfm1 = torch.tensor([[True, False]])
        vfm2 = torch.tensor([[False, True]])
        xs = torch.randn(1, 10, 64, requires_grad=True)
        xs_r = xs.detach().clone().requires_grad_(True)

        vm_sac_ref.set_frame_context(num_frames=2, num_prefix=2)
        vm_sac_ref.set_prompt_cue(q1.clone()); vm_sac_ref.set_valid_frame_mask(vfm1.clone())
        h_r = vm_sac_ref(xs_r)
        vm_sac_ref.set_prompt_cue(q2.clone()); vm_sac_ref.set_valid_frame_mask(vfm2.clone())
        out_r = vm_sac_ref(h_r)
        out_r.sum().backward()

        sac_ctr = [0]

        def sac_pol(ctx, op, *a, **kw):
            if op == torch.ops.gmoe_fast.video_compiled_router_fwd.default:
                sac_ctr[0] += 1
                return CheckpointPolicy.MUST_SAVE if sac_ctr[0] == 1 else CheckpointPolicy.PREFER_RECOMPUTE
            return CheckpointPolicy.PREFER_RECOMPUTE

        def two_call(z):
            vm_sac.set_frame_context(num_frames=2, num_prefix=2)
            vm_sac.set_prompt_cue(q1); vm_sac.set_valid_frame_mask(vfm1)
            h = vm_sac_c(z)
            vm_sac.set_prompt_cue(q2); vm_sac.set_valid_frame_mask(vfm2)
            return vm_sac_c(h)

        out_s = checkpoint(two_call, xs, use_reentrant=False, context_fn=lambda: create_selective_checkpoint_contexts(sac_pol))
        q1.fill_(1.0); q2.zero_(); vfm1.fill_(True); vfm2.fill_(True)
        vm_sac.set_frame_context(num_frames=None, num_prefix=0)
        vm_sac.set_prompt_cue(None); vm_sac.set_valid_frame_mask(None)
        out_s.sum().backward()
        torch.testing.assert_close(out_s, out_r, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(xs.grad, xs_r.grad, rtol=1e-4, atol=1e-4)

    # 5. DataParallel _replicate_for_data_parallel, subclass override, instance override, & child hooks (#1716 #3d)
    mg1 = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    accelerate_gmoe_model(mg1, FastGMoEConfig(allow_tf32_router=False))
    rep_dp = mg1._replicate_for_data_parallel()
    assert rep_dp.forward._mod is rep_dp and rep_dp.forward._mod is not mg1
    rep_dp._parameters = {k: (None if v is None else v.detach().clone() * 3.0) for k, v in mg1._parameters.items()}
    rep_dp._buffers = {k: (None if v is None else v.detach().clone()) for k, v in mg1._buffers.items()}
    rep_dp._modules = {k: copy.deepcopy(v) for k, v in mg1._modules.items()}
    xt = torch.randn(2, 3, 32)
    assert not torch.allclose(mg1(xt), rep_dp(xt))
    # Disarming source module via restore_gmoe_model must also unpatch & disarm live DP replicas (#1783, #1819 #3b)!
    assert rep_dp.forward._active is True
    assert restore_gmoe_model(mg1) == 1
    assert not getattr(rep_dp, "_gmoe_fast_patched", False) and not getattr(rep_dp.forward, "_active", False)

    # Unhashable nn.Module (__hash__ = None) traversal across patch/opt/unpatch (#1787)!
    class UnhashableGMoE(GroupedMoE):
        __hash__ = None  # type: ignore[assignment]

    class UnhashableWrap(nn.Module):
        __hash__ = None  # type: ignore[assignment]

        def __init__(self):
            super().__init__()
            self.ffn = UnhashableGMoE(32, 2, 4, 2, 16, shared_ffn=16)

        def forward(self, inp):
            return self.ffn(inp)

    uw = UnhashableWrap()
    assert accelerate_gmoe_model(uw, FastGMoEConfig(allow_tf32_router=False))["patched_t128"] == 1
    opt_uw = create_fast_video_optimizer(uw, lr=1e-3)
    y_uw = uw(xt)
    y_uw.sum().backward()
    opt_uw.step()
    assert restore_gmoe_model(uw) == 1

    class SubGMoE(GroupedMoE):
        def forward(self, inp):
            return super().forward(inp) * 7.0

    ms = SubGMoE(32, 2, 4, 2, 16, shared_ffn=16)
    ms_ref = copy.deepcopy(ms)
    accelerate_gmoe_model(ms, FastGMoEConfig(allow_tf32_router=False))
    torch.testing.assert_close(ms(xt), ms_ref(xt), rtol=1e-4, atol=1e-4)

    m_inst = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    orig_inst = m_inst.forward
    m_inst.forward = lambda inp: orig_inst(inp) * 5.0  # type: ignore[method-assign]
    y_inst_before = m_inst(xt)
    accelerate_gmoe_model(m_inst, FastGMoEConfig(allow_tf32_router=False))
    torch.testing.assert_close(m_inst(xt), y_inst_before, rtol=1e-5, atol=1e-5)

    hook_fired = [0]
    mg_h = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    accelerate_gmoe_model(mg_h, FastGMoEConfig(allow_tf32_router=False))
    h_handle = mg_h.experts.register_forward_hook(lambda m, i, o: hook_fired.__setitem__(0, hook_fired[0] + 1))
    _ = mg_h(xt)
    assert hook_fired[0] == 1
    h_handle.remove()

    # 6. Walnut second_opt.vos.gmoe.layers.VideoGroupedMoE compat (#1709 & #1714 #3b)
    try:
        from second_opt.vos.gmoe.layers import VideoGroupedMoE as WalnutVGMoE, gmoe_aux_z_loss_scope
    except Exception:
        WalnutVGMoE = None  # type: ignore[assignment]
    if WalnutVGMoE is not None:
        wm = WalnutVGMoE(
            d_model=64, groups=4, experts_per_group=8, top_k=2, expert_ffn=16, shared_ffn=32,
            aux_coef=1e-3, router_z_loss_coef=1e-3, z_loss_centered=True, norm_affine=True,
        )
        wm_ref = copy.deepcopy(wm)
        res_w = accelerate_gmoe_model(wm, FastGMoEConfig(allow_tf32_router=False))
        assert res_w["patched_video"] == 1 and res_w["patched_walnut"] == 1
        xw1 = torch.randn(2, 5, 64, requires_grad=True)
        xw2 = xw1.detach().clone().requires_grad_(True)
        with gmoe_aux_z_loss_scope() as acc1:
            yw1 = wm_ref(xw1)
        with gmoe_aux_z_loss_scope() as acc2:
            yw2 = wm(xw2)
        torch.testing.assert_close(yw2, yw1, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(acc2.value(), acc1.value(), rtol=1e-4, atol=1e-4)
        (yw1.sum() + acc1.value()).backward()
        (yw2.sum() + acc2.value()).backward()
        torch.testing.assert_close(xw2.grad, xw1.grad, rtol=1e-4, atol=1e-4)
        _ = pickle.loads(pickle.dumps(wm))
        assert restore_gmoe_model(wm) == 1


def test_v4_route_trust_nan_zero_grad_fast_combine_and_opt_ddp():
    """#1714 #3a, #1716 #1, #2, #4, #5: _neg_view, route trust/bounds, zero-grad NaN, fast_combine autograd, BF16-live master, ZeRO-1 & DDP overlap."""
    from gmoe_fast.fast_expert_ops import fast_combine
    from gmoe_fast import create_fast_video_optimizer, estimate_8xb300_scaling

    torch.manual_seed(7)

    # 1. _neg_view() (is_neg()) materialization (#1714 #3a)
    x_pos = torch.randn(6, 16, requires_grad=True)
    x_neg = x_pos._neg_view()
    rw = torch.randn(2, 4, 8, requires_grad=True)
    nw = torch.ones(16, requires_grad=True)
    r_neg = fused_rmsnorm_grouped_router(x_neg, rw, 2, norm_w=nw, scale=1.4142, allow_tf32=False)
    r_ref = fused_rmsnorm_grouped_router(-x_pos.detach(), rw.detach(), 2, norm_w=nw.detach(), scale=1.4142, allow_tf32=False)
    torch.testing.assert_close(r_neg["z_out"], r_ref["z_out"], rtol=1e-5, atol=1e-5)

    sh_neg = torch.randn(6, 32)._neg_view()
    torch.testing.assert_close(fused_shared_act(sh_neg, act="relu2"), torch.relu(-sh_neg._neg_view()).square(), rtol=1e-5, atol=1e-5)

    # 2. Element-level zero-grad NaN poisoning (#1716 #2a): w2=[[[1, NaN]]], dout=[[1, 0]] -> finite dx & dw1 = 4.0!
    x_nan = torch.tensor([[2.0, 0.0]], dtype=torch.float32, requires_grad=True)
    idx_nan = torch.tensor([[0]], dtype=torch.int32)
    g_nan = torch.tensor([[1.0]], dtype=torch.float32, requires_grad=True)
    w1_nan = torch.tensor([[[1.0, 0.0]]], dtype=torch.float32, requires_grad=True)
    w2_nan = torch.tensor([[[1.0], [float("nan")]]], dtype=torch.float32, requires_grad=True)
    y_nan = fast_expert_ffn(x_nan, idx_nan, g_nan, w1_nan, w2_nan, act="relu2")
    y_nan.backward(torch.tensor([[1.0, 0.0]], dtype=torch.float32))
    assert torch.isfinite(x_nan.grad).all() and abs(float(x_nan.grad[0, 0].item()) - 4.0) < 1e-4
    assert torch.isfinite(w1_nan.grad).all() and abs(float(w1_nan.grad[0, 0, 0].item()) - 8.0) < 1e-4

    # 3. Standalone fast_combine autograd + gate=0 dgate + dout=0 NaN safety (#1716 #2b)
    o_fc = torch.tensor([[2.0, 3.0], [4.0, 5.0]], dtype=torch.float32, requires_grad=True)
    g_fc = torch.tensor([[0.0, 1.0]], dtype=torch.float32, requires_grad=True)
    inv_fc = torch.tensor([0, 1], dtype=torch.int32)
    y_fc = fast_combine(o_fc, g_fc, inv_fc)
    assert y_fc.requires_grad
    y_fc.sum().backward()
    torch.testing.assert_close(g_fc.grad, torch.tensor([[5.0, 9.0]]))

    o_fc_nan = torch.tensor([[float("nan"), 1.0], [2.0, 3.0]], dtype=torch.float32, requires_grad=True)
    g_fc2 = torch.tensor([[1.0, 1.0]], dtype=torch.float32, requires_grad=True)
    y_fc2 = fast_combine(o_fc_nan, g_fc2, inv_fc)
    y_fc2.backward(torch.tensor([[0.0, 1.0]], dtype=torch.float32))
    assert torch.isfinite(g_fc2.grad).all() and torch.isfinite(o_fc_nan.grad).all()

    # 4. Presorted route trust bypass & mismatched inv=[1, 0] (#1716 #1)
    xr_t = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float32, requires_grad=True)
    idx_t = torch.tensor([[0], [1]], dtype=torch.int32)
    gr_t = torch.tensor([[1.0], [1.0]], dtype=torch.float32, requires_grad=True)
    w1_t = torch.tensor([[[3.0, 0.0]], [[0.0, 2.0]]], dtype=torch.float32, requires_grad=True)
    w2_t = torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]]], dtype=torch.float32, requires_grad=True)
    bad_inv_route = {
        "perm": torch.tensor([0, 1], dtype=torch.int64),
        "sorted_tok": torch.tensor([0, 1], dtype=torch.int32),
        "sorted_slot": torch.tensor([0, 0], dtype=torch.int32),
        "inv": torch.tensor([1, 0], dtype=torch.int32),  # Mismatched inv!
        "offs": torch.tensor([1, 2], dtype=torch.int32),
    }
    yr_t = fast_expert_ffn(xr_t, idx_t, gr_t, w1_t, w2_t, act="relu2", presorted_route=bad_inv_route)
    yr_ref = fast_expert_ffn(xr_t.detach(), idx_t, gr_t.detach(), w1_t.detach(), w2_t.detach(), act="relu2")
    torch.testing.assert_close(yr_t, yr_ref, rtol=1e-5, atol=1e-5)

    # 5. BF16-live external fill_(8.0) + lr=0 step does NOT clobber back to 1.0 (#1716 #4a) & FusedBiasUpdate _version bump (#1716 #4c)
    p_bf = nn.Parameter(torch.ones(8, 8, dtype=torch.bfloat16))
    opt_bf = FusedExpertAdamW([p_bf], lr=0.0)
    p_bf.grad = torch.ones_like(p_bf)
    opt_bf.step()
    with torch.no_grad():
        p_bf.fill_(8.0)
    p_bf.grad = torch.ones_like(p_bf)
    opt_bf.step()
    assert torch.all(p_bf == 8.0), f"BF16 live weight clobbered back to {p_bf[0, 0].item()}!"

    m_bu = GroupedMoE(32, 2, 4, 2, 16, bias_rate=0.05)
    _ = m_bu(torch.randn(2, 4, 32))
    v_b0 = m_bu.route_bias._version
    FusedBiasUpdate([m_bu]).step()
    assert m_bu.route_bias._version > v_b0

    # 6. EP8 cost model charges 4 all-to-alls per layer (#1716 #5)
    est = estimate_8xb300_scaling(single_gpu_step_ms=133.3, single_gpu_opt_ms=4.5)
    assert est["ep8_act_comm_mib_per_layer"] >= 600.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_cuda_v4_retain_graph_failed_capture_and_neg_views():
    """#1714 #2, #1716 #2 & #4: RegionalGMoECUDAGraph retain_graph=True, StaticGMoETrainGraph failed capture rollback, & CUDA _neg_view."""
    from gmoe_fast.fast_expert_ops import fast_combine
    from moe_bench.model import GPT, ModelConfig

    torch.manual_seed(11)
    # 1. RegionalGMoECUDAGraph backward(retain_graph=True) followed by reg(x2) before 2nd backward on y1 (#1714 #2)!
    gm = GroupedMoE(64, 2, 8, 2, 32, shared_ffn=32).cuda().train()
    gm_ref = copy.deepcopy(gm).cuda().train()
    accelerate_gmoe_model(gm, FastGMoEConfig(use_bf16_shadows=False))
    accelerate_gmoe_model(gm_ref, FastGMoEConfig(use_bf16_shadows=False))

    x1 = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x1_r = x1.detach().clone().requires_grad_(True)
    x2_r = x2.detach().clone().requires_grad_(True)

    reg = RegionalGMoECUDAGraph(gm, x1, use_bf16_autocast=True, warmup=2, allow_backward=True)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        y1_r = gm_ref(x1_r)
    y1_r.float().sum().backward(retain_graph=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _y2_r = gm_ref(x2_r)
    (3.0 * y1_r.float().sum()).backward()

    y1 = reg(x1)
    y1.float().sum().backward(retain_graph=True)
    assert reg._grad_tape_in_use, "_grad_tape_in_use cleared prematurely under retain_graph=True!"
    _y2 = reg(x2)
    (3.0 * y1.float().sum()).backward()
    torch.testing.assert_close(x1.grad, x1_r.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(gm.proj.weight.grad, gm_ref.proj.weight.grad, rtol=3e-2, atol=3e-2)

    # 2. StaticGMoETrainGraph failed capture rollback preserves stream, zero_grad_in_step, & grads (#1716 #4)!
    cfg = ModelConfig(
        vocab_size=128, d_model=64, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=32, seq_len=16,
        dense_ffn=128, first_moe_layer=0, moe="gmoe", groups=2, num_experts=8, top_k=2, expert_ffn=32, shared_ffn=32,
    )
    m_fail = GPT(cfg).cuda()
    opt_fail = FusedExpertAdamW(list(m_fail.parameters()), lr=1e-3, zero_grad_in_step=False)
    for p in m_fail.parameters():
        p.grad = torch.full_like(p, 7.0)
    orig_stream = torch.cuda.current_stream()

    def _bad_loss_fn(mod, xb, yb):
        _ = int(torch.ones(1, device="cuda").item())  # Illegal host sync during capture!
        return mod(xb, yb)[1]

    xc = torch.randint(0, 128, (2, 16), device="cuda")
    yc = torch.randint(0, 128, (2, 16), device="cuda")
    with pytest.raises(Exception):
        try:
            _ = StaticGMoETrainGraph(m_fail, opt_fail, xc, yc, warmup=0, loss_fn=_bad_loss_fn)
        except TypeError:
            # If loss_fn is not a kwarg, induce sync via forward hook on warmup=0
            hk = m_fail.register_forward_hook(lambda _m, _i, _o: int(torch.ones(1, device="cuda").item()))
            try:
                _ = StaticGMoETrainGraph(m_fail, opt_fail, xc, yc, warmup=0)
            finally:
                hk.remove()
    assert torch.cuda.current_stream() == orig_stream
    assert opt_fail.zero_grad_in_step is False
    for p in m_fail.parameters():
        assert p.grad is not None and torch.all(p.grad == 7.0)

    # 3. CUDA _neg_view() & standalone fast_combine autograd (#1714 #3a, #1716 #2b)
    x_cu = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
    rw_cu = torch.randn(2, 8, 32, device="cuda", dtype=torch.float32)
    r_cu_neg = fused_rmsnorm_grouped_router(x_cu._neg_view(), rw_cu, 2, scale=1.4142)
    r_cu_ref = fused_rmsnorm_grouped_router((-x_cu).contiguous(), rw_cu, 2, scale=1.4142)
    torch.testing.assert_close(r_cu_neg["z_out"], r_cu_ref["z_out"], rtol=1e-2, atol=1e-2)

    o_cu = torch.randn(8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g_cu = torch.zeros(4, 2, device="cuda", dtype=torch.float32, requires_grad=True)
    inv_cu = torch.arange(8, device="cuda", dtype=torch.int32)
    y_fc_cu = fast_combine(o_cu, g_cu, inv_cu)
    assert y_fc_cu.requires_grad
    y_fc_cu.float().sum().backward()
    assert g_cu.grad is not None and torch.isfinite(g_cu.grad).all()


# =============================================================================
# 10. Round-4 Union Regression Suite (#1813, #1815, #1818, #1819)
# =============================================================================


def test_v5_round4_all_auditor_regressions():
    """Verify 100% of Round-4 audit findings (#1813 Groups 1-6, #1815 #1-#3, #1818, #1819 #1-#3)."""
    import functools
    import json
    from torch.utils.checkpoint import checkpoint

    import gmoe_fast as gf_top
    import gmoe_fast.fast_gmoe_module as fgm_top
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE
    from gmoe_fast import (
        AsyncExpertCommOverlap,
        FusedBiasUpdate,
        FusedExpertAdamW,
        FusedShardedExpertAdamW,
        GroupParallelGMoEDispatcher,
        PackedCountsAllReducer,
        SimulatedProcessGroup,
        create_fast_video_optimizer,
        expert_shard_range,
    )
    from gmoe_fast.fast_expert_ops import fast_combine

    torch.manual_seed(2026)

    # 1. Dual-import module identity if repo-root path is importable (#1813 #2c)
    try:
        import gb300_speedup_lab.gmoe_vs_latentmoe.gmoe_fast as gf_repo
        import gb300_speedup_lab.gmoe_vs_latentmoe.gmoe_fast.fast_gmoe_module as fgm_repo

        assert gf_top is gf_repo and fgm_top is fgm_repo
    except ImportError:
        pass

    # 2. T=0 compiled NaN safety across GroupedMoE & VideoGroupedMoE (#1815 #1)
    gm0 = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, aux_coef_base=1e-2).train()
    gm0.zloss_coef = 1e-2
    accelerate_gmoe_model(gm0, FastGMoEConfig(allow_tf32_router=False))
    gm0_c = torch.compile(gm0, backend="aot_eager", fullgraph=True)
    y_gm0 = gm0_c(torch.empty(0, 32, requires_grad=True))
    assert y_gm0.shape == (0, 32) and torch.isfinite(gm0.aux_loss) and float(gm0.aux_loss.detach()) == 0.0

    v_sig = inspect.signature(VideoGroupedMoE.__init__).parameters
    v_zl_kw = {"router_zloss": 1e-2} if "router_zloss" in v_sig else {}
    vm0 = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, aux_coef_base=1e-2, **v_zl_kw).train()
    accelerate_gmoe_model(vm0, FastGMoEConfig(allow_tf32_router=False))
    vm0_c = torch.compile(vm0, backend="aot_eager", fullgraph=True)
    y_vm0 = vm0_c(torch.empty(1, 0, 32, requires_grad=True))
    assert y_vm0.shape == (1, 0, 32) and torch.isfinite(vm0.aux_loss) and float(vm0.aux_loss.detach()) == 0.0

    # 3. Dynamic external set_frame_context & set_valid_frame_mask WITHOUT stale overwrite (#1815 #2)
    #    + unmasked compiled backward invoking _fused_rmsnorm_grouped_router_bwd_op (#1815 #3)
    #    + FX/Inductor DCE dead-output preservation & NORM_NONE BF16 masked parity (#1813 #1c)!
    if hasattr(vm0, "set_valid_frame_mask"):
        vm_dyn = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, frame_subset_m=3, aux_coef_base=1e-2, **v_zl_kw).train()
        vm_dyn_ref = copy.deepcopy(vm_dyn).train()
        accelerate_gmoe_model(vm_dyn, FastGMoEConfig(allow_tf32_router=False))
        vm_dyn_c = torch.compile(vm_dyn, backend="aot_eager", fullgraph=True)

        xd1 = torch.randn(1, 8, 32, requires_grad=True)
        xd1_r = xd1.detach().clone().requires_grad_(True)
        vm_dyn.set_frame_context(num_frames=2, num_prefix=0)
        vm_dyn_ref.set_frame_context(num_frames=2, num_prefix=0)
        vm_dyn.set_valid_frame_mask(torch.tensor([[True, False]]))
        vm_dyn_ref.set_valid_frame_mask(torch.tensor([[True, False]]))
        ya = vm_dyn_c(xd1)
        ya_r = vm_dyn_ref(xd1_r)
        torch.testing.assert_close(ya, ya_r, rtol=1e-4, atol=1e-4)

        xd2 = torch.randn(1, 8, 32, requires_grad=True)
        xd2_r = xd2.detach().clone().requires_grad_(True)
        vm_dyn.set_frame_context(num_frames=4, num_prefix=0)
        vm_dyn_ref.set_frame_context(num_frames=4, num_prefix=0)
        vm_dyn.set_valid_frame_mask(torch.tensor([[True, True, False, True]]))
        vm_dyn_ref.set_valid_frame_mask(torch.tensor([[True, True, False, True]]))
        yb = vm_dyn_c(xd2)
        yb_r = vm_dyn_ref(xd2_r)
        torch.testing.assert_close(yb, yb_r, rtol=1e-4, atol=1e-4)
        assert yb[:, 4:6].abs().max().item() == 0.0

        hit_fast_bwd = [0]
        orig_bwd_op = fgm_top._fused_rmsnorm_grouped_router_bwd_op

        def _spy_bwd(*a, **kw):
            hit_fast_bwd[0] += 1
            return orig_bwd_op(*a, **kw)

        fgm_top._fused_rmsnorm_grouped_router_bwd_op = _spy_bwd
        try:
            vm_dyn.set_valid_frame_mask(None)
            xd3 = torch.randn(1, 8, 32, requires_grad=True)
            yc3 = vm_dyn_c(xd3)
            (yc3.sum() + vm_dyn.aux_loss).backward()
            assert hit_fast_bwd[0] >= 1
        finally:
            fgm_top._fused_rmsnorm_grouped_router_bwd_op = orig_bwd_op

        # NORM_NONE BF16 masked aux_loss & backward parity (#1813 #1c)
        if "inner_norm" in v_sig:
            vm_nn = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, inner_norm=False, aux_coef_base=5e-2, **v_zl_kw).bfloat16().train()
            vm_nn.router_w = nn.Parameter(vm_nn.router_w.float())
            vm_nn_ref = copy.deepcopy(vm_nn).train()
            accelerate_gmoe_model(vm_nn, FastGMoEConfig(allow_tf32_router=False))
            vm_nn_c = torch.compile(vm_nn, backend="aot_eager", fullgraph=True)
            xnn = torch.randn(1, 6, 32, dtype=torch.bfloat16, requires_grad=True)
            xnn_r = xnn.detach().clone().requires_grad_(True)
            vm_nn.set_frame_context(num_frames=2, num_prefix=0)
            vm_nn_ref.set_frame_context(num_frames=2, num_prefix=0)
            vm_nn.set_valid_frame_mask(torch.tensor([[True, False]]))
            vm_nn_ref.set_valid_frame_mask(torch.tensor([[True, False]]))
            ynn = vm_nn_c(xnn)
            ynn_r = vm_nn_ref(xnn_r)
            torch.testing.assert_close(vm_nn.aux_loss.float(), vm_nn_ref.aux_loss.float(), rtol=1e-4, atol=1e-4)
            (ynn.float().sum() + vm_nn.aux_loss.float()).backward()
            (ynn_r.float().sum() + vm_nn_ref.aux_loss.float()).backward()
            torch.testing.assert_close(vm_nn.router_w.grad, vm_nn_ref.router_w.grad, rtol=1e-3, atol=1e-3)

    # FX / AOT DCE dead-output preservation (#1813 #1c)
    vm_dce = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16).train()
    accelerate_gmoe_model(vm_dce, FastGMoEConfig(allow_tf32_router=False))
    if hasattr(vm_dce, "clear_pending_bias_counts"):
        vm_dce.clear_pending_bias_counts()
    else:
        vm_dce._pending_counts = None
    fn_dce = torch.compile(lambda z: (vm_dce(z), z * 2.0)[1], backend="aot_eager", fullgraph=True)
    _ = fn_dce(torch.randn(1, 4, 32, requires_grad=True))
    assert vm_dce._pending_counts is not None and int(vm_dce._pending_counts.sum()) == 16

    # 4. Eval use_reentrant=True ckpt + fg_weights in-place mutation + hook-fallback single record (#1813 #1b)
    if "fs_selector" in v_sig and hasattr(vm_dce, "set_valid_frame_mask"):
        vm_ck = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, frame_subset_m=3, fs_selector="prompt_blend", aux_coef_base=0.0).eval()
        vm_ck_ref = copy.deepcopy(vm_ck).eval()
        accelerate_gmoe_model(vm_ck, FastGMoEConfig(allow_tf32_router=False))
        q_mut = torch.ones(1, 2, 2)
        vfm_mut = torch.tensor([[True, False]])
        x_ck = torch.randn(1, 4, 32, requires_grad=True)
        x_ck_r = x_ck.detach().clone().requires_grad_(True)
        vm_ck_ref.set_frame_context(num_frames=2, num_prefix=0)
        vm_ck_ref.set_valid_frame_mask(vfm_mut.clone())
        vm_ck_ref.set_prompt_cue(q_mut.clone())
        y_ck_r = vm_ck_ref(x_ck_r)
        y_ck_r.sum().backward()

        vm_ck.set_frame_context(num_frames=2, num_prefix=0)
        vm_ck.set_valid_frame_mask(vfm_mut)
        y_ck = checkpoint(lambda z: vm_ck(z, fg_weights=q_mut), x_ck, use_reentrant=True)
        q_mut.zero_()
        vfm_mut.fill_(True)
        vm_ck.set_frame_context(num_frames=1, num_prefix=0)
        vm_ck.set_valid_frame_mask(None)
        y_ck.sum().backward()
        torch.testing.assert_close(y_ck, y_ck_r, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(x_ck.grad, x_ck_r.grad, rtol=1e-4, atol=1e-4)

        vm_hk = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, aux_coef_base=1e-2).train()
        accelerate_gmoe_model(vm_hk, FastGMoEConfig(allow_tf32_router=False))
        hk = vm_hk.proj.register_forward_hook(lambda _m, _i, o: o)
        try:
            xhk = torch.randn(1, 4, 32, requires_grad=True)
            vm_hk.set_frame_context(num_frames=2, num_prefix=0)
            yhk = checkpoint(vm_hk, xhk, use_reentrant=False)
            if hasattr(vm_hk, "_ckpt_ctx_cache") and hasattr(vm_hk._ckpt_ctx_cache, "_store"):
                for _k, ent in vm_hk._ckpt_ctx_cache._store.items():
                    assert len(ent[0]) == 1
            yhk.sum().backward()
        finally:
            hk.remove()

    # 5. Walnut exact SwiGLU shared, BF16 _router_logits, use_fused_router=False, telemetry, & HOP ckpt (#1813 #2, #1819 #3a)
    try:
        from second_opt.vos.gmoe.layers import VideoGroupedMoE as WalnutVGMoE, gmoe_aux_z_loss_scope
    except Exception:
        WalnutVGMoE = None  # type: ignore[assignment]
    if WalnutVGMoE is not None:
        for act_w in ("relu2", "swiglu"):
            for ufr in (True, False):
                for cap_tel in (False, True):
                    wm = WalnutVGMoE(
                        d_model=32, groups=2, experts_per_group=4, top_k=2, expert_ffn=16, shared_ffn=16,
                        act=act_w, aux_coef=1e-2, router_z_loss_coef=1e-2, use_fused_router=ufr,
                    ).bfloat16().train()
                    wm.router_w = nn.Parameter(wm.router_w.float())
                    wm.capture_router_telemetry = cap_tel
                    wm_ref = copy.deepcopy(wm).train()
                    accelerate_gmoe_model(wm, FastGMoEConfig(allow_tf32_router=False))
                    xw = torch.randn(2, 3, 32, dtype=torch.bfloat16, requires_grad=True)
                    xw_r = xw.detach().clone().requires_grad_(True)
                    with gmoe_aux_z_loss_scope() as a1:
                        yw = wm(xw)
                    with gmoe_aux_z_loss_scope() as a2:
                        yw_r = wm_ref(xw_r)
                    assert (wm.last_pmax is None) == (not cap_tel)
                    torch.testing.assert_close(yw, yw_r, rtol=1e-2, atol=1e-2)
                    torch.testing.assert_close(a1.value(), a2.value(), rtol=1e-3, atol=1e-3)

    # 6. DP @functools.wraps rebinding, multi-root shared submodule, & DP replica cleanup (#1813 #2c, #1819 #3b)
    gm_w = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    accelerate_gmoe_model(gm_w, FastGMoEConfig(allow_tf32_router=False))
    of_w = gm_w.forward

    @functools.wraps(of_w)
    def _wf(inp, *a, **kw):
        return of_w(inp, *a, **kw) * 3.0

    gm_w.forward = _wf  # type: ignore[method-assign]
    rep_w = gm_w._replicate_for_data_parallel()
    rep_w._parameters = {k: (None if v is None else v.detach().clone()) for k, v in gm_w._parameters.items()}
    rep_w._modules = {k: copy.deepcopy(v) for k, v in gm_w._modules.items()}
    for p in rep_w.parameters():
        p.data.mul_(2.0)
    xt_w = torch.randn(2, 3, 32)
    assert not torch.allclose(gm_w(xt_w), rep_w(xt_w))
    restore_gmoe_model(gm_w)
    assert not getattr(rep_w, "_gmoe_fast_patched", False)

    shared_m = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    r1 = nn.Sequential(shared_m)
    r2 = nn.Sequential(shared_m)
    accelerate_gmoe_model(r1)
    accelerate_gmoe_model(r2)
    restore_gmoe_model(r1)
    assert getattr(shared_m, "_gmoe_fast_patched", False)
    restore_gmoe_model(r2)
    assert not getattr(shared_m, "_gmoe_fast_patched", False)

    # 7. Route trust inference_mode bypass (#1813 #3a), non-canonical strides (#1813 #3b), & FP64 autocast (#1813 #3c)
    with torch.inference_mode():
        rr_inf = fused_rmsnorm_grouped_router(torch.randn(4, 16), torch.randn(2, 4, 8), 2, compute_sort=True, allow_tf32=False)
        if "sorted_tok" in rr_inf:
            rr_inf["sorted_tok"].fill_(0)
    if "sorted_tok" in rr_inf:
        x_inf_t = torch.randn(8, 8, requires_grad=True)
        idx_inf = rr_inf["flat_idx"].clone()
        g_inf = rr_inf["gate"].clone().detach().requires_grad_(True)
        w1_inf = torch.randn(8, 16, 8, requires_grad=True)
        w2_inf = torch.randn(8, 8, 8, requires_grad=True)
        y_inf = fast_expert_ffn(x_inf_t, idx_inf, g_inf, w1_inf, w2_inf, act="swiglu", presorted_route=rr_inf)
        y_inf_ref = fast_expert_ffn(x_inf_t.detach(), idx_inf, g_inf.detach(), w1_inf.detach(), w2_inf.detach(), act="swiglu")
        torch.testing.assert_close(y_inf, y_inf_ref, rtol=1e-4, atol=1e-4)

    x_nc = torch.randn(4, 32)[:, ::2]  # stride(-1) == 2!
    rw_nc = torch.randn(2, 4, 16)[:, :, ::2]
    r_nc = fused_rmsnorm_grouped_router(x_nc, rw_nc, 2, allow_tf32=False)
    r_nc_ref = fused_rmsnorm_grouped_router(x_nc.contiguous(), rw_nc.contiguous(), 2, allow_tf32=False)
    torch.testing.assert_close(r_nc["gate"], r_nc_ref["gate"], rtol=1e-5, atol=1e-5)

    o_nc = torch.randn(4, 16)[:, ::2].requires_grad_(True)
    g_nc = torch.rand(2, 4)[:, ::2].requires_grad_(True)
    inv_nc = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    y_cb_nc = fast_combine(o_nc, g_nc, inv_nc)
    y_cb_ref = fast_combine(o_nc.detach().contiguous(), g_nc.detach().contiguous(), inv_nc)
    torch.testing.assert_close(y_cb_nc, y_cb_ref, rtol=1e-5, atol=1e-5)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        z64 = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
        rw64 = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
        r64 = fused_rmsnorm_grouped_router(z64, rw64, 2, allow_tf32=False)
        assert r64["z_out"].dtype == torch.float64 and r64["gate"].dtype == torch.float64
        h64 = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
        assert fused_shared_act(h64, act="swiglu").dtype == torch.float64

    # 8. Optimizer load_state_dict tensor step, empty ZeRO-1 tail shard, FusedBiasUpdate rate=0, & wd=0 (#1813 #4a-#4c)
    p_ls = nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
    opt_ls = FusedExpertAdamW([p_ls], lr=1e-2)
    p_ls.grad = torch.ones_like(p_ls)
    opt_ls.step()
    sd_ls = opt_ls.state_dict()
    for st_v in sd_ls["state"].values():
        st_v["step"] = torch.tensor(5, dtype=torch.int64)
    opt_ls2 = FusedExpertAdamW([p_ls], lr=1e-2)
    opt_ls2.load_state_dict(sd_ls)
    p_ls.grad = torch.ones_like(p_ls)
    opt_ls2.step()

    pg4 = SimulatedProcessGroup(world_size=4)

    def _run_tail_shard(rank: int, pg):
        torch.manual_seed(99)
        p_e = nn.Parameter(torch.ones(2, 4, 4, dtype=torch.float32))  # E=2 < world_size=4 -> ranks 2,3 empty!
        p_e._gmoe_is_expert = True  # type: ignore[attr-defined]
        opt_sh = FusedShardedExpertAdamW([p_e], lr=1e-2, rank=rank, world_size=4, process_group=pg, max_grad_norm=1.0)
        p_e.grad = torch.ones_like(p_e)
        opt_sh.step()
        return p_e.detach().clone()

    sh_outs = pg4.run_all_ranks(_run_tail_shard)
    torch.testing.assert_close(sh_outs[0], sh_outs[2], rtol=1e-5, atol=1e-5)

    m_br0 = GroupedMoE(32, 2, 4, 2, 16, bias_rate=0.0)
    _ = m_br0(torch.randn(2, 3, 32))
    v_br0 = m_br0.route_bias._version
    FusedBiasUpdate([m_br0]).step()
    assert m_br0.route_bias._version == v_br0

    m_wd0 = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    accelerate_gmoe_model(m_wd0)
    opt_wd0 = create_fast_video_optimizer(m_wd0, lr=1e-3, weight_decay=0.0)
    assert all(float(pg["weight_decay"]) == 0.0 for pg in opt_wd0.param_groups)

    # 9. Comm overlap FP32 comm_dtype + BF16-live ZeRO-1 prefetch + PackedCountsAllReducer + GroupParallel (#1813 #5a-#5d)
    pg2 = SimulatedProcessGroup(world_size=2)

    def _run_comm_fp32_and_bf16_ag(rank: int, pg):
        torch.manual_seed(77)
        gm_c = GroupedMoE(16, 2, 2, 1, 8, shared_ffn=0).bfloat16().train()
        gm_c.router_w = nn.Parameter(gm_c.router_w.float())
        accelerate_gmoe_model(gm_c, FastGMoEConfig(use_bf16_shadows=False, allow_tf32_router=False))
        # Diverge off-shard live weights on rank 0 vs rank 1, then populate true shard via prefetch!
        with torch.no_grad():
            e0, e1 = expert_shard_range(4, rank, 2)
            full_w1 = gm_c.experts.w1.detach().clone()
            gm_c.experts.w1.zero_()
            gm_c.experts.w1[e0:e1].copy_(full_w1[e0:e1])
        comm = AsyncExpertCommOverlap([gm_c.experts.w1], rank=rank, world_size=2, process_group=pg, mode="zero1", comm_dtype=torch.bfloat16)
        comm.prefetch_all_weights()
        comm.wait_weight_prefetch(gm_c.experts.w1)
        x_in = torch.ones(2, 16, dtype=torch.bfloat16, requires_grad=True)
        y_out = gm_c(x_in)
        comm.remove_hooks()
        return y_out.detach().float()

    ag_outs = pg2.run_all_ranks(_run_comm_fp32_and_bf16_ag)
    torch.testing.assert_close(ag_outs[0], ag_outs[1], rtol=1e-3, atol=1e-3)

    # PackedCountsAllReducer heterogeneous (G, N) + zero stale padding (#1813 #5b)
    m_het1 = GroupedMoE(16, 2, 4, 1, 8, bias_rate=0.05)
    m_het2 = GroupedMoE(16, 4, 2, 1, 8, bias_rate=0.05)
    _ = m_het1(torch.randn(3, 16))
    _ = m_het2(torch.randn(3, 16))
    pcar = PackedCountsAllReducer([m_het1, m_het2], process_group=None)
    pcar._packed_buf.fill_(999999)
    c1_orig = m_het1.last_counts.clone()
    c2_orig = m_het2.last_counts.clone()
    pcar.pack_and_launch()
    pcar.wait_and_unpack()
    assert torch.equal(m_het1.last_counts, c1_orig) and torch.equal(m_het2.last_counts, c2_orig)

    # GroupParallelGMoEDispatcher autograd across ranks (#1813 #5d)
    def _run_gp_bwd(rank: int, pg):
        torch.manual_seed(55)
        disp_gp = GroupParallelGMoEDispatcher(total_groups=4, rank=rank, world_size=2, process_group=pg)
        xgp = torch.randn(3, 4, 8, requires_grad=True)
        y_loc = disp_gp.slice_local_groups(xgp) * (2.0 if rank == 0 else 3.0)
        y_full = disp_gp.gather_group_outputs(y_loc)
        loss = (y_full[:, :2].sum() * 5.0) + (y_full[:, 2:].sum() * 7.0)
        loss.backward()
        return xgp.grad.detach().clone()

    gp_grads = pg2.run_all_ranks(_run_gp_bwd)
    assert gp_grads[0] is not None and torch.allclose(gp_grads[0][:, :2], torch.full((3, 2, 8), 10.0))
    assert torch.allclose(gp_grads[1][:, 2:], torch.full((3, 2, 8), 21.0))

    # 10. bench_gmoe_fast_e2e.py --dry-run emits valid JSON on stdout (#1813 #6b, #1818)
    bench_py = os.path.join(ROOT, "bench", "bench_gmoe_fast_e2e.py")
    proc = subprocess.run([sys.executable, bench_py, "--dry-run"], capture_output=True, text=True, check=True)
    parsed_dry = json.loads(proc.stdout)
    assert isinstance(parsed_dry, dict) and parsed_dry.get("dry_run") is True

    # 11. Shallow copy.copy(mod), restore_gmoe_model(copy.copy(mod)), & independent DP replica re-rooting (#1857 #5a, #1858 #3)
    gm_src = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16).eval()
    accelerate_gmoe_model(gm_src)
    gm_sh = copy.copy(gm_src)
    gm_sh.merge = nn.Linear(32, 32, bias=False)
    nn.init.zeros_(gm_sh.merge.weight)
    if gm_sh.shared is not None:
        gm_sh.shared = copy.deepcopy(gm_sh.shared)
        nn.init.zeros_(gm_sh.shared.fc2.weight)
    x_sh = torch.randn(1, 3, 32)
    assert torch.all(gm_sh(x_sh) == 0.0)
    assert not torch.all(gm_src(x_sh) == 0.0)
    restore_gmoe_model(gm_sh)
    assert getattr(gm_src, "_gmoe_fast_patched", False) is True
    assert getattr(gm_src.forward, "_active", False) is True
    rep_ind = gm_src._replicate_for_data_parallel()
    accelerate_gmoe_model(rep_ind)
    rep_ind2 = rep_ind._replicate_for_data_parallel()
    restore_gmoe_model(gm_src)
    assert getattr(rep_ind, "_gmoe_fast_patched", False) is True
    assert getattr(rep_ind.forward, "_active", False) is True
    assert getattr(rep_ind2.forward, "_active", False) is True
    # Chained DP replica GC: rep1 -> rep2; del rep1; gc.collect(); restore(rep_ind) reaches rep2 (#1860 #5a)
    import gc

    rep_c1 = rep_ind._replicate_for_data_parallel()
    rep_c2 = rep_c1._replicate_for_data_parallel()
    del rep_c1
    gc.collect()
    restore_gmoe_model(rep_ind)
    assert getattr(rep_c2, "_gmoe_fast_patched", False) is False
    assert getattr(rep_c2.forward, "_active", False) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_cuda_v5_round4_all_auditor_regressions():
    """CUDA Round-4 regressions: 0 host syncs on compiled VideoGroupedMoE, saved_tensors_hooks, inference_mode, & GA=GB=False wgrad."""
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE
    from gmoe_fast.fast_expert_ops import fast_combine

    torch.manual_seed(303)

    # 1. Zero CUDA host syncs during torch.compile(VideoGroupedMoE) fwd+bwd (masked & unmasked, #1813 #1a, #1815 #3)!
    v_sig = inspect.signature(VideoGroupedMoE.__init__).parameters
    v_zl_kw = {"router_zloss": 1e-2} if "router_zloss" in v_sig else {}
    vm_cu = VideoGroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, frame_subset_m=4, aux_coef_base=1e-2, **v_zl_kw).cuda().bfloat16().train()
    vm_cu.router_w = nn.Parameter(vm_cu.router_w.float())
    accelerate_gmoe_model(vm_cu)
    vm_cu_c = torch.compile(vm_cu, backend="aot_eager", fullgraph=True)

    for use_vfm in (False, True):
        if hasattr(vm_cu, "set_frame_context"):
            vm_cu.set_frame_context(num_frames=2, num_prefix=0)
        if hasattr(vm_cu, "set_valid_frame_mask"):
            vm_cu.set_valid_frame_mask(torch.tensor([[True, False]], device="cuda") if use_vfm else None)
        xc_w = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        # Warmup once before sync debug mode
        yw_0 = vm_cu_c(xc_w)
        (yw_0.float().sum() + vm_cu.aux_loss.float()).backward()
        vm_cu.zero_grad(set_to_none=True)

        xc_s = torch.randn(1, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        prev_sync = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            ys = vm_cu_c(xc_s)
            (ys.float().sum() + vm_cu.aux_loss.float()).backward()
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync)

    # 2. RegionalGMoECUDAGraph under saved_tensors_hooks / save_on_cpu & inference_mode (#1813 #6a, #1819 #2)!
    gm_cg = GroupedMoE(64, 2, 8, 2, 32, shared_ffn=32).cuda().train()
    accelerate_gmoe_model(gm_cg, FastGMoEConfig(use_bf16_shadows=False))
    xg1 = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reg_cg = RegionalGMoECUDAGraph(gm_cg, xg1, use_bf16_autocast=True, warmup=2, allow_backward=True)
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        yg_cpu_hook = reg_cg(xg1)
    yg_cpu_hook.float().sum().backward()
    assert xg1.grad is not None and torch.isfinite(xg1.grad).all()

    with torch.inference_mode():
        xg_inf = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16)
        yg_inf = reg_cg(xg_inf)
        assert yg_inf.shape == (2, 8, 64) and torch.isfinite(yg_inf).all()

    # 3. Non-canonical CUDA strides + transposed weights on epilogue & GA=False/GB=False wgrad (#1813 #3b, #1819 #1a, #1819 #1b)!
    yr_nc = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)[:, ::2].requires_grad_(True)
    sa_nc = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)[:, ::2].requires_grad_(True)
    wm_t = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16).t().requires_grad_(True)
    ws_t = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16).t().requires_grad_(True)
    out_dk = fused_merge_shared_fc2(yr_nc, sa_nc, wm_t, ws_t)
    out_dk_fp32_ref = (
        F.linear(yr_nc.detach().float().contiguous(), wm_t.detach().float().contiguous())
        + F.linear(sa_nc.detach().float().contiguous(), ws_t.detach().float().contiguous())
    ).to(torch.bfloat16)
    torch.testing.assert_close(out_dk, out_dk_fp32_ref, rtol=1.6e-2, atol=2e-2)
    out_dk.float().sum().backward()
    assert wm_t.grad is not None and ws_t.grad is not None

    # 4. allow_mutation_on_saved_tensors preserved across in-place last_counts buffer update!
    gm_am = GroupedMoE(64, 2, 8, 2, 32, shared_ffn=32).cuda().train()
    accelerate_gmoe_model(gm_am)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _ = gm_am(torch.randn(1, 4, 64, device="cuda", dtype=torch.bfloat16))
        c0_val = gm_am.last_counts.clone().float()
        probe_am = torch.ones_like(c0_val, requires_grad=True)
        with torch.autograd.graph.allow_mutation_on_saved_tensors():
            loss_am = (probe_am * gm_am.last_counts).sum()
            _ = gm_am(torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16))
            loss_am.backward()
    torch.testing.assert_close(probe_am.grad, c0_val, rtol=0, atol=0)

    o_cu_nc = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)[:, ::2].requires_grad_(True)
    g_cu_nc = torch.rand(4, 4, device="cuda", dtype=torch.float32)[:, ::2].requires_grad_(True)
    inv_cu_nc = torch.arange(8, device="cuda", dtype=torch.int32)
    y_cb_cu = fast_combine(o_cu_nc, g_cu_nc, inv_cu_nc)
    y_cb_cu.float().sum().backward()
    assert o_cu_nc.grad is not None and g_cu_nc.grad is not None

    # GA=False, GB=False wgrad (x & gate frozen, only w1 & w2 require grad; #1819 #1b)!
    x_frz = torch.randn(256, 64, device="cuda", dtype=torch.bfloat16, requires_grad=False)
    idx_frz = torch.randint(0, 4, (256, 2), device="cuda", dtype=torch.int32)
    g_frz = torch.rand(256, 2, device="cuda", dtype=torch.float32, requires_grad=False)
    w1_tr = torch.randn(4, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2_tr = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_frz = fast_expert_ffn(x_frz, idx_frz, g_frz, w1_tr, w2_tr, act="swiglu")
    y_frz.float().sum().backward()
    assert w1_tr.grad is not None and w2_tr.grad is not None
    assert torch.isfinite(w1_tr.grad).all() and torch.isfinite(w2_tr.grad).all()


class _CustomReduceGroupedMoE(GroupedMoE):
    reduce_log: list[int] = []

    def __reduce_ex__(self, proto: int = 4):
        type(self).reduce_log.append(int(proto))
        return super().__reduce_ex__(proto)


class _NoneStateGroupedMoE(GroupedMoE):
    def __getstate__(self):
        return None


def test_cpu_subclass_reduce_ex_none_state_and_multiroot_deepcopy_pickle():
    import pickle

    # 1. Subclass class-level __reduce_ex__ honored on copy.copy, deepcopy, and pickle (#1881 #2a, #1884 #6a)
    _CustomReduceGroupedMoE.reduce_log.clear()
    cm = _CustomReduceGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    accelerate_gmoe_model(cm)
    cp_cm = copy.copy(cm)
    assert len(_CustomReduceGroupedMoE.reduce_log) == 1
    assert cp_cm._gmoe_fast_patched is True and cp_cm.forward is not cm.forward
    _ = pickle.loads(pickle.dumps(cm))
    assert len(_CustomReduceGroupedMoE.reduce_log) >= 2
    _ = copy.deepcopy(cm)
    assert len(_CustomReduceGroupedMoE.reduce_log) >= 3
    restore_gmoe_model(cp_cm)
    assert getattr(cm, "_gmoe_fast_patched", False) is True

    # 2. Subclass __getstate__ -> None leaves zero '__setstate__' leak on copy.copy (#1881 #2b)
    nm = _NoneStateGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    accelerate_gmoe_model(nm)
    nm_cp = copy.copy(nm)
    assert "__setstate__" not in nm_cp.__dict__

    # 3. Multi-root deepcopy((rB, rA)) & pickle((rB, rA)) + DP replica pickle + repeated child restore (#1880 #2, #1882 #6a/6b/7b, #1884 #6b)
    shared_m = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    r_a = nn.Sequential(shared_m)
    r_b = nn.Sequential(shared_m)
    accelerate_gmoe_model(r_a, FastGMoEConfig(use_fused_router=False))
    accelerate_gmoe_model(r_b, FastGMoEConfig(use_fused_router=True))

    rb_dc, ra_dc = copy.deepcopy((r_b, r_a))
    assert rb_dc[0] is ra_dc[0]
    assert rb_dc[0].forward._cfg.use_fused_router is True
    restore_gmoe_model(ra_dc)
    assert getattr(rb_dc[0], "_gmoe_fast_patched", False) is True
    restore_gmoe_model(rb_dc)
    assert getattr(rb_dc[0], "_gmoe_fast_patched", False) is False

    rb_pk, ra_pk = pickle.loads(pickle.dumps((r_b, r_a)))
    restore_gmoe_model(rb_pk)
    assert getattr(ra_pk[0], "_gmoe_fast_patched", False) is True
    restore_gmoe_model(ra_pk)
    assert getattr(ra_pk[0], "_gmoe_fast_patched", False) is False

    # Repeated restore_gmoe_model(child) must never strip live parent (#1882 #7b)
    p_m = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    parent = nn.Sequential(p_m)
    accelerate_gmoe_model(parent)
    accelerate_gmoe_model(p_m)
    restore_gmoe_model(p_m)
    restore_gmoe_model(p_m)
    assert getattr(p_m, "_gmoe_fast_patched", False) is True
    rep_dp = p_m._replicate_for_data_parallel()
    rep_unpk = pickle.loads(pickle.dumps(rep_dp))
    assert getattr(rep_unpk, "_gmoe_fast_patched", False) is True
    restore_gmoe_model(parent)
    assert getattr(p_m, "_gmoe_fast_patched", False) is False
    assert getattr(rep_dp, "_gmoe_fast_patched", False) is False


# =============================================================================
# 11. Round-5 Union Regression Suite (#1900, #1901, #1891, #1953)
# =============================================================================


def _run_round5_faketensor_and_dynamo_proxy_checks():
    """Verify 0 autograd.Function subclasses override apply (#1953) and 0 SIGABRT on cuda:1 FakeTensor (#1891)."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from gmoe_fast import cudagraph_runner as cgr
    from gmoe_fast import ddp_ep_overlap as deo
    from gmoe_fast import fast_expert_ops as feo
    from gmoe_fast import fast_gmoe_module as fgm
    from gmoe_fast import fused_epilogue as fe
    from gmoe_fast import fused_expert_opt as fopt
    from gmoe_fast import fused_router_prologue as frp

    for mod in (cgr, deo, feo, fgm, fe, fopt, frp):
        for _name, obj in vars(mod).items():
            if isinstance(obj, type) and issubclass(obj, torch.autograd.Function) and obj is not torch.autograd.Function:
                assert "apply" not in obj.__dict__, f"{mod.__name__}.{obj.__name__} overrides apply() (#1953)!"

    # #1953: Python 3.13 + PyTorch Dynamo compilation across autograd proxies
    m_p = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    s_p = m_p.detach().to(torch.bfloat16)
    y_sh = torch.compile(lambda a, b: fgm._UseBF16ShadowFn.apply(a, b), backend="aot_eager", fullgraph=True)(m_p, s_p)
    y_sh.float().sum().backward()
    assert m_p.grad is not None

    pg1 = deo.SimulatedProcessGroup(world_size=1)
    x_a2a = torch.randn(1, 3, 2, 4, requires_grad=True)
    y_a2a = torch.compile(
        lambda a: deo._GroupParallelAllToAllFn.apply(a, pg1._ranks[0]), backend="aot_eager", fullgraph=False
    )(x_a2a)
    y_a2a.sum().backward()
    assert x_a2a.grad is not None

    x_va2a = torch.randn(3, 2, 4, requires_grad=True)
    y_va2a = torch.compile(
        lambda a: deo._GroupParallelVarAllToAllFn.apply(a, pg1._ranks[0], [3], [3]),
        backend="aot_eager",
        fullgraph=False,
    )(x_va2a)
    y_va2a.sum().backward()
    assert x_va2a.grad is not None

    if hasattr(fe, "_HorizontalProjSharedFn"):
        xh_c = torch.randn(4, 16, requires_grad=True)
        wp_c = torch.randn(16, 16, requires_grad=True)
        ws_c = torch.randn(16, 16, requires_grad=True)
        zp_c, sp_c = torch.compile(
            lambda a, b, c: fe._HorizontalProjSharedFn.apply(a, b, c), backend="aot_eager", fullgraph=True
        )(xh_c, wp_c, ws_c)
        (zp_c.sum() + sp_c.sum()).backward()
        assert xh_c.grad is not None and wp_c.grad is not None and ws_c.grad is not None

    # #1891: FakeTensor(device="cuda:1", requires_grad=True) both INSIDE and OUTSIDE FakeTensorMode!
    with FakeTensorMode():
        fk_m = torch.randn(4, 8, device="cuda:1", dtype=torch.float32, requires_grad=True)
        fk_s = torch.randn(4, 8, device="cuda:1", dtype=torch.bfloat16)
        fk_a2a = torch.randn(2, 3, 2, 4, device="cuda:1", dtype=torch.bfloat16, requires_grad=True)
        fk_va2a = torch.randn(6, 2, 4, device="cuda:1", dtype=torch.bfloat16, requires_grad=True)
        fk_x = torch.randn(4, 16, device="cuda:1", dtype=torch.bfloat16, requires_grad=True)
        fk_w1 = torch.randn(16, 16, device="cuda:1", dtype=torch.bfloat16, requires_grad=True)
        fk_w2 = torch.randn(16, 16, device="cuda:1", dtype=torch.bfloat16, requires_grad=True)

        _ = fgm._UseBF16ShadowFn.apply(fk_m, fk_s)
        _ = deo._GroupParallelAllToAllFn.apply(fk_a2a, None)
        _ = deo._GroupParallelVarAllToAllFn.apply(fk_va2a, None, [2, 4], [3, 3])
        _ = cgr._RegionalAutogradFn.apply(None, fk_va2a, fk_m)
        if hasattr(fe, "_HorizontalProjSharedFn"):
            _ = fe._HorizontalProjSharedFn.apply(fk_x, fk_w1, fk_w2)
        if hasattr(fe, "_SideStreamFork"):
            _ = fe._SideStreamFork.apply(fk_x, None, None, None)
        if hasattr(fe, "_SideStreamJoin"):
            _ = fe._SideStreamJoin.apply(fk_x, None, None, None, None)

    # Also invoke OUTSIDE FakeTensorMode (verifies zero unguarded torch.zeros(device="cuda:1") factory calls!)
    _ = fgm._UseBF16ShadowFn.apply(fk_m, fk_s)
    _ = deo._GroupParallelAllToAllFn.apply(fk_a2a, None)
    o_va2a = deo._GroupParallelVarAllToAllFn.apply(fk_va2a, None, [2, 4], [3, 3])
    o_reg, _ = cgr._RegionalAutogradFn.apply(None, fk_va2a, fk_m)
    assert o_va2a.shape == (6, 2, 4) and o_reg.shape == (6, 2, 4)
    if hasattr(fe, "_HorizontalProjSharedFn"):
        zp_fk, sp_fk = fe._HorizontalProjSharedFn.apply(fk_x, fk_w1, fk_w2)
        assert zp_fk.shape == (4, 16) and sp_fk.shape == (4, 16)
    if hasattr(fe, "_SideStreamFork"):
        _ = fe._SideStreamFork.apply(fk_x, None, None, None)
    if hasattr(fe, "_SideStreamJoin"):
        _ = fe._SideStreamJoin.apply(fk_x, None, None, None, None)


def test_cpu_v6_round5_all_auditor_regressions():
    """Verify 100% of Round-5 dual-audit closures (#1900 1-5, #1901 [P0] + Groups 1-6, #1891, #1953) on CPU."""
    import gc
    import types
    from torch.utils.checkpoint import checkpoint

    import gmoe_fast.fast_gmoe_module as fgm_mod
    from gb300_frontier_archs.moe_video.corrgdn2_moe_ffn import VideoGroupedMoE
    from gmoe_fast import (
        AsyncExpertCommOverlap,
        FusedExpertAdamW,
        FusedShardedExpertAdamW,
        GroupParallelGMoEDispatcher,
        SimulatedProcessGroup,
        expert_shard_range,
    )

    torch.manual_seed(2027)
    _run_round5_faketensor_and_dynamo_proxy_checks()

    # 1. #1900-1: In-place _pending_counts .add_() preserves tensor identity / data_ptr() across eager & compile!
    vm_ip = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16).train()
    accelerate_gmoe_model(vm_ip, FastGMoEConfig(allow_tf32_router=False))
    vm_ip._pending_counts = torch.zeros((2, 4), dtype=torch.int64)
    ptr_ip = vm_ip._pending_counts.data_ptr()
    _ = vm_ip(torch.randn(1, 4, 32))
    assert vm_ip._pending_counts.data_ptr() == ptr_ip and int(vm_ip._pending_counts.sum()) == 16
    vm_ip_c = torch.compile(vm_ip, backend="aot_eager", fullgraph=True)
    _ = vm_ip_c(torch.randn(1, 4, 32))
    assert vm_ip._pending_counts.data_ptr() == ptr_ip and int(vm_ip._pending_counts.sum()) == 32

    # 2. #1900-3 & #1901 [P1-3a]: Compiled VideoGroupedMoE inside checkpoint(use_reentrant=False) never mutates
    #    _gmoe_fast_calls or last_counts during backward recomputation, replays forward frame_context / valid_frame_mask
    #    even when live mod._ctx_* is mutated before backward, and preserves live aux_loss!
    vm_hop = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, aux_coef_base=0.0).train()
    vm_hop_ref = copy.deepcopy(vm_hop).train()
    accelerate_gmoe_model(vm_hop, FastGMoEConfig(allow_tf32_router=False))

    def _compiled_hop_step(inp):
        return checkpoint(vm_hop, inp, use_reentrant=False)

    hop_fn = torch.compile(_compiled_hop_step, backend="aot_eager", fullgraph=True)
    xh = torch.randn(1, 8, 32, requires_grad=True)
    xh_r = xh.detach().clone().requires_grad_(True)
    if hasattr(vm_hop, "set_frame_context") and hasattr(vm_hop, "set_valid_frame_mask"):
        vm_hop.set_frame_context(num_frames=2, num_prefix=0)
        vm_hop.set_valid_frame_mask(torch.tensor([[True, False]]))
        vm_hop_ref.set_frame_context(num_frames=2, num_prefix=0)
        vm_hop_ref.set_valid_frame_mask(torch.tensor([[True, False]]))
    yh = hop_fn(xh)
    yh_r = vm_hop_ref(xh_r)
    calls_after_fwd = int(getattr(vm_hop, "_gmoe_fast_calls", 0))
    assert vm_hop.last_counts is not None
    cnt_snap = vm_hop.last_counts.clone()
    # Mutate live context BEFORE backward (#1900-3)!
    if hasattr(vm_hop, "set_frame_context") and hasattr(vm_hop, "set_valid_frame_mask"):
        vm_hop.set_frame_context(num_frames=4, num_prefix=0)
        vm_hop.set_valid_frame_mask(torch.tensor([[False, True, True, True]]))
    yh.sum().backward()
    yh_r.sum().backward()
    assert int(getattr(vm_hop, "_gmoe_fast_calls", 0)) == calls_after_fwd
    assert torch.equal(vm_hop.last_counts, cnt_snap)
    torch.testing.assert_close(xh.grad, xh_r.grad, rtol=1e-4, atol=1e-4)

    vm_hop_aux = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, aux_coef_base=1e-2).train()
    accelerate_gmoe_model(vm_hop_aux, FastGMoEConfig(allow_tf32_router=False))
    hop_aux_fn = torch.compile(lambda inp: checkpoint(vm_hop_aux, inp, use_reentrant=False), backend="aot_eager", fullgraph=False)
    xha = torch.randn(1, 4, 32, requires_grad=True)
    yha = hop_aux_fn(xha)
    assert isinstance(vm_hop_aux.aux_loss, torch.Tensor) and vm_hop_aux.aux_loss.requires_grad
    (yha.sum() + vm_hop_aux.aux_loss).backward()
    assert xha.grad is not None

    # 3. #1901 [P1-3b]: Empty batch B=0 on CorrGDN2 VideoGroupedMoE(frame_subset_m=3) in eager & compile!
    vm_b0 = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16, frame_subset_m=3, aux_coef_base=1e-2).train()
    accelerate_gmoe_model(vm_b0, FastGMoEConfig(allow_tf32_router=False))
    xb0 = torch.empty(0, 4, 32, requires_grad=True)
    yb0 = vm_b0(xb0)
    assert yb0.shape == (0, 4, 32)
    yb0.sum().backward()
    assert xb0.grad is not None and xb0.grad.shape == (0, 4, 32)
    vm_b0_c = torch.compile(vm_b0, backend="aot_eager", fullgraph=True)
    xb0_c = torch.empty(0, 4, 32, requires_grad=True)
    yb0_c = vm_b0_c(xb0_c)
    assert yb0_c.shape == (0, 4, 32)
    yb0_c.sum().backward()
    assert xb0_c.grad is not None

    # 4. #1900-4: Half-initialized sys.modules entry (_initializing=True) not returned by _get_ready_sys_module
    dummy_key = "_gmoe_test_half_init_mod"
    dummy_m = types.ModuleType(dummy_key)
    dummy_m.__spec__ = types.SimpleNamespace(_initializing=True)  # type: ignore[assignment]
    sys.modules[dummy_key] = dummy_m
    try:
        assert fgm_mod._get_ready_sys_module(dummy_key) is None
        dummy_m.__spec__._initializing = False  # type: ignore[attr-defined]
        assert fgm_mod._get_ready_sys_module(dummy_key) is dummy_m
    finally:
        sys.modules.pop(dummy_key, None)

    # 5. #1900-5 & #1901 [P1-3c]: Root shallow copy, transitive DP replica chain GC, standalone child copy, & _gmoe_is_expert=False!
    gm_child = GroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    gm_child.experts.w1._gmoe_is_expert = False  # type: ignore[attr-defined]
    root_seq = nn.Sequential(gm_child)
    accelerate_gmoe_model(root_seq)
    assert gm_child.experts.w1._gmoe_is_expert is False  # type: ignore[attr-defined]

    cp_root = copy.copy(root_seq)
    restore_gmoe_model(cp_root)
    assert getattr(gm_child, "_gmoe_fast_patched", False) is True

    standalone_child = copy.copy(gm_child)
    rep_a = standalone_child._replicate_for_data_parallel()
    rep_b = rep_a._replicate_for_data_parallel()
    rep_c = rep_b._replicate_for_data_parallel()
    del rep_b
    gc.collect()
    restore_gmoe_model(root_seq)
    # Standalone copy of child stays patched when original parent is restored, until explicitly restored!
    assert getattr(gm_child, "_gmoe_fast_patched", False) is False
    assert getattr(standalone_child, "_gmoe_fast_patched", False) is True
    assert getattr(rep_c, "_gmoe_fast_patched", False) is True
    restore_gmoe_model(standalone_child)
    assert getattr(standalone_child, "_gmoe_fast_patched", False) is False
    assert getattr(rep_c, "_gmoe_fast_patched", False) is False

    # _VIDEO_MOD_REG weakref slot recycling (#1901 [P1-3c(v)])
    vm_reg = VideoGroupedMoE(32, 2, 4, 2, 16, shared_ffn=16)
    accelerate_gmoe_model(vm_reg)
    n_reg_before = len(fgm_mod._VIDEO_MOD_REG)
    for _ in range(4):
        rep_tmp = vm_reg._replicate_for_data_parallel()
        del rep_tmp
    gc.collect()
    assert len(fgm_mod._VIDEO_MOD_REG) == n_reg_before
    restore_gmoe_model(vm_reg)

    # 6. #1901 [P0], [P1-1], [P1-2]: OOB expert idx >= E_w + NaN unused expert row + T=0 router/epilogue + neg-stride router_w!
    x_oob = torch.ones(2, 8, requires_grad=True)
    idx_oob = torch.tensor([[0, 99], [50, 1]], dtype=torch.int32)
    g_oob = torch.tensor([[1.0, 0.0], [0.5, 1.0]], dtype=torch.float32, requires_grad=True)
    w1_oob = torch.ones(3, 16, 8, requires_grad=True)
    with torch.no_grad():
        w1_oob[2].fill_(float("nan"))  # Unused expert 2 has NaN!
    w2_oob = torch.ones(3, 8, 8, requires_grad=True)
    y_oob = fast_expert_ffn(x_oob, idx_oob, g_oob, w1_oob, w2_oob, act="swiglu")
    assert torch.isfinite(y_oob).all()
    y_oob.sum().backward()
    assert torch.isfinite(x_oob.grad).all() and torch.isfinite(w1_oob.grad).all() and torch.isfinite(w2_oob.grad).all()

    r_t0 = fused_rmsnorm_grouped_router(
        torch.empty(0, 16, requires_grad=True), torch.randn(2, 4, 8, requires_grad=True), 2,
        with_stats=True, aux_coef_base=1e-2, allow_tf32=False,
    )
    assert torch.isfinite(r_t0["aux_loss"]) and float(r_t0["aux_loss"].detach()) == 0.0
    assert int(r_t0["counts"].sum()) == 0

    z_ns = torch.randn(5, 16)
    rw_base = torch.randn(2, 4, 8)
    rw_flip = torch.flip(rw_base, dims=[0])  # negative stride(0)!
    r_flip = fused_rmsnorm_grouped_router(z_ns, rw_flip, 2, allow_tf32=False)
    r_contig = fused_rmsnorm_grouped_router(z_ns, rw_flip.contiguous(), 2, allow_tf32=False)
    torch.testing.assert_close(r_flip["gate"], r_contig["gate"], rtol=1e-5, atol=1e-5)

    xt0 = torch.empty(0, 16, requires_grad=True)
    wp0 = torch.randn(16, 16, requires_grad=True)
    ws0 = torch.randn(16, 16, requires_grad=True)
    zp0, sp0 = fused_horizontal_proj_shared_fc1(xt0, wp0, ws0)
    (zp0.sum() + sp0.sum()).backward()
    assert wp0.grad is not None and torch.all(wp0.grad == 0) and ws0.grad is not None and torch.all(ws0.grad == 0)

    # 7. #1900-2, #1901 [P1-4], #1901 [P1-5]: Elementwise BF16->FP32 sync before prefetch, shared-storage clip,
    #    wait_all() idempotency, post-hook grad edit, & uneven GroupParallel all-to-all!
    base_st = torch.ones(16, dtype=torch.float32)
    p_v1 = nn.Parameter(base_st[:8].view(2, 4))
    p_v2 = nn.Parameter(base_st[4:12].view(2, 4))  # Overlaps elements 4..7!
    opt_ov = FusedExpertAdamW([p_v1, p_v2], lr=0.0, max_grad_norm=1.0)
    g_st = torch.ones(16, dtype=torch.float32)
    p_v1.grad = g_st[:8].view(2, 4)
    p_v2.grad = g_st[4:12].view(2, 4)
    opt_ov.step()
    # Overlapping slice 4..7 must be scaled ONCE (not squared)!
    torch.testing.assert_close(p_v1.grad[0], p_v1.grad[1], rtol=1e-5, atol=1e-5)

    pg2 = SimulatedProcessGroup(world_size=2)

    def _run_v6_ddp_opt_checks(rank: int, pg):
        torch.manual_seed(404)
        p_exp = nn.Parameter(torch.ones(4, 4, 4, dtype=torch.bfloat16))
        p_exp._gmoe_is_expert = True  # type: ignore[attr-defined]
        opt_z = FusedShardedExpertAdamW([p_exp], lr=1e-2, rank=rank, world_size=2, process_group=pg)
        p_exp.grad = torch.zeros_like(p_exp)
        opt_z.step()  # Materialize FP32 master_param
        e0, e1 = expert_shard_range(4, rank, 2)
        with torch.no_grad():
            opt_z.state[p_exp]["master_param"].view(-1)[1] = 1.0001  # Sub-BF16 FP32 precision on untouched element!
            p_exp[e0, 0, 0] = 7.5 if rank == 0 else 3.5
        comm = AsyncExpertCommOverlap([p_exp], rank=rank, world_size=2, process_group=pg, mode="zero1")
        comm.prefetch_weight_async(p_exp, opt=opt_z)
        sh = comm.wait_weight_prefetch(p_exp)
        assert float(sh[0, 0, 0]) == 7.5 and float(sh[2, 0, 0]) == 3.5
        assert abs(float(opt_z.state[p_exp]["master_param"].view(-1)[1]) - 1.0001) < 1e-6

        # Post-hook grad mutation + wait_all() idempotency (#1901 [P1-5a, P1-5b])
        loss_e = (p_exp.float() * 4.0).sum()
        loss_e.backward()
        with torch.no_grad():
            p_exp.grad.mul_(0.5)  # Expected grad = 2.0 everywhere!
        comm.wait_all()
        g_after_wait = p_exp.grad[e0:e1].float().clone()
        comm.finish_reduce_scatters()  # Must be idempotent!
        g_after_second = p_exp.grad[e0:e1].float().clone()
        comm.remove_hooks()
        torch.testing.assert_close(g_after_wait, torch.full_like(g_after_wait, 2.0), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(g_after_second, g_after_wait, rtol=1e-5, atol=1e-5)

        # Uneven T_local (T_0=3, T_1=0) in GroupParallelGMoEDispatcher (#1901 [P1-5d])
        disp = GroupParallelGMoEDispatcher(groups=4, gp_size=2, gp_rank=rank, gp_group=pg)
        t_loc = 3 if rank == 0 else 0
        z_in = torch.ones(t_loc, 4, 6, requires_grad=True)
        z_scat = disp.scatter_groups(z_in)
        assert z_scat.shape == (3, 2, 6)
        y_gat = disp.gather_groups(z_scat * (2.0 if rank == 0 else 5.0))
        assert y_gat.shape == (t_loc, 4, 6)
        y_gat.sum().backward()
        return None if rank == 1 else z_in.grad.detach().clone()

    res_v6 = pg2.run_all_ranks(_run_v6_ddp_opt_checks)
    assert res_v6[0] is not None
    torch.testing.assert_close(res_v6[0][:, :2], torch.full((3, 2, 6), 2.0))
    torch.testing.assert_close(res_v6[0][:, 2:], torch.full((3, 2, 6), 5.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_cuda_v6_round5_all_auditor_regressions():
    """Verify Round-5 CUDA closures (#1891 post-CUDA-init cuda:1 FakeTensor, #1953, #1901 [P0], [P1-2], [P1-6])."""
    from torch.utils.checkpoint import checkpoint
    from moe_bench.model import GPT, ModelConfig

    torch.manual_seed(505)
    # Force CUDA context initialization BEFORE running cuda:1 FakeTensor checks (exact #1891 trigger!)
    _ = torch.ones(1, device="cuda")
    _run_round5_faketensor_and_dynamo_proxy_checks()

    # 1. #1901 [P0] CUDA: OOB expert index >= E_w + NaN in unused/gate=0 w1 row -> 0 crash, finite fwd & bwd!
    x_cu = torch.ones(16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx_cu = torch.zeros((16, 2), device="cuda", dtype=torch.int32)
    idx_cu[:, 1] = 99  # OOB >= E_w=4!
    g_cu = torch.ones((16, 2), device="cuda", dtype=torch.float32, requires_grad=True)
    g_cu.data[:, 1] = 0.0
    w1_cu = torch.randn(4, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        w1_cu[3].fill_(float("nan"))  # Unused expert 3 contains NaN!
    w2_cu = torch.randn(4, 64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_cu = fast_expert_ffn(x_cu, idx_cu, g_cu, w1_cu, w2_cu, act="swiglu")
    assert torch.isfinite(y_cu).all()
    y_cu.float().sum().backward()
    assert torch.isfinite(x_cu.grad).all() and torch.isfinite(w2_cu.grad).all()
    assert torch.isfinite(w1_cu.grad[:3]).all() and torch.all(w1_cu.grad[3] == 0)

    # 2. #1901 [P1-2b] CUDA: SharedStreamOverlap with frozen input (x.requires_grad=False) + trainable shared weights!
    gm_sh = GroupedMoE(64, 2, 8, 2, 32, shared_ffn=32).cuda().bfloat16().train()
    gm_sh.router_w = nn.Parameter(gm_sh.router_w.float())
    accelerate_gmoe_model(gm_sh)
    x_frz = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=False)
    y_sh = gm_sh(x_frz)
    y_sh.float().sum().backward()
    assert gm_sh.shared.fc1.weight.grad is not None and gm_sh.shared.fc2.weight.grad is not None

    # 3. #1901 [P1-6b] CUDA: RegionalGMoECUDAGraph inside non-reentrant checkpoint(use_reentrant=False)!
    gm_reg = GroupedMoE(64, 2, 8, 2, 32, shared_ffn=32).cuda().train()
    accelerate_gmoe_model(gm_reg, FastGMoEConfig(use_bf16_shadows=False))
    xr = torch.randn(2, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reg = RegionalGMoECUDAGraph(gm_reg, xr, use_bf16_autocast=True, warmup=2, allow_backward=True)
    yr_ck = checkpoint(reg, xr, use_reentrant=False)
    yr_ck.float().sum().backward()
    assert xr.grad is not None and torch.isfinite(xr.grad).all()
    assert reg._grad_tape_in_use is False

    # 4. #1901 [P1-6a] CUDA: StaticGMoETrainGraph honors external BF16 parameter fill_() before replay!
    cfg = ModelConfig(
        vocab_size=128, d_model=64, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=32, seq_len=16,
        dense_ffn=128, first_moe_layer=0, moe="gmoe", groups=2, num_experts=8, top_k=2, expert_ffn=32, shared_ffn=32,
    )
    m_sg = GPT(cfg).cuda().bfloat16()
    for sub in m_sg.modules():
        if hasattr(sub, "router_w") and isinstance(sub.router_w, nn.Parameter):
            sub.router_w = nn.Parameter(sub.router_w.float())
    opt_sg = FusedExpertAdamW(list(m_sg.parameters()), lr=0.0)
    xb_sg = torch.randint(0, 128, (2, 16), device="cuda")
    yb_sg = torch.randint(0, 128, (2, 16), device="cuda")
    tg = StaticGMoETrainGraph(m_sg, opt_sg, xb_sg, yb_sg, warmup=1)
    p_bf_target = next(p for p in m_sg.parameters() if p.dtype == torch.bfloat16)
    with torch.no_grad():
        p_bf_target.fill_(3.25)
    _ = tg.step(xb_sg, yb_sg)
    assert torch.all(p_bf_target == 3.25)


