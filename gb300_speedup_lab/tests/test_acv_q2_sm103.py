"""Comprehensive CPU + Offline `sm_103a` Spill + Live GB300 Tests for `acv_q2_sm103.py`."""

from __future__ import annotations

import functools
import gc
import multiprocessing as mp
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import second_opt
import second_opt.vos.corr_kernels as ck
from second_opt.vos.models import AllPairsAnchorCostVolumeV2
from gb300_speedup_lab.loss_corr import acv_q2_sm103 as acv


def _fp64_acv_q2_ref(q, k, m0, fg, hfg, hbg, coords, zd, sc, has_dustbin, compute_f_warp, use_cycle, gouts):
    B, T, N, _C = q.shape
    qd = q.detach().to(torch.float64).requires_grad_(True)
    kd = k.detach().to(torch.float64).requires_grad_(True)
    zdd = zd.detach().reshape(1).to(torch.float64).requires_grad_(True)
    scd = sc.detach().reshape(1).to(torch.float64).requires_grad_(True)
    m0d = m0.detach().to(torch.float64)
    cd = coords.detach().to(torch.float64)
    fg_b = (fg != 0).view(B, 1, 1, N)
    bg_b = ~fg_b
    hfg_b = (hfg != 0).view(B, 1, 1)
    hbg_b = (hbg != 0).view(B, 1, 1)

    s = torch.matmul(qd, kd.unsqueeze(1).transpose(-1, -2))
    sim = s * scd
    if has_dustbin:
        ext = torch.cat([sim, zdd.view(1, 1, 1, 1).expand(B, T, N, 1)], dim=-1)
        lse = torch.logsumexp(ext, dim=-1)
        a = torch.exp(sim - lse.unsqueeze(-1))
        pdust = torch.exp(zdd - lse)
    else:
        lse = torch.logsumexp(sim, dim=-1)
        a = torch.exp(sim - lse.unsqueeze(-1))
        pdust = torch.zeros((B, T, N), device=q.device, dtype=torch.float64)

    pw = torch.matmul(a, m0d.unsqueeze(1))
    fw = torch.matmul(a, kd.unsqueeze(1)) if compute_f_warp else qd.new_empty(0)
    uraw = torch.matmul(a, cd)

    sim_fg = sim.masked_fill(~fg_b, -1e30)
    lse_fg = torch.logsumexp(sim_fg, dim=-1)
    a_fg = torch.where(fg_b, torch.exp(sim_fg - lse_fg.unsqueeze(-1)), 0.0)
    ufg = torch.where(hfg_b.unsqueeze(-1), torch.matmul(a_fg, cd), 0.0)

    s_fg_m, _ = s.masked_fill(~fg_b, -1e30).max(dim=-1)
    s_bg_m, _ = s.masked_fill(~bg_b, -1e30).max(dim=-1)
    sfg = torch.where(hfg_b, s_fg_m, 0.0)
    sbg = torch.where(hbg_b, s_bg_m, 0.0)

    if use_cycle:
        lse_col = torch.logsumexp(sim, dim=-2)
        a_rev = torch.exp(sim - lse_col.unsqueeze(-2))
        pcyc = (a * a_rev).sum(dim=-1)
    else:
        pcyc = torch.zeros((B, T, N), device=q.device, dtype=torch.float64)

    dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc = gouts
    loss = (
        (pw * dpw.double()).sum()
        + ((fw * dfw.double()).sum() if compute_f_warp else 0.0)
        + (uraw * duraw.double()).sum()
        + (ufg * dufg.double()).sum()
        + (sfg * dsfg.double()).sum()
        + (sbg * dsbg.double()).sum()
        + (pdust * dpdust.double()).sum()
        + (pcyc * dpcyc.double()).sum()
    )
    loss.backward()
    return (pw, fw, uraw, ufg, sfg, sbg, pdust, pcyc), (qd.grad, kd.grad, zdd.grad, scd.grad)


# =============================================================================
# 1. CPU Lifecycle, Foreign-Wrapper Disarm, Cross-Bundle & Meta FakeTensor
# =============================================================================


def test_cpu_patch_unpatch_lifecycle_and_foreign_wrapper_disarm():
    """Verify idempotent patch, `@functools.wraps` repatch, one-sided wrap, direct drop-in, and GC cleanup."""
    print(f"[test_acv_q2_sm103] second_opt={second_opt.__file__}")
    acv.unpatch_acv_q2_sm103()
    orig_f = ck._acv_q2_fwd_impl
    orig_b = ck._acv_q2_bwd_impl
    try:
        assert acv.patch_acv_q2_sm103() is True
        assert acv.is_patched_acv_q2_sm103(ck._acv_q2_fwd_impl) is True
        assert acv.is_patched_acv_q2_sm103(ck._acv_q2_bwd_impl) is True
        assert acv.patch_acv_q2_sm103() is False
        assert acv.unpatch_acv_q2_sm103() is True
        assert ck._acv_q2_fwd_impl is orig_f
        assert ck._acv_q2_bwd_impl is orig_b
        assert acv.unpatch_acv_q2_sm103() is False

        # `#1614-1`: `@functools.wraps` foreign outer wrapper must NOT be clobbered on `patch -> @wraps -> unpatch -> patch -> unpatch`!
        assert acv.patch_acv_q2_sm103() is True
        disp_f_captured = ck._acv_q2_fwd_impl
        seen = []

        @functools.wraps(disp_f_captured)
        def foreign_f(*a, **kw):
            seen.append("foreign")
            return disp_f_captured(*a, **kw)

        ck._acv_q2_fwd_impl = foreign_f
        assert acv.is_patched_acv_q2_sm103(foreign_f) is False
        assert acv.unpatch_acv_q2_sm103() is True
        assert ck._acv_q2_fwd_impl is foreign_f
        assert ck._acv_q2_bwd_impl is orig_b
        assert acv.is_patched_acv_q2_sm103(disp_f_captured) is False
        assert acv.patch_acv_q2_sm103() is True
        assert acv.unpatch_acv_q2_sm103() is True
        assert ck._acv_q2_fwd_impl is foreign_f
        del disp_f_captured

        # One-sided `@functools.wraps` while active: `patch()` wraps the wrapped side without raising half-patched RuntimeError
        ck._acv_q2_fwd_impl = orig_f
        ck._acv_q2_bwd_impl = orig_b
        assert acv.patch_acv_q2_sm103() is True
        disp_f2 = ck._acv_q2_fwd_impl

        @functools.wraps(disp_f2)
        def foreign_f2(*a, **kw):
            return disp_f2(*a, **kw)

        ck._acv_q2_fwd_impl = foreign_f2
        assert acv.patch_acv_q2_sm103() is True
        assert acv.unpatch_acv_q2_sm103() is True
        assert ck._acv_q2_fwd_impl is foreign_f2
        assert ck._acv_q2_bwd_impl is orig_b
        del disp_f2, foreign_f, foreign_f2

        # `#1614-2`: Direct stateless drop-in `ck._acv_q2_{fwd,bwd}_impl = acv.acv_q2_{fwd,bwd}_sm103` on fallback shapes (no RecursionError)
        stub_calls: list[str] = []
        ck._acv_q2_fwd_impl = lambda *a, **kw: stub_calls.append("fwd") or "stub_fwd_ok"
        ck._acv_q2_bwd_impl = lambda *a, **kw: stub_calls.append("bwd") or ("dq", "dk", "dz", "dsc")
        acv._LAST_CK_MOD = None
        acv._ensure_import_orig(ck)
        ck._acv_q2_fwd_impl = acv.acv_q2_fwd_sm103
        ck._acv_q2_bwd_impl = acv.acv_q2_bwd_sm103
        q0 = torch.zeros((1, 2, 4, 8))
        k0 = torch.zeros((1, 4, 8))
        m00 = torch.zeros((1, 4, 2))
        fg0 = torch.zeros((1, 4), dtype=torch.uint8)
        hf0 = torch.zeros((1,), dtype=torch.uint8)
        co0 = torch.zeros((4, 2))
        s0 = torch.ones((1,))
        assert ck._acv_q2_fwd_impl(q0, k0, m00, fg0, hf0, hf0, co0, s0, s0, True, True, True, True) == "stub_fwd_ok"
        z_pw = torch.zeros((1, 2, 4, 2))
        z_fw = torch.zeros((1, 2, 4, 8))
        z_btn = torch.zeros((1, 2, 4))
        z_idx = torch.zeros((1, 2, 4), dtype=torch.int32)
        assert ck._acv_q2_bwd_impl(
            q0, k0, m00, fg0, hf0, hf0, co0, s0,
            z_pw, z_fw, z_pw, z_pw, z_btn, z_btn, z_btn, z_btn, z_btn, z_idx, z_idx,
            z_pw, z_fw, z_pw, z_pw, z_btn, z_btn, z_btn, z_btn, True, True, True,
        ) == ("dq", "dk", "dz", "dsc")
        assert stub_calls == ["fwd", "bwd"]

        ck._acv_q2_fwd_impl = orig_f
        ck._acv_q2_bwd_impl = orig_b
        acv._LAST_CK_MOD = None
        acv._ensure_import_orig(ck)
        ck._acv_q2_fwd_impl = acv.acv_q2_fwd_sm103
        ck._acv_q2_bwd_impl = acv.acv_q2_bwd_sm103
        assert acv.patch_acv_q2_sm103() is True
        assert acv.unpatch_acv_q2_sm103() is True
        assert ck._acv_q2_fwd_impl is orig_f
        assert ck._acv_q2_bwd_impl is orig_b

        # 300-cycle `WeakKeyDictionary` GC cleanup test
        for _ in range(300):
            assert acv.patch_acv_q2_sm103() is True
            assert acv.unpatch_acv_q2_sm103() is True
        gc.collect()
        assert len(acv._FWD_META) == 0 and len(acv._BWD_META) == 0
    finally:
        ck._acv_q2_fwd_impl = orig_f
        ck._acv_q2_bwd_impl = orig_b
        acv._LAST_CK_MOD = None
        acv._ensure_import_orig(ck)
        acv._FWD_META.clear()
        acv._BWD_META.clear()


def test_cpu_module_forward_backward_meta_and_cross_bundle():
    """Verify CPU fallback, CUDA FakeTensor eligibility & input validation guards, FakeTensorMode (`meta`), and cross-bundle order."""
    torch.manual_seed(11)
    acv.patch_acv_q2_sm103()
    try:
        mod = AllPairsAnchorCostVolumeV2(feat_dim=32, use_dustbin=True, use_dual_softmax_cycle=True)
        phi = torch.randn(2, 3, 4, 4, 32, requires_grad=True)
        pm = (torch.rand(2, 1, 16, 16) > 0.6).float()
        out = mod(phi, pm, compute_f_warp=True)
        (out["dense"].square().mean() + out["occ_stats"].square().mean()).backward()
        assert phi.grad is not None and torch.isfinite(phi.grad).all()

        # `#1616-P1-2`: Explicit shape/device validation raises ValueError before native/upstream launch
        q_v = torch.randn(2, 3, 16, 32)
        k_bad = torch.randn(2, 15, 32)
        m0_v = torch.rand(2, 16, 2)
        fg_v = torch.zeros((2, 16), dtype=torch.uint8)
        hf_v = torch.zeros((2,), dtype=torch.uint8)
        hb_v = torch.ones((2,), dtype=torch.uint8)
        co_v = torch.zeros((16, 2))
        zd_v = torch.tensor([0.2])
        sc_v = torch.tensor([10.0])
        with pytest.raises(ValueError, match="k.shape"):
            acv.acv_q2_fwd_sm103(q_v, k_bad, m0_v, fg_v, hf_v, hb_v, co_v, zd_v, sc_v, True, True, True, True)
        k_v = torch.randn(2, 16, 32)
        pw_v = torch.zeros((2, 3, 16, 2))
        fw_v = torch.zeros((2, 3, 16, 32))
        btn_v = torch.zeros((2, 3, 16))
        idx_v = torch.zeros((2, 3, 16), dtype=torch.int32)
        with pytest.raises(ValueError, match="dpw.shape"):
            acv.acv_q2_bwd_sm103(
                q_v, k_v, m0_v, fg_v, hf_v, hb_v, co_v, sc_v,
                pw_v, fw_v, pw_v, pw_v, btn_v, btn_v, btn_v, btn_v, btn_v, idx_v, idx_v,
                torch.zeros((1,)), fw_v, pw_v, pw_v, btn_v, btn_v, btn_v, btn_v, True, True, True,
            )

        with FakeTensorMode():
            # `#1616-P2-3`: CUDA FakeTensor eligibility checks (valid BF16 vs B=0, BT>65535, >1GiB, float64, float8_*)
            q_cu = torch.empty((2, 4, 64, 192), device="cuda:0", dtype=torch.bfloat16)
            k_cu = torch.empty((2, 64, 192), device="cuda:0", dtype=torch.bfloat16)
            m0_cu = torch.empty((2, 64, 2), device="cuda:0", dtype=torch.float32)
            fg_cu = torch.empty((2, 64), device="cuda:0", dtype=torch.uint8)
            hf_cu = torch.empty((2,), device="cuda:0", dtype=torch.uint8)
            hb_cu = torch.empty((2,), device="cuda:0", dtype=torch.uint8)
            co_cu = torch.empty((64, 2), device="cuda:0", dtype=torch.float32)
            zd_cu = torch.empty((1,), device="cuda:0", dtype=torch.float32)
            sc_cu = torch.empty((1,), device="cuda:0", dtype=torch.float32)
            if acv._HAS_TRITON:
                assert acv._can_use_sm103_acv(
                    q_cu, k_cu, m0_cu, fg_cu, hf_cu, hb_cu, co_cu, sc_cu, torch.bfloat16, z_dust=zd_cu
                )
            assert not acv._can_use_sm103_acv(
                torch.empty((0, 4, 64, 192), device="cuda:0", dtype=torch.bfloat16),
                torch.empty((0, 64, 192), device="cuda:0", dtype=torch.bfloat16),
                torch.empty((0, 64, 2), device="cuda:0"), torch.empty((0, 64), device="cuda:0", dtype=torch.uint8),
                torch.empty((0,), device="cuda:0", dtype=torch.uint8), torch.empty((0,), device="cuda:0", dtype=torch.uint8),
                co_cu, sc_cu, torch.bfloat16,
            )
            assert not acv._can_use_sm103_acv(
                torch.empty((2, 40000, 16, 32), device="cuda:0", dtype=torch.bfloat16),
                torch.empty((2, 16, 32), device="cuda:0", dtype=torch.bfloat16),
                torch.empty((2, 16, 2), device="cuda:0"), torch.empty((2, 16), device="cuda:0", dtype=torch.uint8),
                hf_cu, hb_cu, torch.empty((16, 2), device="cuda:0"), sc_cu, torch.bfloat16,
            )
            with pytest.raises(ValueError, match="gridDim.y"):
                acv.acv_q2_fwd_sm103(
                    torch.empty((2, 40000, 16, 32), device="cuda:0", dtype=torch.bfloat16),
                    torch.empty((2, 16, 32), device="cuda:0", dtype=torch.bfloat16),
                    torch.empty((2, 16, 2), device="cuda:0"), torch.empty((2, 16), device="cuda:0", dtype=torch.uint8),
                    hf_cu, hb_cu, torch.empty((16, 2), device="cuda:0"), zd_cu, sc_cu, True, True, True, True,
                )
            for bad_dt_name in ("float64", "float8_e4m3fn", "float8_e5m2"):
                bad_dt = getattr(torch, bad_dt_name, None)
                if bad_dt is not None:
                    assert not acv._can_use_sm103_acv(
                        q_cu.to(bad_dt), k_cu, m0_cu, fg_cu, hf_cu, hb_cu, co_cu, sc_cu, torch.bfloat16, z_dust=zd_cu
                    )

            a = torch.empty((2, 64, 32), device="meta", dtype=torch.bfloat16)
            b = torch.empty((2, 32, 16), device="meta", dtype=torch.bfloat16)
            y = acv._bmm_fp32_acc(a, b)
            assert y.shape == (2, 64, 16) and y.dtype == torch.float32
            q_m = torch.empty((2, 3, 64, 192), device="meta", dtype=torch.bfloat16)
            k_m = torch.empty((2, 64, 192), device="meta", dtype=torch.bfloat16)
            m0_m = torch.empty((2, 64, 2), device="meta", dtype=torch.float32)
            fg_m = torch.empty((2, 64), device="meta", dtype=torch.uint8)
            hf_m = torch.empty((2,), device="meta", dtype=torch.uint8)
            hb_m = torch.empty((2,), device="meta", dtype=torch.uint8)
            co_m = torch.empty((64, 2), device="meta", dtype=torch.float32)
            zd_m = torch.empty((1,), device="meta", dtype=torch.float32)
            sc_m = torch.empty((1,), device="meta", dtype=torch.float32)
            outs_m = torch.ops.second_opt.anchor_cv_q2_fwd_v1(
                q_m, k_m, m0_m, fg_m, hf_m, hb_m, co_m, zd_m, sc_m, True, True, True, True
            )
            assert outs_m[1].shape == (2, 3, 64, 192) and outs_m[1].dtype == torch.bfloat16
    finally:
        acv.unpatch_acv_q2_sm103()

    try:
        from gb300_speedup_lab.compile_stem import fused_resid_add_and_memset_sm103 as fram
    except Exception:
        fram = None
    if fram is not None and hasattr(fram, "patch_fused_resid_add_and_memset_sm103"):
        dummy_mod = AllPairsAnchorCostVolumeV2(feat_dim=32, use_dustbin=True, use_dual_softmax_cycle=True)
        orig_fn_cls = ck._AnchorCV2Q2Fn
        orig_f, orig_b = ck._acv_q2_fwd_impl, ck._acv_q2_bwd_impl
        try:
            acv.patch_acv_q2_sm103()
            fram.patch_fused_resid_add_and_memset_sm103(dummy_mod)
            assert acv.is_patched_acv_q2_sm103(ck._acv_q2_fwd_impl) is True
            acv.unpatch_acv_q2_sm103()
            fram.unpatch_fused_resid_add_and_memset_sm103(dummy_mod)
            assert ck._AnchorCV2Q2Fn is orig_fn_cls and ck._acv_q2_fwd_impl is orig_f

            fram.patch_fused_resid_add_and_memset_sm103(dummy_mod)
            acv.patch_acv_q2_sm103()
            assert acv.is_patched_acv_q2_sm103(ck._acv_q2_bwd_impl) is True
            fram.unpatch_fused_resid_add_and_memset_sm103(dummy_mod)
            acv.unpatch_acv_q2_sm103()
            assert ck._AnchorCV2Q2Fn is orig_fn_cls and ck._acv_q2_bwd_impl is orig_b
        finally:
            try:
                fram.unpatch_fused_resid_add_and_memset_sm103(dummy_mod)
            except Exception:
                pass
            acv.unpatch_acv_q2_sm103()


# =============================================================================
# 2. Offline `sm_103a` PTXAS Zero-Spill & SMEM Certification (All 5 Kernels)
# =============================================================================


def _compile_and_check_sm103a_spec(
    item: tuple[str, str, dict[str, str], dict[str, object], int, int, str, str]
) -> str | None:
    name, fn_attr, sig, consts, nw, stg, mode, ptxas = item
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    fn = getattr(acv, fn_attr)
    s_mod = dict(sig)
    c_mod = dict(consts)
    if mode in ("eq1_T", "eq1_T_Ndiv16") and "T" in s_mod:
        s_mod["T"] = "constexpr"
        c_mod["T"] = 1
    elif mode == "eq1_N" and "N" in s_mod:
        s_mod["N"] = "constexpr"
        c_mod["N"] = 1
    non_const = [k for k, v in s_mod.items() if v != "constexpr"]
    div16_int_keys = {"N", "s_b_stride", "out_b_stride"}
    if mode in ("div16_all", "eq1_T_Ndiv16"):
        attrs = {(i,): [["tt.divisibility", 16]] for i, k in enumerate(non_const) if s_mod[k].startswith("*") or k in div16_int_keys}
    elif mode == "non16_ptr_Ndiv16":
        attrs = {(i,): [["tt.divisibility", 16]] for i, k in enumerate(non_const) if k in div16_int_keys}
    elif mode != "non16":
        attrs = {(i,): [["tt.divisibility", 16]] for i, k in enumerate(non_const) if s_mod[k].startswith("*")}
    else:
        attrs = {}
    src = ASTSource(fn=fn, signature=s_mod, constexprs=c_mod, attrs=attrs)
    comp = triton.compile(src, target=GPUTarget("cuda", 103, 64), options={"num_warps": nw, "num_stages": stg})
    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as f:
        f.write(comp.asm["ptx"])
        ptx_path = f.name
    cubin_path = ptx_path + ".cubin"
    try:
        smem = int(comp.metadata.shared)
        for extra in ([], ["--regAllocOptLevel=2"]):
            res = subprocess.run(
                [ptxas, "-arch=sm_103a", "-v", *extra, ptx_path, "-o", cubin_path],
                capture_output=True, text=True, check=True,
            )
            out = res.stderr + res.stdout
            m_sp = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", out)
            sp_s, sp_l = (int(m_sp.group(1)), int(m_sp.group(2))) if m_sp else (0, 0)
            if sp_s != 0 or sp_l != 0 or smem > 99 * 1024:
                return f"{name}[{mode},opt={len(extra)}]: spills={sp_s}/{sp_l}B smem={smem}B"
        return None
    finally:
        for p in (ptx_path, cubin_path):
            if os.path.exists(p):
                os.unlink(p)


def test_offline_sm103a_zero_spills_and_smem_all_kernels():
    """Verify ALL 5 `acv_q2_sm103` Triton kernels have `0/0 B` spills (default + `--regAllocOptLevel=2`)."""
    if not acv._HAS_TRITON:
        pytest.skip("Triton not available")
    import triton

    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    if not os.path.exists(ptxas):
        pytest.skip(f"ptxas-blackwell not found at {ptxas}")

    specs: list[tuple[str, str, dict[str, str], dict[str, object], int, int]] = [
        ("lse_col_64x32", "_acv_sm103_lse_col_kernel",
         {"s_ptr": "*fp32", "scale_ptr": "*fp32", "lse_col2_ptr": "*fp32", "N": "i32"},
         {"BLOCK_Q": 64, "BLOCK_K": 32}, 8, 3),
    ]
    for st_ty in ("i64", "i32"):
        specs.append((f"dcol_64x32_{st_ty}", "_acv_sm103_dcol_kernel",
                      {"s_ptr": "*fp32", "scale_ptr": "*fp32", "lse2_ptr": "*fp32", "lse_col2_ptr": "*fp32",
                       "dpcyc_ptr": "*fp32", "D_col_ptr": "*fp32", "s_b_stride": st_ty, "T": "i32", "N": "i32"},
                      {"BLOCK_Q": 64, "BLOCK_K": 32}, 8, 3))
    for hd in (True, False):
        specs.append((f"reduce_scalars_{int(hd)}", "_acv_sm103_reduce_scalars_kernel",
                      {"dz_part_ptr": "*fp32", "dsc_part_ptr": "*fp32", "out_dz_ptr": "*fp32",
                       "out_dsc_ptr": "*fp32", "n_dz": "i32", "n_dsc": "i32"},
                      {"HAS_DUSTBIN": hd, "BLOCK_R": 1024}, 4, 1))

    ndiv16_fwd_specs: list[tuple[str, str, dict[str, str], dict[str, object], int, int]] = []
    for dt in ("*bf16", "*fp16"):
        sig_f = {
            "s_ptr": "*fp32", "m0_ptr": "*fp32", "fg_u8_ptr": "*u8", "has_fg_u8_ptr": "*u8",
            "has_bg_u8_ptr": "*u8", "coords_ptr": "*fp32", "z_dust_ptr": "*fp32", "scale_ptr": "*fp32",
            "lse_col2_ptr": "*fp32", "p_out_ptr": dt, "pw_ptr": "*fp32", "uraw_ptr": "*fp32",
            "ufg_raw_ptr": "*fp32", "sfg_ptr": "*fp32", "sbg_ptr": "*fp32", "pdust_ptr": "*fp32",
            "pcyc_ptr": "*fp32", "lse2_ptr": "*fp32", "lse_fg2_ptr": "*fp32", "fg_idx_ptr": "*i32",
            "bg_idx_ptr": "*i32", "T": "i32", "N": "i32",
        }
        for dust, fw, cyc in ((True, True, True), (False, False, False), (True, True, False), (True, False, True)):
            bq_r = 4 if (fw and cyc) else 8
            bk_r = 64 if (fw and not cyc) else 128
            specs.append((f"fwd_tile_{dt[1:]}_{bq_r}x{bk_r}_{int(dust)}{int(fw)}{int(cyc)}", "_acv_sm103_fwd_tile_kernel", sig_f,
                          {"HAS_DUSTBIN": dust, "COMPUTE_F_WARP": fw, "USE_CYCLE": cyc, "BLOCK_Q": bq_r, "BLOCK_K": bk_r}, 4, 2))
            ndiv16_fwd_specs.append((f"fwd_tile_Ndiv16_{dt[1:]}_8x128_{int(dust)}{int(fw)}{int(cyc)}", "_acv_sm103_fwd_tile_kernel", sig_f,
                                     {"HAS_DUSTBIN": dust, "COMPUTE_F_WARP": fw, "USE_CYCLE": cyc, "BLOCK_Q": 8, "BLOCK_K": 128}, 4, 2))
        for st_ty in ("i64", "i32"):
            sig_b = {
                "s_ptr": "*fp32", "da_fw_ptr": "*fp32", "m0_ptr": "*fp32", "fg_u8_ptr": "*u8",
                "has_fg_u8_ptr": "*u8", "has_bg_u8_ptr": "*u8", "coords_ptr": "*fp32", "scale_ptr": "*fp32",
                "lse2_ptr": "*fp32", "lse_fg2_ptr": "*fp32", "lse_col2_ptr": "*fp32", "fg_idx_ptr": "*i32",
                "bg_idx_ptr": "*i32", "D_row_ptr": "*fp32", "D_fg_ptr": "*fp32", "D_col_ptr": "*fp32",
                "dpw_ptr": "*fp32", "duraw_ptr": "*fp32", "dufg_ptr": "*fp32", "dsfg_ptr": "*fp32",
                "dsbg_ptr": "*fp32", "dpcyc_ptr": "*fp32", "ds_out_ptr": dt, "a_out_ptr": dt,
                "dscale_part_ptr": "*fp32", "s_b_stride": st_ty, "out_b_stride": st_ty, "T": "i32", "N": "i32",
            }
            for fw, cyc in ((True, True), (False, False), (True, False), (False, True)):
                specs.append((f"bwd_{dt[1:]}_4x128_{st_ty}_{int(fw)}{int(cyc)}", "_acv_sm103_bwd_ds_kernel", sig_b,
                              {"COMPUTE_F_WARP": fw, "USE_CYCLE": cyc, "BLOCK_Q": 4, "BLOCK_K": 128}, 4, 3))

    items = [
        (name, fn_attr, sig, consts, nw, stg, mode, ptxas)
        for name, fn_attr, sig, consts, nw, stg in specs
        for mode in ("div16_all", "div16", "non16", "eq1_T", "eq1_N")
        if not (mode == "eq1_T" and "T" not in sig) and not (mode == "eq1_N" and "N" not in sig)
    ] + [
        (name, fn_attr, sig, consts, nw, stg, mode, ptxas)
        for name, fn_attr, sig, consts, nw, stg in ndiv16_fwd_specs
        for mode in ("div16_all", "non16_ptr_Ndiv16", "eq1_T_Ndiv16")
    ]
    with ProcessPoolExecutor(max_workers=12, mp_context=mp.get_context("spawn")) as ex:
        failures = [r for r in ex.map(_compile_and_check_sm103a_spec, items) if r is not None]
    assert not failures, "sm_103a spill/SMEM failures:\n" + "\n".join(failures)


# =============================================================================
# 3. Live GB300 CUDA Parity, Edge Cases, Determinism, Opcheck & Compile Tests
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape_flags",
    [
        (3, 4, 285, 96, True, True, True, True),      # odd N=15x19, C=96, mixed [all-FG, all-BG, normal]!
        (2, 4, 1024, 192, True, True, True, True),    # production 512^2 (32x32, C=192)
        (1, 4, 1600, 192, True, True, True, False),   # Eval-v3 640^2 (40x40, C=192)
        (2, 3, 256, 128, False, False, False, False), # dustbin=F, fwarp=F, cycle=F
        (2, 3, 256, 256, True, False, True, True),    # C=256, fwarp=F, cycle=T
    ],
)
def test_cuda_fp64_and_upstream_parity_matrix(dtype, shape_flags):
    """Exact fwd+bwd parity vs FP64 reference across shapes, flags, and empty-FG/empty-BG masks."""
    B, T, N, C, has_dust, fwarp, cyc, lse_c = shape_flags
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(100 + N + C)
    q = torch.nn.functional.normalize(torch.randn(B, T, N, C, generator=g, device=dev, dtype=torch.float32), dim=-1).to(dtype)
    k = torch.nn.functional.normalize(torch.randn(B, N, C, generator=g, device=dev, dtype=torch.float32), dim=-1).to(dtype)
    m0 = torch.rand(B, N, 2, generator=g, device=dev, dtype=torch.float32)
    fg = (m0[..., 1] > 0.5).to(torch.uint8)
    if B >= 3:
        fg[0].fill_(1)
        fg[1].fill_(0)
    hfg = (fg.sum(dim=-1) > 0).to(torch.uint8)
    hbg = ((1 - fg).sum(dim=-1) > 0).to(torch.uint8)
    coords = torch.randn(N, 2, generator=g, device=dev, dtype=torch.float32)
    zd = torch.tensor([0.35], device=dev, dtype=torch.float32)
    sc = torch.tensor([14.0], device=dev, dtype=torch.float32)

    acv.unpatch_acv_q2_sm103()
    up_f, up_b = ck._acv_q2_fwd_impl, ck._acv_q2_bwd_impl

    o_up = up_f(q, k, m0, fg, hfg, hbg, coords, zd, sc, has_dust, fwarp, cyc, lse_c)
    o_sm = acv.acv_q2_fwd_sm103(q, k, m0, fg, hfg, hbg, coords, zd, sc, has_dust, fwarp, cyc, lse_c)

    pw, fw, uraw, ufg, sfg, sbg, pdust, pcyc, lse2, lsefg2, lsecol2, fgi, bgi = o_up
    pw2, fw2, uraw2, ufg2, sfg2, sbg2, pdust2, pcyc2, lse22, lsefg22, lsecol22, fgi2, bgi2 = o_sm

    gouts = [
        torch.randn(t.shape, generator=g, device=dev, dtype=t.dtype if t.numel() > 0 else dtype) * 0.02
        for t in (pw, fw if fwarp else q[:, :, :, :1], uraw, ufg, sfg, sbg, pdust, pcyc)
    ]
    if not fwarp:
        gouts[1] = q.new_empty(0)
    dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc = gouts

    b_up = up_b(q, k, m0, fg, hfg, hbg, coords, sc, pw, fw, uraw, ufg, pdust, pcyc, lse2, lsefg2, lsecol2, fgi, bgi,
                dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, has_dust, fwarp, cyc)
    b_sm = acv.acv_q2_bwd_sm103(q, k, m0, fg, hfg, hbg, coords, sc, pw2, fw2, uraw2, ufg2, pdust2, pcyc2, lse22, lsefg22, lsecol22, fgi2, bgi2,
                                dpw, dfw, duraw, dufg, dsfg, dsbg, dpdust, dpcyc, has_dust, fwarp, cyc)

    f_ref, b_ref = _fp64_acv_q2_ref(q, k, m0, fg, hfg, hbg, coords, zd, sc, has_dust, fwarp, cyc, gouts)

    tol_floor = 1e-5 if dtype == torch.float32 else 2e-3
    for u, s_, rf in zip((pw, fw, uraw, ufg, sfg, sbg, pdust, pcyc), (pw2, fw2, uraw2, ufg2, sfg2, sbg2, pdust2, pcyc2), f_ref):
        if rf.numel() == 0:
            continue
        ru = (u.double() - rf).square().mean().sqrt().item()
        rs = (s_.double() - rf).square().mean().sqrt().item()
        assert rs <= max(ru * 2.0, tol_floor), f"fwd rmse sm103={rs} vs up={ru}"

    for i, (u, s_, rf) in enumerate(zip(b_up, b_sm, b_ref)):
        if not has_dust and i == 2:
            continue
        ru = (u.double() - rf).square().mean().sqrt().item()
        rs = (s_.double() - rf).square().mean().sqrt().item()
        assert rs <= max(ru * 2.0, tol_floor), f"bwd[{i}] rmse sm103={rs} vs up={ru}"

    # `#1616-P2-3`: Direct LSE & argmax parity assertions
    torch.testing.assert_close(lse22, lse2, rtol=2e-3, atol=2e-3)
    hfg_mask = (hfg != 0).view(B, 1, 1).expand_as(lsefg22)
    if hfg_mask.any():
        torch.testing.assert_close(lsefg22[hfg_mask], lsefg2[hfg_mask], rtol=2e-3, atol=2e-3)
    if cyc or lse_c:
        torch.testing.assert_close(lsecol22, lsecol2, rtol=2e-3, atol=2e-3)
    assert torch.equal(fgi2 < 0, fgi < 0) and torch.equal(bgi2 < 0, bgi < 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_determinism_and_cudagraph_replay():
    """Verify 0.0 bit-identical determinism and CUDAGraph capture + replay."""
    dev = torch.device("cuda")
    torch.manual_seed(99)
    acv.patch_acv_q2_sm103()
    try:
        mod = AllPairsAnchorCostVolumeV2(feat_dim=192, use_dustbin=True, use_dual_softmax_cycle=True).to(dev)
        phi1 = torch.randn(2, 4, 16, 16, 192, device=dev, dtype=torch.bfloat16, requires_grad=True)
        phi2 = phi1.detach().clone().requires_grad_(True)
        pm = (torch.rand(2, 1, 64, 64, device=dev) > 0.5).to(torch.bfloat16)

        o1 = mod(phi1, pm, compute_f_warp=True)
        (o1["dense"].square().mean() + o1["occ_stats"].square().mean()).backward()
        g_sc1 = mod.logit_scale.grad.clone()
        mod.zero_grad(set_to_none=True)

        o2 = mod(phi2, pm, compute_f_warp=True)
        (o2["dense"].square().mean() + o2["occ_stats"].square().mean()).backward()
        assert torch.equal(o1["dense"], o2["dense"])
        assert torch.equal(phi1.grad, phi2.grad)
        assert torch.equal(g_sc1, mod.logit_scale.grad)
        del o1, o2

        mod_cg = AllPairsAnchorCostVolumeV2(feat_dim=192, use_dustbin=True, use_dual_softmax_cycle=True).to(dev)
        phi_cg = phi1.detach().clone().requires_grad_(True)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                mod_cg.zero_grad(set_to_none=True)
                phi_cg.grad = None
                out_w = mod_cg(phi_cg, pm, compute_f_warp=True)
                loss_w = out_w["dense"].square().mean() + out_w["occ_stats"].square().mean()
                loss_w.backward()
                del out_w, loss_w
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        mod_cg.zero_grad(set_to_none=True)
        phi_cg.grad = None
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s):
            out_g = mod_cg(phi_cg, pm, compute_f_warp=True)
            loss_g = out_g["dense"].square().mean() + out_g["occ_stats"].square().mean()
            loss_g.backward()

        cg.replay()
        torch.cuda.synchronize()
        g_ref = phi_cg.grad.clone()
        d_ref = out_g["dense"].clone()
        phi_cg.grad.zero_()
        cg.replay()
        torch.cuda.synchronize()
        assert torch.equal(d_ref, out_g["dense"])
        assert torch.equal(g_ref, phi_cg.grad)
    finally:
        acv.unpatch_acv_q2_sm103()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_opcheck_and_fullgraph_compile():
    """Verify `torch.library.opcheck` on custom ops while patched + `torch.compile(fullgraph=True)` E2E."""
    dev = torch.device("cuda")
    torch.manual_seed(77)
    acv.patch_acv_q2_sm103()
    try:
        B, T, N, C = 2, 2, 64, 64
        q = torch.nn.functional.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(torch.bfloat16).requires_grad_(True)
        k = torch.nn.functional.normalize(torch.randn(B, N, C, device=dev), dim=-1).to(torch.bfloat16).requires_grad_(True)
        m0 = torch.rand(B, N, 2, device=dev, dtype=torch.float32)
        fg = (m0[..., 1] > 0.5).to(torch.uint8)
        hfg = (fg.sum(-1) > 0).to(torch.uint8)
        hbg = ((1 - fg).sum(-1) > 0).to(torch.uint8)
        coords = torch.randn(N, 2, device=dev, dtype=torch.float32)
        zd = torch.tensor([0.2], device=dev, dtype=torch.float32, requires_grad=True)
        sc = torch.tensor([12.0], device=dev, dtype=torch.float32, requires_grad=True)

        torch.library.opcheck(
            torch.ops.second_opt.anchor_cv_q2_fwd_v1.default,
            (q, k, m0, fg, hfg, hbg, coords, zd, sc, True, True, True, True),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
        )

        torch._dynamo.reset()
        mod = AllPairsAnchorCostVolumeV2(feat_dim=64, use_dustbin=True, use_dual_softmax_cycle=True).to(dev)
        phi_e = torch.randn(2, 3, 8, 8, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        phi_c = phi_e.detach().clone().requires_grad_(True)
        pm = (torch.rand(2, 1, 32, 32, device=dev) > 0.5).to(torch.bfloat16)

        out_e = mod(phi_e, pm, compute_f_warp=True)
        (out_e["dense"].square().mean() + out_e["occ_stats"].square().mean()).backward()
        ge = phi_e.grad.clone()
        mod.zero_grad(set_to_none=True)

        cmod = torch.compile(mod, fullgraph=True)
        out_c = cmod(phi_c, pm, compute_f_warp=True)
        (out_c["dense"].square().mean() + out_c["occ_stats"].square().mean()).backward()
        torch.testing.assert_close(out_e["dense"], out_c["dense"], rtol=2e-2, atol=1e-2)
        torch.testing.assert_close(ge, phi_c.grad, rtol=2e-2, atol=1e-2)

        # Dynamic-batch `SymInt` fullgraph compile check (`#1579-1`)
        phi_d = phi_e.detach().clone().requires_grad_(True)
        pm_d = pm.clone()
        torch._dynamo.mark_dynamic(phi_d, 0)
        torch._dynamo.mark_dynamic(pm_d, 0)
        mod.zero_grad(set_to_none=True)
        dmod = torch.compile(mod, fullgraph=True, dynamic=True)
        out_d = dmod(phi_d, pm_d, compute_f_warp=True)
        (out_d["dense"].square().mean() + out_d["occ_stats"].square().mean()).backward()
        torch.testing.assert_close(out_e["dense"], out_d["dense"], rtol=2e-2, atol=1e-2)
        torch.testing.assert_close(ge, phi_d.grad, rtol=2e-2, atol=1e-2)
    finally:
        torch._dynamo.reset()
        acv.unpatch_acv_q2_sm103()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_unaligned_16b_noncontiguous_autocast_and_fallback(monkeypatch):
    """Verify unaligned 16B slices (`buf[1:]`), non-contiguous views, autocast, partial grads, and cap fallback."""
    dev = torch.device("cuda")
    torch.manual_seed(123)
    B, T, N, C = 2, 3, 77, 192
    q_clean = torch.nn.functional.normalize(torch.randn(B, T, N, C, device=dev), dim=-1).to(torch.bfloat16)
    k_clean = torch.nn.functional.normalize(torch.randn(B, N, C, device=dev), dim=-1).to(torch.bfloat16)
    buf_q = torch.empty(q_clean.numel() + 1, device=dev, dtype=torch.bfloat16)
    buf_q[1:].copy_(q_clean.view(-1))
    q_mis = buf_q[1:].view(B, T, N, C)
    buf_k = torch.empty(k_clean.numel() + 1, device=dev, dtype=torch.bfloat16)
    buf_k[1:].copy_(k_clean.view(-1))
    k_mis = buf_k[1:].view(B, N, C)
    assert q_mis.is_contiguous() and (q_mis.data_ptr() & 15) != 0

    m0 = torch.rand(B, 2, N, device=dev, dtype=torch.float32).transpose(1, 2)
    fg = (m0[..., 1] > 0.5)  # bool dtype check
    hfg = fg.any(dim=-1)
    hbg = (~fg).any(dim=-1)
    coords = torch.randn(2, N, device=dev, dtype=torch.float32).t()
    zd = torch.tensor([0.25], device=dev, dtype=torch.float32)
    sc = torch.tensor([11.0], device=dev, dtype=torch.float32)

    o_mis = acv.acv_q2_fwd_sm103(q_mis, k_mis, m0, fg, hfg, hbg, coords, zd, sc, True, True, True, True)
    o_aln = acv.acv_q2_fwd_sm103(
        q_mis.clone(), k_mis.clone(), m0.contiguous(), fg.to(torch.uint8).contiguous(),
        hfg.to(torch.uint8), hbg.to(torch.uint8), coords.contiguous(), zd, sc, True, True, True, True,
    )
    for a, b in zip(o_mis[:8], o_aln[:8]):
        assert torch.equal(a, b)

    acv.patch_acv_q2_sm103()
    try:
        mod = AllPairsAnchorCostVolumeV2(feat_dim=192, use_dustbin=True, use_dual_softmax_cycle=True).to(dev)
        for amp_dt in (torch.bfloat16, torch.float16):
            phi = torch.randn(2, 3, 8, 8, 192, device=dev, dtype=torch.float32, requires_grad=True)
            pm = (torch.rand(2, 1, 32, 32, device=dev) > 0.5).float()
            with torch.amp.autocast("cuda", dtype=amp_dt):
                assert ck._resolve_cuda_compute_dtype(phi) == amp_dt
                out = mod(phi, pm, compute_f_warp=True)
                loss = out["dense"].float().square().mean()  # leaves occ_stats unused -> tests None grads!
            loss.backward()
            assert phi.grad is not None and torch.isfinite(phi.grad).all()
            mod.zero_grad(set_to_none=True)

        # `#1616-P1-1`: BF16 forward followed by eager backward inside FP16 CUDA autocast must NOT downcast ds_slice/kc to FP16!
        q_ac = torch.nn.functional.normalize(torch.randn(1, 2, 32, 64, device=dev), dim=-1).to(torch.bfloat16)
        k_ac = torch.nn.functional.normalize(torch.randn(1, 32, 64, device=dev), dim=-1).to(torch.bfloat16)
        m0_ac = torch.rand(1, 32, 2, device=dev, dtype=torch.float32)
        fg_ac = (m0_ac[..., 1] > 0.5).to(torch.uint8)
        hf_ac = (fg_ac.sum(-1) > 0).to(torch.uint8)
        hb_ac = ((1 - fg_ac).sum(-1) > 0).to(torch.uint8)
        co_ac = torch.randn(32, 2, device=dev, dtype=torch.float32)
        zd_ac = torch.tensor([0.2], device=dev, dtype=torch.float32)
        sc_ac = torch.tensor([1.0], device=dev, dtype=torch.float32)
        pw_a, fw_a, ur_a, ufg_a, _sf_a, _sb_a, pd_a, pc_a, l2_a, lf2_a, lc2_a, fi_a, bi_a = acv.acv_q2_fwd_sm103(
            q_ac, k_ac, m0_ac, fg_ac, hf_ac, hb_ac, co_ac, zd_ac, sc_ac, True, True, True, True
        )
        tiny_dfw = torch.randn_like(fw_a) * 1e-8
        z2 = torch.zeros_like(pw_a)
        z1 = torch.zeros_like(pd_a)
        dq_no_ac, dk_no_ac, _, _ = acv.acv_q2_bwd_sm103(
            q_ac, k_ac, m0_ac, fg_ac, hf_ac, hb_ac, co_ac, sc_ac,
            pw_a, fw_a, ur_a, ufg_a, pd_a, pc_a, l2_a, lf2_a, lc2_a, fi_a, bi_a,
            z2, tiny_dfw, z2, z2, z1, z1, z1, z1, True, True, True,
        )
        with torch.amp.autocast("cuda", dtype=torch.float16):
            dq_fp16_ac, dk_fp16_ac, _, _ = acv.acv_q2_bwd_sm103(
                q_ac, k_ac, m0_ac, fg_ac, hf_ac, hb_ac, co_ac, sc_ac,
                pw_a, fw_a, ur_a, ufg_a, pd_a, pc_a, l2_a, lf2_a, lc2_a, fi_a, bi_a,
                z2, tiny_dfw, z2, z2, z1, z1, z1, z1, True, True, True,
            )
        assert dq_no_ac.abs().max().item() > 0.0
        assert torch.equal(dq_no_ac, dq_fp16_ac) and torch.equal(dk_no_ac, dk_fp16_ac)

        monkeypatch.setattr(acv, "MAX_SM103_TRANSIENT_BYTES", 16)
        phi_f = torch.randn(2, 2, 7, 9, 96, device=dev, dtype=torch.bfloat16, requires_grad=True)
        pm_f = (torch.rand(2, 1, 28, 36, device=dev) > 0.5).to(torch.bfloat16)
        mod96 = AllPairsAnchorCostVolumeV2(feat_dim=96, use_dustbin=True, use_dual_softmax_cycle=True).to(dev)
        out_f = mod96(phi_f, pm_f, compute_f_warp=True)
        (out_f["dense"].square().mean() + out_f["occ_stats"].square().mean()).backward()
        assert phi_f.grad is not None and torch.isfinite(phi_f.grad).all()
    finally:
        acv.unpatch_acv_q2_sm103()
