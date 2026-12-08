#!/usr/bin/env python3
"""Tests + live gates for Task G23-A (MXFP8 / NVFP4 padded-M alignment at 1024^2 mbs=2).

Modes:
  cpu    [--json OUT]   geometry of every Walnut stage, padded-M validator drop-in + refcounted relax, block-32 E8M0
                        scale invariance on the last partial M tile (+ garbage-pad negative control), explicit-pad patch
                        lifecycle, upstream `.patch` `git apply --check` standalone AND stacked after G18-C -> G19-B ->
                        G20-A -> G22-B2 (+ the patched validator's behaviour), hygiene
  gpu    --json OUT     kernel parity, in-kernel padded path vs EXPLICIT zero-row padding to 32 and 128 (bitwise y, dx,
                        dw) for FP8Linear MXFP8 and the dense NVFP4 / MXFP8 MLP over the Walnut M list + adversarial M;
                        whole-model 1024^2 T=16 mbs=2 (MXFP8 stack) explicit-pad vs in-kernel bitwise loss / grads
  bench  --precision P --img S --T T --json OUT   live A/B arm (Trainer23A, regional compile, mbs=2 ga=2)
  compare --json OUT    per-group grad cosine + 10-step loss parity of the bench arms vs Pure-BF16
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_LAB = _HERE.parent
_REPO = _LAB.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gb300_speedup_lab.walnut_h4k4_lab import g23_mxfp8_m_align_sm103 as G  # noqa: E402

RESULTS: dict[str, Any] = {}
CACHE = Path(os.environ.get("G23A_CACHE", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k/g23"))
M_LIST = (131088, 65552, 98312, 196624, 131080, 262160, 131072) + G.ADVERSARIAL_M


# ------------------------------------------------------------------------------------------------------------ CPU
def test_cpu_geometry_table() -> None:
    want = {(1024, 16, 2): 131088, (1024, 8, 2): 65552, (1024, 24, 1): 98312, (1024, 24, 2): 196624,
            (1024, 32, 1): 131080, (1024, 32, 2): 262160}
    tab = {(g["img_size"], g["t_len"], g["mbs"]): g for g in G.geometry_table()}
    for k, m in want.items():
        g = tab[k]
        assert g["M_total"] == m and g["M_mod_32"] == m % 32 and g["M_pad32"] % 32 == 0 and g["M_pad128"] % 128 == 0, g
        assert 0 <= g["pad_rows_32"] < 32 and 0 <= g["pad_rows_128"] < 128
    assert tab[(1024, 16, 2)]["M_mod_32"] == 16 and tab[(1024, 8, 2)]["M_mod_32"] == 16
    assert tab[(1024, 24, 1)]["M_mod_32"] == 8 and tab[(1024, 32, 1)]["M_mod_32"] == 8
    for bad in ((0, 1024, 16), (2, 1000, 16), (2, 1024, 0)):
        try:
            G.geometry(*bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    RESULTS["geometry"] = [{k: g[k] for k in ("img_size", "t_len", "mbs", "L_tokens", "M_total", "M_mod_32", "M_mod_128",
                                              "pad_rows_32", "pad_rows_128")} for g in G.geometry_table()]


def test_cpu_validator_dropin_and_relax() -> None:
    from second_opt.vos import synthetic_t16 as st

    orig = st.validate_mxfp8_t16_geometry
    try:
        orig(micro_batch_size=2, img_size=1024, t_len=16, fp8_enabled=True)
    except ValueError as e:
        assert "MXFP8 alignment violation" in str(e)
    else:
        raise AssertionError("upstream validator no longer raises (patched tree?)")
    for mbs, s, t in ((2, 1024, 16), (4, 512, 16), (1, 1024, 24), (2, 512, 8)):
        new = G.validate_mxfp8_t16_geometry_padded(mbs, s, t, fp8_enabled=True)
        try:
            old = orig(mbs, s, t, fp8_enabled=False)
        except ValueError:
            raise AssertionError("upstream validator raised with fp8 disabled")
        assert all(new[k] == old[k] for k in old), (old, new)                  # superset, same values
        assert new["padded_m_path"] == int(new["M_total"] % 32 != 0)
    rel1 = G.install_g23_geometry_relax()
    rel2 = G.install_g23_geometry_relax()
    assert st.validate_mxfp8_t16_geometry is G.validate_mxfp8_t16_geometry_padded
    assert st.validate_mxfp8_t16_geometry(2, 1024, 16)["pad_rows_32"] == 16
    rel1()
    rel1()                                                                      # idempotent
    assert st.validate_mxfp8_t16_geometry is G.validate_mxfp8_t16_geometry_padded
    rel2()
    assert st.validate_mxfp8_t16_geometry is orig


def test_cpu_block_scale_invariance() -> None:
    rows = []
    for M in G.ADVERSARIAL_M + (8017, 131088):
        r = G.mx_block_scale_invariance(M, K=64 if M < 100000 else 32, seed=M)
        assert r["codes_equal"] and r["block_amax_equal"] and r["amax_equals_real_rows_only"], r
        rows.append(r)
    neg = [G.mx_block_scale_invariance(M, K=64, seed=M, garbage=1e4) for M in (17, 33, 129)]
    assert all(not (n["codes_equal"] and n["amax_equals_real_rows_only"]) for n in neg), neg
    RESULTS["block_scale_invariance"] = {"cases": len(rows), "garbage_negative_control_detected": len(neg)}


def test_cpu_pad_rows() -> None:
    x = torch.randn(130, 8)
    y, M = G.pad_rows(x, 32)
    assert M == 130 and y.shape == (160, 8) and torch.equal(y[:130], x) and not y[130:].any()
    z, _ = G.pad_rows(torch.randn(128, 8), 32)
    assert z.shape == (128, 8)
    a = torch.randn(17, 4)
    assert G.pad_rows(a, 128)[0].shape[0] == 128


def test_cpu_explicit_pad_patch_lifecycle() -> None:
    from second_opt.vos.fp8_linear import FP8Config, FP8Linear

    cfg = FP8Config(enabled=True, recipe="mxfp8")
    m = torch.nn.Sequential(FP8Linear(64, 64, bias=False, fp8_cfg=cfg), torch.nn.ReLU(), FP8Linear(64, 32, bias=False, fp8_cfg=cfg))
    x = torch.randn(3, 17, 64)
    y0 = m(x)                                                                   # CPU: BF16/FP32 fallback path
    h = G.patch_fp8linear_explicit_pad(m, 32)
    assert h.report["n_fp8linear"] == 2 and torch.equal(m(x), y0)
    try:
        G.patch_fp8linear_explicit_pad(m, 32)
    except RuntimeError:
        pass
    else:
        raise AssertionError("double patch accepted")
    h.uninstall()
    h.uninstall()
    assert all("forward" not in mod.__dict__ for mod in m.modules())
    inst = m[0].forward                                                         # pre-existing instance override
    m[0].forward = lambda t, _f=inst: _f(t) * 1.0
    prev = m[0].__dict__["forward"]
    h = G.patch_fp8linear_explicit_pad(m, 128)
    assert h.report["n_chained_instance_forwards"] == 1 and m[0]._g23_orig_forward is prev and torch.equal(m(x), y0)
    h.uninstall()
    assert m[0].__dict__["forward"] is prev and "_g23_orig_forward" not in m[0].__dict__
    del m[0].forward
    try:
        G.patch_fp8linear_explicit_pad(m, 48)
    except ValueError:
        pass
    else:
        raise AssertionError("align 48 accepted")


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=600)


def test_cpu_upstream_patch_apply_standalone_and_stacked() -> None:
    import importlib.util

    wt = CACHE / f"wt_patch_{os.getpid()}"
    shutil.rmtree(wt, ignore_errors=True)
    r = _git(["worktree", "add", "--detach", str(wt), "HEAD"], _REPO)
    assert r.returncode == 0, r.stderr
    try:
        ours = _LAB / G.PATCH_NAME
        r = _git(["apply", "--check", str(ours)], wt)
        assert r.returncode == 0, ("standalone", r.stderr)
        stack = []
        for p in G.PATCH_STACK:
            r = _git(["apply", "--check", str(_LAB / p)], wt)
            assert r.returncode == 0, (p, r.stderr)
            r = _git(["apply", str(_LAB / p)], wt)
            assert r.returncode == 0, (p, r.stderr)
            stack.append(p)
        r = _git(["apply", "--check", str(ours)], wt)
        assert r.returncode == 0, ("stacked", r.stderr)
        r = _git(["apply", str(ours)], wt)
        assert r.returncode == 0, r.stderr
        touched = _git(["diff", "--name-only"], wt).stdout.split()
        assert "b300_400m_scratch/src/second_opt/vos/synthetic_t16.py" in touched
        assert not any(t.startswith("hyena_attn_128m/") for t in touched)
        spec = importlib.util.spec_from_file_location("_g23_st_patched", wt / "b300_400m_scratch/src/second_opt/vos/synthetic_t16.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_g23_st_patched"] = mod
        spec.loader.exec_module(mod)                                            # type: ignore[union-attr]
        g = mod.validate_mxfp8_t16_geometry(2, 1024, 16, fp8_enabled=True)
        assert g["M_total"] == 131088 and g["pad_rows_32"] == 16 and g["padded_m_path"] == 1
        assert g == {k: v for k, v in G.validate_mxfp8_t16_geometry_padded(2, 1024, 16).items() if k in g}
        import inspect

        up = inspect.signature(mod.validate_mxfp8_t16_geometry).parameters
        dr = inspect.signature(G.validate_mxfp8_t16_geometry_padded).parameters
        assert list(up) == list(dr) and all(up[k].default == dr[k].default for k in up), (list(up), list(dr))
        try:
            G.validate_mxfp8_t16_geometry_padded(2, 1024, 16, fp8_enabled=True, strict_m_align=True)
        except ValueError as e:
            assert "MXFP8 alignment violation" in str(e)
        else:
            raise AssertionError("drop-in strict_m_align did not raise")
        assert G.validate_mxfp8_t16_geometry_padded(4, 512, 16, strict_m_align=True)["padded_m_path"] == 0
        try:
            mod.validate_mxfp8_t16_geometry(2, 1024, 16, fp8_enabled=True, strict_m_align=True)
        except ValueError:
            pass
        else:
            raise AssertionError("strict_m_align did not raise")
        RESULTS["upstream_patch"] = {"standalone_check": True, "stacked_after": stack, "stacked_check": True,
                                     "patch_sha256": hashlib.sha256(ours.read_bytes()).hexdigest()}
    finally:
        sys.modules.pop("_g23_st_patched", None)
        _git(["worktree", "remove", "--force", str(wt)], _REPO)
        _git(["worktree", "prune"], _REPO)
        shutil.rmtree(wt, ignore_errors=True)


def test_cpu_hygiene() -> None:
    src = (_LAB / "g23_mxfp8_m_align_sm103.py").read_text() + Path(__file__).read_text() + (_LAB / G.PATCH_NAME).read_text()
    forbidden = ["." + "gemini", "subquadratic_ops" + "_torch", "apache-tvm" + "-ffi", "warp" + "-lang", "import " + "quack",
                 "nvSub" + "quadratic", "sam" + "3"]
    assert not [f for f in forbidden if f in src]
    patch = (_LAB / G.PATCH_NAME).read_text()
    assert "hyena_attn_128m" not in patch
    assert set(G.files_sha256()) == set(G.TOUCHED)


# ------------------------------------------------------------------------------------------------------------ GPU
def _bits_equal(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16) if a.dtype == torch.bfloat16 else a,
                                              b.contiguous().view(torch.int16) if b.dtype == torch.bfloat16 else b)


def _cmp(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    bw = _bits_equal(a, b)
    rel = 0.0 if bw else float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30))
    return {"bitwise": bw, "rel_l2": rel}


REL_TOL = 2e-3      # differing GEMM row counts may select a different cuBLASLt / tile algorithm (accumulation order)


def _run_lin(mod: torch.nn.Module, x: torch.Tensor, dy: torch.Tensor) -> tuple[torch.Tensor, ...]:
    mod.zero_grad(set_to_none=True)
    xl = x.detach().clone().requires_grad_(True)
    y = mod(xl)
    y.backward(dy)
    return y.detach(), xl.grad.detach(), mod.weight.grad.detach().clone()


_MODEL_CACHE: dict[str, Any] = {}


def _small_stack_model() -> Any:
    """Real 400M H4-K4 at 512^2 T=8 with the DEFAULT dense-trunk stack (MXFP8 + wave-13 TMA MXFP8 linears + NVFP4 MLP)."""
    if "m" not in _MODEL_CACHE:
        from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
            H4K4DenseTrunkStackConfig,
            WalnutH4K4Config,
            apply_walnut_h4k4_dense_trunk_stack,
            build_walnut_h4k4_model,
        )

        dev = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(0)
        model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=512, t_len=8), device=dev,
                                        extra_kwargs={"layer_pattern": tuple("HHAAHHAA"), "fov_norm_rope": True})
        apply_walnut_h4k4_dense_trunk_stack(model, H4K4DenseTrunkStackConfig(enable_regional_compile=False), criterion=None,
                                            optimizer=None, zclip=None)
        model.train()
        _MODEL_CACHE["m"] = model
    return _MODEL_CACHE["m"]


def _lin_parity(lin: torch.nn.Module, Ms: tuple[int, ...]) -> dict[str, Any]:
    dev = lin.weight.device
    K, N = int(lin.in_features), int(lin.out_features)
    rows: dict[str, Any] = {}
    for M in Ms:
        g = torch.Generator(device=dev).manual_seed(M)
        x = (torch.randn(M, K, device=dev, generator=g) * 2).to(torch.bfloat16)
        dy = torch.randn(M, N, device=dev, generator=g).to(torch.bfloat16)
        used = bool(lin._can_use_fp8(x, M))
        a = _run_lin(lin, x, dy)
        a2 = _run_lin(lin, x, dy)
        res: dict[str, Any] = {"fp8_used": used, "run_to_run_bitwise": all(_bits_equal(p, q) for p, q in zip(a, a2))}
        for al in (32, 128):
            h = G.patch_fp8linear_explicit_pad(lin, al)
            try:
                b = _run_lin(lin, x, dy)
                calls = int(getattr(lin, "_g23_calls", 0))
            finally:
                h.uninstall()
            assert "_g23_calls" not in lin.__dict__
            res[f"pad{al}"] = {**{k: _cmp(p, q) for k, p, q in zip(("y", "dx", "dw"), a, b)},
                               "same_gemm_rows_as_in_kernel": G._pad_up(M, al) == G._pad_up(M, 32), "explicit_calls": calls}
        yr = x.float() @ lin.weight.float().t()
        res["cos_vs_fp32"] = float(torch.nn.functional.cosine_similarity(a[0].float().flatten(), yr.flatten(), dim=0))
        rows[str(M)] = res
        del x, dy, a, a2, yr
    return rows


def _lin_ok(r: dict[str, Any]) -> bool:
    good = r["fp8_used"] and r["run_to_run_bitwise"] and r["cos_vs_fp32"] > 0.999
    for al in (32, 128):
        e = r[f"pad{al}"]
        good = good and e["explicit_calls"] > 0
        if e["same_gemm_rows_as_in_kernel"]:
            good = good and all(e[k]["bitwise"] for k in ("y", "dx", "dw"))           # same GEMM shape -> bitwise
        else:
            good = good and all(e[k]["bitwise"] or e[k]["rel_l2"] <= REL_TOL for k in ("y", "dx", "dw"))
    return bool(good)


def gpu_kernel_parity() -> dict[str, Any]:
    """FP8Linear MXFP8 in-kernel padded path vs explicit zero-row padding: the bare upstream `_MXFP8LinearFn`, and the
    wave-13 TMA MXFP8 linears of the production dense-trunk stack (their explicit arm falls back to the upstream kernel,
    so those rows are a cross-kernel proof: wave13(M, in-kernel pad) == upstream(explicit zero pad)[:M])."""
    import dataclasses as dc

    from second_opt.vos.fp8_linear import FP8Config, FP8Linear

    dev = torch.device("cuda", torch.cuda.current_device())
    out: dict[str, Any] = {}
    for K, N in ((2048, 2048), (2048, 6144)):
        torch.manual_seed(K + N)
        lin = FP8Linear(K, N, bias=False, fp8_cfg=FP8Config(enabled=True, recipe="mxfp8", min_m=1)).to(dev)
        out[f"upstream_fp8linear_K{K}_N{N}"] = _lin_parity(lin, M_LIST)
    model = _small_stack_model()
    w13 = {}
    for name, m in model.named_modules():
        if isinstance(m, FP8Linear) and "forward" in m.__dict__ and m.fp8_enabled:
            w13.setdefault((m.in_features, m.out_features), (name, m))
    out["wave13_modules_found"] = {f"{k[0]}x{k[1]}": v[0] for k, v in w13.items()}
    for (K, N), (name, m) in list(w13.items())[:3]:
        old = m.fp8_cfg
        m.fp8_cfg = dc.replace(old, min_m=1)
        try:
            out[f"wave13_in_kernel_vs_upstream_explicit_{name}_K{K}_N{N}"] = _lin_parity(m, M_LIST)
        finally:
            m.fp8_cfg = old
    tabs = {k: v for k, v in out.items() if k.startswith(("upstream_", "wave13_")) and k != "wave13_modules_found"}
    out["pass"] = bool(any(k.startswith("wave13_") for k in tabs) and all(_lin_ok(r) for t in tabs.values() for r in t.values()))
    out["n_cases"] = sum(len(t) for t in tabs.values())
    out["n_bitwise_all"] = sum(1 for t in tabs.values() for r in t.values()
                               if all(r[f"pad{al}"][k]["bitwise"] for al in (32, 128) for k in ("y", "dx", "dw")))
    return out


def gpu_mlp_parity() -> dict[str, Any]:
    """Dense H4-K4 MLP (NVFP4 above min_m, fused MXFP8 below) from the real built model: in-kernel vs explicit pad."""
    import dataclasses

    dev = torch.device("cuda", torch.cuda.current_device())
    model = _small_stack_model()
    model.train()
    from second_opt.vos import nvfp4_mlp as NV

    mlp = model.blocks[0].mlp
    for lin in (mlp.w1, mlp.w2):                     # dispatch gates decided on the REAL M for both paths (min_m=1)
        lin.fp8_cfg = dataclasses.replace(lin.fp8_cfg, min_m=1)
    C = int(mlp.w1.in_features)
    out: dict[str, Any] = {"mlp_type": type(mlp).__name__, "C": C, "H": int(mlp.w1.out_features),
                           "nvfp4_enabled": bool(getattr(mlp, "_nvfp4_enabled", False)),
                           "nvfp4_min_m": int(getattr(mlp, "_nvfp4_min_m", -1)),
                           "note": "NVFP4 (M >= min_m) stochastic rounding hashes the element position: explicit pad64 == "
                                   "the in-kernel R_pad = pad64(M) -> bitwise; pad128 moves column positions -> bitwise "
                                   "only with SR off (RTN), checked separately"}
    rows = {}
    for M in M_LIST:
        g = torch.Generator(device=dev).manual_seed(M + 1)
        x = torch.randn(1, M, C, device=dev, generator=g).to(torch.bfloat16)
        dy = torch.randn(1, M, C, device=dev, generator=g).to(torch.bfloat16)

        def run() -> tuple[torch.Tensor, ...]:
            mlp.zero_grad(set_to_none=True)
            NV.seed_nvfp4_sr_rank(0, 42)                                        # SR stream + delayed-scaling rings
            NV.reset_nvfp4_amax_rings(model)
            xl = x.detach().clone().requires_grad_(True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = mlp(xl)
            y.backward(dy)
            return y.detach(), xl.grad.detach(), mlp.w1.weight.grad.detach().clone(), mlp.w2.weight.grad.detach().clone()

        res: dict[str, Any] = {"path": "nvfp4" if M >= out["nvfp4_min_m"] else "mxfp8_fused"}
        for sr in (True, False):
            mlp._nvfp4_use_bwd_sr = sr
            a = run()
            a2 = run()
            tag = "sr" if sr else "rtn"
            res[f"{tag}_run_to_run_bitwise"] = all(_bits_equal(p, q) for p, q in zip(a, a2))
            for al in (32, 64, 128):
                h = G.patch_vosmlp_explicit_pad(model, al)
                try:
                    mlp.__dict__.pop("_g23_calls", None)
                    b = run()
                    calls = int(getattr(mlp, "_g23_calls", 0))
                finally:
                    h.uninstall()
                assert h.report["n_mlp"] > 0 and calls > 0, (h.report, calls)        # not a vacuous self-comparison
                res[f"{tag}_pad{al}"] = {k: _cmp(p, q) for k, p, q in zip(("y", "dx", "dw1", "dw2"), a, b)}
            del a, a2, b
        mlp._nvfp4_use_bwd_sr = True
        rows[str(M)] = res
        del x, dy
    out["rows"] = rows
    def same_rows(M: int, al: int, path: str) -> bool:                 # in-kernel row padding: NVFP4 pad64, MXFP8 pad32
        return G._pad_up(M, al) == G._pad_up(M, 64 if path == "nvfp4" else 32)

    def ok(M: int, r: dict[str, Any]) -> bool:
        good = r["sr_run_to_run_bitwise"] and r["rtn_run_to_run_bitwise"]
        for tag in ("sr", "rtn"):
            for al in (32, 64, 128):
                e = r[f"{tag}_pad{al}"]
                if same_rows(M, al, r["path"]):
                    good = good and all(v["bitwise"] for v in e.values())
                elif tag == "sr" and r["path"] == "nvfp4":                  # SR hashes the column position: y, dx exact
                    good = good and e["y"]["bitwise"] and e["dx"]["bitwise"]
                else:
                    good = good and all(v["bitwise"] or v["rel_l2"] <= REL_TOL for v in e.values())
        return bool(good)

    out["pass"] = all(ok(int(M), r) for M, r in rows.items())
    return out


def gpu_model_parity(img: int = 1024, T: int = 16) -> dict[str, Any]:
    """Whole 400M H4-K4 (MXFP8 stack, eager) at 1024^2 T=16 mbs=2: one fwd+bwd with every FP8Linear on the explicit
    padded path vs the in-kernel path (+ a repeat of the in-kernel run as the determinism floor)."""
    dev = torch.device("cuda", torch.cuda.current_device())
    tr = G.Trainer23A(G.Trainer23ACfg(img=img, T=T, mbs=2, ga=1, precision="mxfp8_fp8sdpa", compile_regions=False), dev)
    try:
        geo = G.geometry(2, img, T)

        def one() -> tuple[float, dict[str, torch.Tensor]]:
            torch.manual_seed(7)
            r = tr.step(seed=3, do_opt=False)
            return r["loss"][0], {k: v.clone() for k, v in tr.grads_by_group().items()}

        la, ga_ = one()
        lb, gb = one()
        h = G.patch_fp8linear_explicit_pad(tr.model, 32)
        try:
            lc, gc = one()
            calls = sum(int(getattr(m, "_g23_calls", 0)) for m in tr.model.modules())
        finally:
            h.uninstall()
        det = all(torch.equal(ga_[k], gb[k]) for k in ga_) and la == lb
        same = all(torch.equal(ga_[k], gc[k]) for k in ga_) and la == lc
        maxd = max(float((ga_[k] - gc[k]).abs().max()) for k in ga_)
        floor = max(float((ga_[k] - gb[k]).abs().max()) for k in ga_)
        return {"geometry": geo, "loss_in_kernel": la, "loss_repeat": lb, "loss_explicit_pad": lc,
                "explicit_fp8linear_calls": calls, "in_kernel_run_to_run_bitwise": det,
                "explicit_vs_in_kernel_bitwise": same, "max_abs_grad_diff_explicit": maxd,
                "max_abs_grad_diff_run_to_run": floor, "n_groups": len(ga_),
                "pass": bool(calls > 0 and (same or (not det and maxd <= floor * 4 + 1e-12)))}
    finally:
        tr.close()
        del tr
        torch.cuda.empty_cache()


def gpu_ddp_static_graph_smoke() -> dict[str, Any]:
    """ws=1 `DDP(static_graph=True)` (ga=1) + regional `torch.compile(fullgraph=True)` on the full G23-A stack (MXFP8 +
    NVFP4 MLP, padded-M validator relax) at 1024^2 T=8 mbs=2 (M % 32 == 16): 3 optimizer steps, 0 graph breaks."""
    import torch._dynamo.utils as du

    dev = torch.device("cuda", torch.cuda.current_device())
    du.counters.clear()
    rel = G.install_g23_geometry_relax()
    tr = G.Trainer23A(G.Trainer23ACfg(img=1024, T=8, mbs=2, ga=1, precision="mxfp8_nvfp4mlp_fp8sdpa", compile_regions=True,
                                      ddp=True), dev)
    try:
        steps = [tr.step(seed=11 + i) for i in range(3)]
        gb = sum(du.counters["graph_break"].values())
        losses = [x for st in steps for x in st["loss"]]
        return {"static_graph": bool(getattr(tr.fwd, "static_graph", False)), "losses": losses,
                "step_ms": [round(st["total_ms"], 1) for st in steps], "graph_breaks": int(gb),
                "geometry": G.geometry(2, 1024, 8), "pass": bool(getattr(tr.fwd, "static_graph", False) and gb == 0
                                                                 and all(torch.isfinite(torch.tensor(losses))))}
    finally:
        rel()
        tr.close()
        del tr
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------------------------- bench
def run_bench(a: Any) -> int:
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tr = G.Trainer23A(G.Trainer23ACfg(img=a.img, T=a.T, mbs=a.mbs, ga=a.ga, precision=a.precision,
                                      compile_regions=bool(a.compile)), dev)
    rel = G.install_g23_geometry_relax()
    try:
        geo = G.validate_mxfp8_t16_geometry_padded(a.mbs, a.img, a.T)
        build_s = time.time() - t0
        t1 = time.time()
        r0 = tr.step(seed=0, do_opt=False)                                      # identical init + batch for every arm
        grads = {k: v.cpu() for k, v in tr.grads_by_group().items()}
        first_s = time.time() - t1
        steps = []
        for i in range(int(a.steps)):
            steps.append(tr.step(seed=1 + i))
            print(f"[g23a] {a.precision} {a.img}:{a.T} step {i} {steps[-1]['total_ms']:.1f} ms loss {steps[-1]['loss']}", flush=True)
        warm = steps[int(a.warm):]
        med = {k: sorted(s[k] for s in warm)[len(warm) // 2] for k in ("total_ms", "fwd_ms", "bwd_ms", "opt_ms")}
        tag = f"{a.precision}{'_rep' if a.rep else ''}_{a.img}_{a.T}"
        gpath = CACHE / f"grads_{tag}.pt"
        torch.save({"grads": grads, "loss0": r0["loss"]}, gpath)
        rec = {"precision": a.precision, "img": a.img, "T": a.T, "mbs": a.mbs, "ga": a.ga, "compile": bool(a.compile),
               "geometry": geo, "precision_surface": tr.precision_surface(), "build_s": round(build_s, 1),
               "first_step_incl_compile_s": round(first_s, 1), "steps": steps, "median_after_warm": med,
               "warm_steps_dropped": int(a.warm), "loss_traj": [s["loss"] for s in steps], "loss0": r0["loss"],
               "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "peak_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2), "grads_file": str(gpath),
               "grads_sha256": hashlib.sha256(gpath.read_bytes()).hexdigest()}
        print("[g23a] result", json.dumps({k: rec[k] for k in ("median_after_warm", "peak_alloc_GB", "peak_reserved_GB",
                                                               "precision_surface", "first_step_incl_compile_s")}), flush=True)
        if a.json:
            _write(a.json, f"bench_{tag}", rec)
    finally:
        rel()
        tr.close()
    return 0


def run_compare(a: Any) -> int:
    d = json.loads(Path(a.json).read_text())
    out: dict[str, Any] = {}
    for T in (16, 8):
        base = d.get(f"bench_bf16_fp8sdpa_1024_{T}")
        if base is None:
            continue
        gb = torch.load(base["grads_file"], map_location="cpu", weights_only=True)["grads"]
        for p in G.PRECISIONS + ("bf16_fp8sdpa_rep",):                      # *_rep: BF16 run-to-run noise floor
            arm = d.get(f"bench_{p}_1024_{T}")
            if arm is None:
                continue
            ga_ = torch.load(arm["grads_file"], map_location="cpu", weights_only=True)["grads"]
            cos = G.grad_cosines(ga_, gb)
            lb, la = [sum(x) / len(x) for x in base["loss_traj"]], [sum(x) / len(x) for x in arm["loss_traj"]]
            rel = [abs(x - y) / max(abs(y), 1e-12) for x, y in zip(la, lb)]
            mb, ma = base["median_after_warm"], arm["median_after_warm"]
            out[f"{p}_1024_{T}"] = {
                "grad_cosine_min": min(cos.values()) if cos else None, "grad_cosine": cos,
                "loss0_rel_diff": abs(arm["loss0"][0] - base["loss0"][0]) / abs(base["loss0"][0]),
                "loss_traj_max_rel_diff": max(rel) if rel else None, "loss_traj_mean": la,
                "speedup_total": mb["total_ms"] / ma["total_ms"], "step_time_change_pct": 100.0 * (ma["total_ms"] / mb["total_ms"] - 1.0),
                "median_ms": ma, "baseline_median_ms": mb,
                "vram_alloc_GB": [base["peak_alloc_GB"], arm["peak_alloc_GB"]],
                "vram_reserved_GB": [base["peak_reserved_GB"], arm["peak_reserved_GB"]]}
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("grad_cosine", "loss_traj_mean")} for k, v in out.items()}, indent=1))
    _write(a.json, "compare", out)
    return 0


# ---------------------------------------------------------------------------------------------------------- runner
def _write(out_json: str, key: str, rec: dict[str, Any]) -> None:
    rec = {**rec, "files_sha256": G.files_sha256(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__,
           "host": os.uname().nodename, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    p = Path(out_json)
    old = json.loads(p.read_text()) if p.exists() else {}
    old[key] = rec
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(old, indent=1, sort_keys=True, default=str))
    os.replace(tmp, p)


def run_cpu(out_json: str | None) -> int:
    names = [n for n in globals() if n.startswith("test_cpu_")]
    res, fails = {}, 0
    for n in names:
        t0 = time.perf_counter()
        try:
            globals()[n]()
            st = "pass"
        except BaseException:  # noqa: BLE001
            st, fails = "FAIL", fails + 1
            traceback.print_exc()
        res[n] = {"status": st, "sec": round(time.perf_counter() - t0, 2)}
        print(f"{st:5s} {res[n]['sec']:7.2f}s {n}", flush=True)
    print(f"{len(names) - fails}/{len(names)} ok")
    if out_json:
        _write(out_json, "cpu", {"results": res, "fails": fails, "metrics": RESULTS, "alignment_table": list(G.ALIGNMENT_TABLE)})
    return 1 if fails else 0


def run_gpu(a: Any) -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    res: dict[str, Any] = {}
    for name, fn in (("kernel_parity", gpu_kernel_parity), ("mlp_parity", gpu_mlp_parity),
                     ("model_parity_1024_16_mbs2", gpu_model_parity), ("ddp_static_graph_smoke", gpu_ddp_static_graph_smoke)):
        if a.only and name not in a.only.split(","):
            continue
        t0 = time.time()
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            res[name] = {"pass": False, "error": repr(e)[:500]}
        res[name]["sec"] = round(time.time() - t0, 1)
        print(f"[g23a] {name} pass={res[name].get('pass')} ({res[name]['sec']} s)", flush=True)
    res["fails"] = [k for k, v in res.items() if isinstance(v, dict) and not v.get("pass")]
    if a.json:
        _write(a.json, "gpu" if not a.only else f"gpu_{a.only.replace(',', '_')}", {"result": res})
    print("[g23a] fails", res["fails"])
    return 1 if res["fails"] else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("cpu", "gpu", "bench", "compare"))
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--precision", default="mxfp8_fp8sdpa", choices=G.PRECISIONS)
    ap.add_argument("--img", type=int, default=1024)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--rep", type=int, default=0, help="bench: repeat run (tag *_rep) -> run-to-run noise floor")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.mode == "cpu":
        return run_cpu(a.json)
    if a.mode == "gpu":
        return run_gpu(a)
    if a.mode == "bench":
        return run_bench(a)
    return run_compare(a)


if __name__ == "__main__":
    sys.exit(main())
