#!/usr/bin/env python3
"""Ablation 1: Single-GPU O(d^2) vs O(d^3) dimension scaling microbenchmark on B300.

Measures steady-state and amortized per-step latency across matrix dimensions
`d in {512, 1024, 1536, 2048, 3072, 4096, 6144}` for:
  1. `eigh`: exact FP32 `torch.linalg.eigh`
  2. `fresh_chol_q1` / `fresh_chol_q4`: fresh `cholesky_ex + solve_triangular`
  3. `cans`: official 10-step Scaled-CANS FP16+FP32-accum coupled Newton-Schulz
  4. `muon_ns`: 5-step BF16 Muon Newton-Schulz orthogonalization
  5. `it_cancels_k1_steady` & `it_cancels_k1_amort`: Kernel 1 rank-k update (q=4 poles)
  6. `it_cancels_k2_steady` & `it_cancels_k2_amort`: Kernel 2 double-sided (P, Aw) rank-k update

Fits log-log power-law exponents `t ~ d^alpha` and writes `results/ablation_dim_scaling.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from second_opt.optimizers.it_cancels import (
    batched_cholesky_inv_and_aw_refresh,
    batched_cholesky_inv_rankk_update_,
    batched_cholesky_inv_refresh,
    batched_doublesided_sym_rankk_update_,
    compute_rational_poles,
    estimate_max_eigenvalue,
    no_tf32,
)

DEFAULT_DIMS = [512, 1024, 1536, 2048, 3072, 4096, 6144]
DEFAULT_OUTPUT = Path("/home/catid/second/results/ablation_dim_scaling.json")

# Official Scaled-CANS constants (Spec Appendix A.2)
_CANS_COEFFS = [
    (5.182503604966906, -5.178098480082684),
    (2.586120737395915, -0.6479542005271643),
    (2.567364126726186, -0.6454968804392178),
    (2.520560084348265, -0.6393528082067044),
    (2.410759275435182, -0.6248683598710716),
    (2.1883348130094173, -0.5952022073798908),
    (1.8595760874873613, -0.5504490972723968),
    (1.589020160467417, -0.5126569802066718),
    (1.5051653981684994, -0.5007377068751799),
    (1.5, -0.5),
]
_CANS_M = 16384.0
_CANS_Z_MAX = [1.0, 5.183, 13.403, 34.409, 86.731, 209.09, 457.55, 850.85, 1352.0, 2035.0, 3052.5]
_CANS_Y_MAX = [1.0, 1.297, 1.726, 1.473, 1.545, 1.415, 1.273, 1.148, 1.0, 1.0, 1.0]
_CANS_P_MAX = [1.0, 3.98, 3.95, 3.88, 3.71, 3.32, 2.60, 1.73, 1.15, 1.008, 1.0]


def _run_scaled_cans(S: torch.Tensor) -> torch.Tensor:
    """Reference 10-step Scaled-CANS inverse square root (Spec Appendix A.2)."""
    B, d, _ = S.shape
    device = S.device
    use_fp16 = device.type == "cuda"
    eye = torch.eye(d, device=device, dtype=torch.float32).unsqueeze(0).expand(B, d, d)

    lmax = estimate_max_eigenvalue(S).clamp_min(1e-12)
    scale0 = 1.01 * lmax
    s_y0 = _CANS_M / _CANS_Y_MAX[0]
    Y = S * (s_y0 / scale0)[:, None, None]

    a0, b0 = _CANS_COEFFS[0]
    s_z1 = _CANS_M / _CANS_Z_MAX[1]
    s_y1 = _CANS_M / _CANS_Y_MAX[1]
    Y0_norm = Y / s_y0
    Z = s_z1 * (a0 * eye + b0 * Y0_norm)
    Y = s_y1 * (a0 * Y0_norm + b0 * (Y0_norm @ Y0_norm))

    for k in range(1, 9):
        ak, bk = _CANS_COEFFS[k]
        s_zk = _CANS_M / _CANS_Z_MAX[k]
        s_yk = _CANS_M / _CANS_Y_MAX[k]
        s_pk = _CANS_M / _CANS_P_MAX[k]
        s_zn = _CANS_M / _CANS_Z_MAX[k + 1]
        s_yn = _CANS_M / _CANS_Y_MAX[k + 1]
        alpha_p = s_pk / (s_zk * s_yk)
        if use_fp16:
            P = torch.bmm(Z.half(), Y.half(), out_dtype=torch.float32) * alpha_p
            Y = torch.baddbmm(
                Y,
                Y.half(),
                P.half(),
                beta=(ak * s_yn / s_yk),
                alpha=(bk * s_yn / (s_yk * s_pk)),
                out_dtype=torch.float32,
            )
            Z = torch.baddbmm(
                Z,
                P.half(),
                Z.half(),
                beta=(ak * s_zn / s_zk),
                alpha=(bk * s_zn / (s_zk * s_pk)),
                out_dtype=torch.float32,
            )
        else:
            P = (Z @ Y) * alpha_p
            Y = (ak * s_yn / s_yk) * Y + (bk * s_yn / (s_yk * s_pk)) * (Y @ P)
            Z = (ak * s_zn / s_zk) * Z + (bk * s_zn / (s_zk * s_pk)) * (P @ Z)

    a9, b9 = _CANS_COEFFS[9]
    s_z9 = _CANS_M / _CANS_Z_MAX[9]
    s_y9 = _CANS_M / _CANS_Y_MAX[9]
    s_p9 = _CANS_M / _CANS_P_MAX[9]
    s_z10 = _CANS_M / _CANS_Z_MAX[10]
    if use_fp16:
        P = torch.bmm(Z.half(), Y.half(), out_dtype=torch.float32) * (s_p9 / (s_z9 * s_y9))
        Z = torch.baddbmm(
            Z,
            P.half(),
            Z.half(),
            beta=(a9 * s_z10 / s_z9),
            alpha=(b9 * s_z10 / (s_z9 * s_p9)),
            out_dtype=torch.float32,
        )
    else:
        P = (Z @ Y) * (s_p9 / (s_z9 * s_y9))
        Z = (a9 * s_z10 / s_z9) * Z + (b9 * s_z10 / (s_z9 * s_p9)) * (P @ Z)

    out = Z / (s_z10 * torch.sqrt(scale0)[:, None, None])
    return 0.5 * (out + out.mT)


def _run_muon_ns5(G: torch.Tensor) -> torch.Tensor:
    """5-step quintic BF16 Newton-Schulz orthogonalization (Muon baseline)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.to(torch.bfloat16 if G.is_cuda else torch.float32)
    norm = X.flatten(1).norm(dim=1).clamp_min(1e-7)
    X = X / norm[:, None, None]
    for _ in range(5):
        A = torch.bmm(X, X.mT)
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    return X


def _time_op(fn: Callable[[], Any], device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize(device)
        return float(ev0.elapsed_time(ev1)) / float(iters)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


def fit_power_law_slope(dims: list[int], times_ms: list[float], min_dim: int = 1024) -> float | None:
    pairs = [(d, t) for d, t in zip(dims, times_ms) if d >= min_dim and t > 0 and math.isfinite(t)]
    if len(pairs) < 2:
        pairs = [(d, t) for d, t in zip(dims, times_ms) if t > 0 and math.isfinite(t)]
    if len(pairs) < 2:
        return None
    xs = np.log(np.array([p[0] for p in pairs], dtype=np.float64))
    ys = np.log(np.array([p[1] for p in pairs], dtype=np.float64))
    slope, _ = np.polyfit(xs, ys, 1)
    return float(slope)


def run_scaling_benchmark(
    dims: list[int],
    *,
    batch_size: int = 8,
    q_poles: int = 4,
    sketch_rank: int = 4,
    refresh_freq: int = 25,
    warmup: int = 3,
    iters: int = 10,
    device_str: str = "cuda:0",
    seed: int = 42,
) -> dict[str, Any]:
    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(seed)

    sigmas_np, _, _ = compute_rational_poles(alpha=0.5, lmin=1e-4, lmax=4.0, q=q_poles)
    shifts = sigmas_np.to(device=device, dtype=torch.float32)

    records: list[dict[str, Any]] = []
    for d in dims:
        eff_iters = iters if d <= 2048 else max(2, iters // 2)
        eff_eigh_iters = min(eff_iters, 3 if d >= 3072 else eff_iters)

        # Construct well-conditioned batched SPD matrices (B, d, d)
        A = torch.randn(batch_size, d, d, device=device, dtype=torch.float32) / math.sqrt(d)
        S = (A @ A.mT) + 0.1 * torch.eye(d, device=device, dtype=torch.float32).unsqueeze(0)
        S = 0.5 * (S + S.mT)
        Z = torch.randn(batch_size, d, sketch_rank, device=device, dtype=torch.float32) * (0.05 / math.sqrt(d))
        damping = torch.full((batch_size,), 0.05, device=device, dtype=torch.float32)

        t_eigh = _time_op(lambda: torch.linalg.eigh(S), device, warmup=min(2, warmup), iters=eff_eigh_iters)
        t_chol_q1 = _time_op(
            lambda: batched_cholesky_inv_refresh(S, shifts=None),
            device,
            warmup=warmup,
            iters=eff_iters,
        )
        t_chol_q4 = _time_op(
            lambda: batched_cholesky_inv_refresh(S, shifts=shifts),
            device,
            warmup=warmup,
            iters=eff_iters,
        )
        t_chol_k2 = _time_op(
            lambda: batched_cholesky_inv_and_aw_refresh(S, damping),
            device,
            warmup=warmup,
            iters=eff_iters,
        )
        t_cans = _time_op(lambda: _run_scaled_cans(S), device, warmup=warmup, iters=eff_iters)
        t_muon = _time_op(lambda: _run_muon_ns5(A), device, warmup=warmup, iters=eff_iters)

        # K1 steady-state (copy base P once outside timing; small Z keeps P stable across few iters)
        P_k1 = batched_cholesky_inv_refresh(S, shifts=shifts)
        t_k1_steady = _time_op(
            lambda: batched_cholesky_inv_rankk_update_(P_k1, Z),
            device,
            warmup=warmup,
            iters=eff_iters,
        )
        t_k1_amort = ((refresh_freq - 1) * t_k1_steady + t_chol_q4) / float(refresh_freq)

        # K2 steady-state
        P_k2, Aw_k2 = batched_cholesky_inv_and_aw_refresh(S, damping)
        t_k2_steady = _time_op(
            lambda: batched_doublesided_sym_rankk_update_(P_k2, Aw_k2, Z, symmetrize=True),
            device,
            warmup=warmup,
            iters=eff_iters,
        )
        t_k2_amort = ((refresh_freq - 1) * t_k2_steady + t_chol_k2) / float(refresh_freq)

        rec = {
            "d": int(d),
            "eigh_ms": t_eigh,
            "fresh_chol_q1_ms": t_chol_q1,
            "fresh_chol_q4_ms": t_chol_q4,
            "cans_ms": t_cans,
            "muon_ns_ms": t_muon,
            "it_cancels_k1_steady_ms": t_k1_steady,
            "it_cancels_k1_amort_ms": t_k1_amort,
            "it_cancels_k2_steady_ms": t_k2_steady,
            "it_cancels_k2_amort_ms": t_k2_amort,
            "speedup_k1_steady_vs_eigh": t_eigh / max(t_k1_steady, 1e-9),
            "speedup_k1_amort_vs_eigh": t_eigh / max(t_k1_amort, 1e-9),
            "speedup_k2_steady_vs_eigh": t_eigh / max(t_k2_steady, 1e-9),
            "speedup_k2_amort_vs_eigh": t_eigh / max(t_k2_amort, 1e-9),
        }
        records.append(rec)
        print(
            f"d={d:4d} | eigh={t_eigh:7.2f}ms | chol(q4)={t_chol_q4:6.2f}ms | "
            f"cans={t_cans:6.2f}ms | muon_ns={t_muon:5.2f}ms | "
            f"K1={t_k1_steady:5.2f}ms (amort={t_k1_amort:5.2f}ms, {rec['speedup_k1_amort_vs_eigh']:5.1f}x) | "
            f"K2={t_k2_steady:5.2f}ms (amort={t_k2_amort:5.2f}ms, {rec['speedup_k2_amort_vs_eigh']:5.1f}x)",
            flush=True,
        )
        del A, S, Z, P_k1, P_k2, Aw_k2
        if device.type == "cuda":
            torch.cuda.empty_cache()

    series_keys = [
        "eigh_ms",
        "fresh_chol_q1_ms",
        "fresh_chol_q4_ms",
        "cans_ms",
        "muon_ns_ms",
        "it_cancels_k1_steady_ms",
        "it_cancels_k1_amort_ms",
        "it_cancels_k2_steady_ms",
        "it_cancels_k2_amort_ms",
    ]
    slopes = {
        k: fit_power_law_slope([r["d"] for r in records], [r[k] for r in records])
        for k in series_keys
    }
    return {
        "config": {
            "dims": dims,
            "batch_size": batch_size,
            "q_poles": q_poles,
            "sketch_rank": sketch_rank,
            "refresh_freq": refresh_freq,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        },
        "power_law_slopes": slopes,
        "records": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ablation 1: O(d^2) vs O(d^3) dimension scaling")
    parser.add_argument(
        "--dims",
        type=str,
        default=",".join(str(d) for d in DEFAULT_DIMS),
        help="Comma-separated matrix dimensions",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--q-poles", type=int, default=4)
    parser.add_argument("--sketch-rank", type=int, default=4)
    parser.add_argument("--refresh-freq", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    dims = [int(x.strip()) for x in args.dims.split(",") if x.strip()]
    if args.dry_run:
        print(
            f"[dry-run] ablation_scaling: dims={dims} B={args.batch_size} "
            f"q={args.q_poles} k={args.sketch_rank} q_ref={args.refresh_freq} "
            f"device={args.device} -> {args.output}"
        )
        return 0

    with no_tf32():
        pass  # Verify context manager import/availability
    result = run_scaling_benchmark(
        dims,
        batch_size=args.batch_size,
        q_poles=args.q_poles,
        sketch_rank=args.sketch_rank,
        refresh_freq=args.refresh_freq,
        warmup=args.warmup,
        iters=args.iters,
        device_str=args.device,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nSaved dimension scaling ablation -> {args.output}")
    print("Fitted power-law slopes:", json.dumps(result["power_law_slopes"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
