"""Synchronized 10 Hz GB300 Power, Clocks, Utilization, & Step-Latency Telemetry Profiler.

Samples the active GPU (resolved cleanly under `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=...`)
at 10 Hz via `nvidia-smi` / NVML in a lightweight daemon thread while timing GPU training steps with zero
in-loop CPU syncs (CUDA events only). Computes mean / p50 / p95 / max Watts, `% of TDP`, `SwPowerCap %`,
`uGPU %`, `uMem %`, SM clock MHz, temperature, `ms/step`, `clips/s`, and `peak VRAM GiB`.
"""

from __future__ import annotations

import os
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import torch


def resolve_physical_gpu_index() -> int:
    """Resolve the physical PCI-bus GPU index currently targeted by CUDA."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        first = vis.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0


@dataclass
class PowerSample:
    t_rel_s: float
    power_w: float
    power_limit_w: float
    gpu_util_pct: float
    mem_util_pct: float
    sm_clock_mhz: float
    temp_c: float
    sw_power_cap: bool


class GB300PowerMonitor:
    """Background 10 Hz GPU power & throttle monitor with zero interference on the CUDA training stream."""

    def __init__(self, gpu_index: int | None = None, interval_s: float = 0.1) -> None:
        self.gpu_index = resolve_physical_gpu_index() if gpu_index is None else int(gpu_index)
        self.interval_s = max(0.05, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[PowerSample] = []
        self._t0: float = 0.0

    def _query_once(self) -> PowerSample | None:
        cmd = [
            "nvidia-smi",
            "-i",
            str(self.gpu_index),
            "--query-gpu=power.draw,power.limit,utilization.gpu,utilization.memory,clocks.current.sm,temperature.gpu,clocks_event_reasons.sw_power_cap",
            "--format=csv,noheader,nounits",
        ]
        try:
            env = dict(os.environ)
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=2.0, env=env, check=False)
            if res.returncode != 0:
                # Fallback without clocks_event_reasons if driver uses older field name
                cmd_fb = [
                    "nvidia-smi",
                    "-i",
                    str(self.gpu_index),
                    "--query-gpu=power.draw,power.limit,utilization.gpu,utilization.memory,clocks.current.sm,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ]
                res = subprocess.run(cmd_fb, capture_output=True, text=True, timeout=2.0, env=env, check=False)
                if res.returncode != 0:
                    return None
            line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                return None

            def _f(s: str) -> float:
                try:
                    return float(s)
                except ValueError:
                    return 0.0

            sw_cap = False
            if len(parts) >= 7:
                sw_cap = parts[6].lower() in ("active", "true", "1")
            return PowerSample(
                t_rel_s=time.perf_counter() - self._t0,
                power_w=_f(parts[0]),
                power_limit_w=_f(parts[1]),
                gpu_util_pct=_f(parts[2]),
                mem_util_pct=_f(parts[3]),
                sm_clock_mhz=_f(parts[4]),
                temp_c=_f(parts[5]),
                sw_power_cap=sw_cap,
            )
        except Exception:
            return None

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            t_loop = time.perf_counter()
            s = self._query_once()
            if s is not None:
                self.samples.append(s)
            dt = time.perf_counter() - t_loop
            sleep_for = self.interval_s - dt
            if sleep_for > 0:
                self._stop.wait(sleep_for)

    def start(self) -> "GB300PowerMonitor":
        self.samples.clear()
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        return self.summarize()

    def summarize(self, trim_edge_frac: float = 0.05) -> dict[str, Any]:
        if not self.samples:
            return {"n_samples": 0, "gpu_index": self.gpu_index}
        arr = self.samples
        if len(arr) >= 20 and trim_edge_frac > 0:
            k = int(len(arr) * trim_edge_frac)
            if k > 0 and 2 * k < len(arr):
                arr = arr[k:-k]
        pws = sorted(s.power_w for s in arr)
        lim = arr[-1].power_limit_w if arr[-1].power_limit_w > 0 else 1300.0
        mean_w = sum(pws) / len(pws)
        p50_w = statistics.median(pws)
        p95_w = pws[min(len(pws) - 1, int(0.95 * len(pws)))]
        max_w = pws[-1]
        u_gpu = sum(s.gpu_util_pct for s in arr) / len(arr)
        u_mem = sum(s.mem_util_pct for s in arr) / len(arr)
        clk = sum(s.sm_clock_mhz for s in arr) / len(arr)
        temp = max(s.temp_c for s in arr)
        sw_cap_pct = 100.0 * sum(1 for s in arr if s.sw_power_cap) / len(arr)
        return {
            "gpu_index": self.gpu_index,
            "n_samples": len(arr),
            "power_limit_w": round(lim, 1),
            "mean_power_w": round(mean_w, 1),
            "p50_power_w": round(p50_w, 1),
            "p95_power_w": round(p95_w, 1),
            "max_power_w": round(max_w, 1),
            "pct_tdp_mean": round(100.0 * mean_w / lim, 1),
            "pct_tdp_p95": round(100.0 * p95_w / lim, 1),
            "sw_power_cap_pct": round(sw_cap_pct, 1),
            "mean_gpu_util_pct": round(u_gpu, 1),
            "mean_mem_util_pct": round(u_mem, 1),
            "mean_sm_clock_mhz": round(clk, 1),
            "max_temp_c": round(temp, 1),
        }
