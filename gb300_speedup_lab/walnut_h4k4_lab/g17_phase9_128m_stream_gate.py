#!/usr/bin/env python3
"""Task G17-B (Lane 3, streaming / inference-speed part): 1,100-frame streaming gate + >= 166 FPS at 512^2, K_mem=16 for the
REAL 128M SPRINT-VOS v2 + QM-K2 (16 queries = 8 FG + 8 BG, `carry="convex"`) student.

Model under test: `phase7_128m_online_distill.build_phase7_student_128m(dev, img_size=512, t_len=8, with_qm=True).eval()`
(QM refiner zero-init params -> `normal_(0, 0.02)`, as the G12 / G15 benches), BF16 weight pre-cast
(`g12_phase9_e2e_kd_dagger_polish.prepare_g12_fast_stream_model`) and the per-tick CUDA graph of
`Phase7OnlineStreamer(Phase7StreamConfig(k_mem=16, kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True))`.

Speedup (zero numerical difference)
-----------------------------------
A profile of the graphed 512^2 / K16 tick (1,821 kernels, 5.96 ms) shows ~0.75 ms (12.6 %) in TWO calls of
`torch.softmax(sim, dim=-2)` on the `[1, 1, 1024, 1024]` FP32 similarity of the dual-softmax cycle check
(`stateful_streaming_128m._anchor_cv_v2_step`, encoder + mid-trunk anchor CV). For `inner_size = 1024 > 64` PyTorch
picks `cunn_SpatialSoftMaxForward` with `block = (1, 1024)` and `grid = (1, 1)`: ONE CTA, every thread walks its
column serially three times (max, sum of exp, write) -> ~370 us per call on a 148-SM GB300.

`g17_spatial_softmax` reproduces that kernel's arithmetic EXACTLY with 3 parallel Triton kernels (no atomics):
  1. `_g17_smx_colmax_exp`: per-column max (order-free: `max` is exact; the `a < b ? b : a` selection is kept, and a
     NaN column yields NaN outputs either way), then `e = exp(x - max)` (libdevice `expf` == CUDA `std::exp`) for every
     element, written into the output buffer;
  2. `_g17_smx_colsum_serial`: per-column `sum` accumulated strictly in row order `d = 0, 1, ..., D-1` (the serial
     loop's order; loads are unrolled, the FP32 add chain is not reassociated);
  3. `_g17_smx_div`: `y = e / sum` with IEEE round-to-nearest division (`div.rn.f32`, == CUDA `/` without fast-math).
-> 30 us per call (12x), bit-identical outputs (adversarial fuzz incl. +-inf / NaN / signed zeros / all -inf columns,
   uneven shapes: see `softmax_bitexact_fuzz`). It is routed in ONLY for the streamer instances built here, via a
   `TorchFunctionMode` entered inside `_run_single_tick` (so it is captured into the tick's CUDA graph); every other
   op / module / process is untouched (no module-level patches).

Gates (each function returns a JSON-able dict)
----------------------------------------------
  * `stream_gate_regimes` -- 1,100-frame gate per input regime (normal, x1e3, x1e4, all-zero, alternating extreme),
    for the optimized native and controller-gated policy streamers:
      (a) allocated AND reserved bytes recorded at EVERY post-capture tick (drift = max - min over >= 1,000 ticks; the
          frames 64 / 256 / 512 / 1024 values are logged), in a timed pass and in the bound pass;
      (b) zero-sync per-tick device accumulators on `state.qm_state` `[B, 16, 256]`: per-element envelope
          `|q_t[i]| <= max(|q_0[i]|, sqrt(D_q) * |w_new[i]|)`, the L2 envelope `||q_t|| <= ||that elementwise bound||`
          (implied by the per-element one) and the literal `||q_t|| <= max(||q_0||, sqrt(D_q) * max|w_new|)` form, plus
          NaN / Inf counts (q_0 = the state after the t = 0 prompt tick, which is itself a convex mix of the seed).
          All three are gated with ONE BF16 rounding factor (1 + 2^-7) because the state is stored in BF16; the
          no-tolerance counts are reported too. Note: the gate `g = sigmoid(state_gate_proj(...))` is PER ELEMENT
          (`Linear(512 -> 256)`), so only the per-element envelope (and the L2 norm of it) is a theorem; the literal
          `max(||q_0||, sqrt(D_q) max|w|)` L2 form is not (elementwise convex mixing can exceed both norms), and with
          `w_new = 1` the state sits right at `||q|| ~ 16`, exceeding it by <= 0.2 % without the BF16 factor;
      (c) exact future-frame no-leak: frames t > t0 replaced by noise, outputs + per-tick QM state + the full streamer
          state (+ controller buffers) at t <= t0 bit-identical.
  * `fps_bench` -- median / min over 3 reps x 1,100 frames of the reference and optimized native + policy streamers.
  * `bitexact_opt_vs_ref` -- optimized vs unoptimized over >= 121 graphed frames: mask / occ / QM-coarse logits,
    q_score, mem_steps, per-tick QM state, controller action / log-prob / features / GRU state, full final state.
  * `ptx_gate` -- ptxas sm_103a `-O3` and `-O3 -lineinfo --regAllocOptLevel=2` spills, atomics, divergent barriers.

Zero edits to any other module.
"""

from __future__ import annotations

import dataclasses
import json
import math
import statistics
import time
from typing import Any

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

from gb300_speedup_lab.walnut_h4k4_lab import g12_grpo_controller_harness as G
from gb300_speedup_lab.walnut_h4k4_lab import g12_phase9_e2e_kd_dagger_polish as g12
from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7

FPS_GATE = 166.0
LOG_FRAMES = (64, 256, 512, 1024)
REGIMES = ("normal", "adv_x1e3", "adv_x1e4", "zeros", "alternating_extreme")
BF16_ROUND = 1.0 + 2.0 ** -7       # one BF16 rounding factor (BF16 state); FP32 states use FP32_ROUND
FP32_ROUND = 1.0 + 2.0 ** -20

# =============================================================================
# 1. Bit-exact parallel replacement of PyTorch's serial `cunn_SpatialSoftMaxForward`
# =============================================================================

_SMX_CFG = {"BI1": 32, "BD1": 128, "NW1": 8, "BI2": 32, "UNROLL": 32, "NW2": 1, "BI3": 64, "BD3": 64, "NW3": 4}
_KERNELS: Any = None
_PTX_SINK: list[Any] | None = None   # set by `ptx_gate` to collect the compiled kernels


def _smx_kernels() -> Any:
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    LOWEST = tl.constexpr(-3.4028234663852886e38)   # at::numeric_limits<float>::lowest()

    @triton.jit
    def _g17_smx_colmax_exp(x_ptr, y_ptr, DIM, INNER, BI: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0)
        nib = tl.cdiv(INNER, BI)
        o = pid // nib
        ib = pid - o * nib
        cols = ib * BI + tl.arange(0, BI)
        cm = cols < INNER
        base = o.to(tl.int64) * DIM * INNER
        rows = tl.arange(0, BD)
        mx = tl.full([BI], LOWEST, tl.float32)
        for d0 in range(0, DIM, BD):
            r = d0 + rows
            m2 = (r < DIM)[:, None] & cm[None, :]
            v = tl.load(x_ptr + base + r[:, None].to(tl.int64) * INNER + cols[None, :], mask=m2, other=LOWEST)
            tm = tl.max(v, axis=0)
            mx = tl.where(mx < tm, tm, mx)
        for d0 in range(0, DIM, BD):
            r = d0 + rows
            m2 = (r < DIM)[:, None] & cm[None, :]
            off = base + r[:, None].to(tl.int64) * INNER + cols[None, :]
            v = tl.load(x_ptr + off, mask=m2, other=0.0)
            tl.store(y_ptr + off, libdevice.exp(v - mx[None, :]), mask=m2)

    @triton.jit
    def _g17_smx_colsum_serial(y_ptr, s_ptr, DIM, INNER, BI: tl.constexpr, UNROLL: tl.constexpr):
        pid = tl.program_id(0)
        nib = tl.cdiv(INNER, BI)
        o = pid // nib
        ib = pid - o * nib
        cols = ib * BI + tl.arange(0, BI)
        cm = cols < INNER
        base = o.to(tl.int64) * DIM * INNER
        s = tl.zeros([BI], tl.float32)
        for d0 in range(0, DIM, UNROLL):
            for u in tl.static_range(UNROLL):           # strict row order d = 0, 1, ..., DIM - 1 (tail adds +0.0)
                d = d0 + u
                e = tl.load(y_ptr + base + d.to(tl.int64) * INNER + cols, mask=cm & (d < DIM), other=0.0)
                s = s + e
        tl.store(s_ptr + o.to(tl.int64) * INNER + cols, s, mask=cm)

    @triton.jit
    def _g17_smx_div(y_ptr, s_ptr, DIM, INNER, NRB, BI: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0)
        nib = tl.cdiv(INNER, BI)
        rb = pid % NRB
        t = pid // NRB
        ib = t % nib
        o = t // nib
        cols = ib * BI + tl.arange(0, BI)
        cm = cols < INNER
        r = rb * BD + tl.arange(0, BD)
        m2 = (r < DIM)[:, None] & cm[None, :]
        off = o.to(tl.int64) * DIM * INNER + r[:, None].to(tl.int64) * INNER + cols[None, :]
        s = tl.load(s_ptr + o.to(tl.int64) * INNER + cols, mask=cm, other=1.0)
        e = tl.load(y_ptr + off, mask=m2, other=0.0)
        tl.store(y_ptr + off, tl.math.div_rn(e, s[None, :]), mask=m2)

    _KERNELS = (_g17_smx_colmax_exp, _g17_smx_colsum_serial, _g17_smx_div, triton)
    return _KERNELS


def g17_softmax_eligible(x: Any, dim: Any, dtype: Any = None) -> bool:
    """True iff `torch.softmax(x, dim)` runs PyTorch's SERIAL spatial kernel and `g17_spatial_softmax` reproduces it.

    Requires a contiguous FP32 CUDA input with no autograd, `dtype in (None, float32)` and `inner_size > 64`
    (then `SpatialSoftMax_getBlockSize` gives `dim_threads = 1`: per-column serial loops)."""
    if not isinstance(x, torch.Tensor) or not isinstance(dim, int) or isinstance(dim, bool):
        return False
    if dtype is not None and dtype != torch.float32:
        return False
    if not x.is_cuda or x.dtype != torch.float32 or x.dim() < 2 or not x.is_contiguous() or x.numel() == 0:
        return False
    if x.requires_grad and torch.is_grad_enabled():
        return False
    if x.numel() >= 2 ** 31:
        return False
    nd = x.dim()
    d = dim + nd if dim < 0 else dim
    if not (0 <= d < nd - 1):
        return False
    inner = 1
    for s in x.shape[d + 1:]:
        inner *= int(s)
    return inner > 64


def g17_spatial_softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Bit-identical to `torch.softmax(x, dim)` for every `g17_softmax_eligible` input (3 launches, 0 atomics,
    0 host syncs, CUDA-graph capturable)."""
    if not g17_softmax_eligible(x, dim):
        raise ValueError("g17_spatial_softmax: input not eligible (see g17_softmax_eligible)")
    k1, k2, k3, triton = _smx_kernels()
    nd = x.dim()
    d = dim + nd if dim < 0 else dim
    D = int(x.shape[d])
    inner = 1
    for s in x.shape[d + 1:]:
        inner *= int(s)
    outer = x.numel() // (D * inner)
    c = _SMX_CFG
    y = torch.empty_like(x)
    s = torch.empty(outer * inner, device=x.device, dtype=torch.float32)
    ks = [
        k1[(outer * triton.cdiv(inner, c["BI1"]),)](x, y, D, inner, BI=c["BI1"], BD=c["BD1"], num_warps=c["NW1"],
                                                     enable_fp_fusion=False),
        k2[(outer * triton.cdiv(inner, c["BI2"]),)](y, s, D, inner, BI=c["BI2"], UNROLL=c["UNROLL"], num_warps=c["NW2"],
                                                     enable_fp_fusion=False),
    ]
    nrb = triton.cdiv(D, c["BD3"])
    ks.append(k3[(outer * triton.cdiv(inner, c["BI3"]) * nrb,)](y, s, D, inner, nrb, BI=c["BI3"], BD=c["BD3"],
                                                                num_warps=c["NW3"], enable_fp_fusion=False))
    if _PTX_SINK is not None:
        _PTX_SINK.extend(ks)
    return y


_SOFTMAX_FUNCS = {torch.softmax, torch.nn.functional.softmax, torch.Tensor.softmax, torch.special.softmax}


def _softmax_args(func: Any, args: tuple, kwargs: dict) -> tuple[Any, Any, Any] | None:
    """(input, dim, dtype) of a softmax call, or None if the call form is not recognised."""
    try:
        x = args[0] if args else kwargs.get("input", kwargs.get("self"))
        rest = list(args[1:])
        if func is torch.nn.functional.softmax:
            dim = rest[0] if rest else kwargs.get("dim")
            dtype = rest[2] if len(rest) > 2 else kwargs.get("dtype")
        else:
            dim = rest[0] if rest else kwargs.get("dim")
            dtype = rest[1] if len(rest) > 1 else kwargs.get("dtype")
        return x, dim, dtype
    except Exception:  # pragma: no cover - defensive
        return None


class G17SoftmaxMode(TorchFunctionMode):
    """Routes eligible softmax calls to `g17_spatial_softmax` (bit-identical); everything else passes through."""

    def __init__(self, stats: dict[str, int] | None = None) -> None:
        super().__init__()
        self.stats = stats if stats is not None else {}

    def __torch_function__(self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        kwargs = kwargs or {}
        if func in _SOFTMAX_FUNCS:
            a = _softmax_args(func, args, kwargs)
            if a is not None and g17_softmax_eligible(*a):
                self.stats["g17_softmax"] = self.stats.get("g17_softmax", 0) + 1
                return g17_spatial_softmax(a[0], a[1])
            self.stats["softmax_passthrough"] = self.stats.get("softmax_passthrough", 0) + 1
        return func(*args, **kwargs)


# =============================================================================
# 2. Optimized streamers (instance-level: subclasses, no module patches)
# =============================================================================


class _G17FastTickMixin:
    """Enters `G17SoftmaxMode` around every tick (eager, capture and therefore every graph replay)."""

    g17_fast: bool = True

    def _g17_setup(self, fast: bool) -> None:
        self.g17_fast = bool(fast)
        self.g17_stats: dict[str, int] = {}

    def _run_single_tick(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        if not self.g17_fast:
            return super()._run_single_tick(*args, **kwargs)  # type: ignore[misc]
        with G17SoftmaxMode(self.g17_stats):
            return super()._run_single_tick(*args, **kwargs)  # type: ignore[misc]


class G17FastPhase7Streamer(_G17FastTickMixin, p7.Phase7OnlineStreamer):
    """`Phase7OnlineStreamer` + the bit-exact parallel spatial softmax (`fast=False`: exactly the reference)."""

    def __init__(self, model: nn.Module, cfg: p7.Phase7StreamConfig | None = None, *, fast: bool = True) -> None:
        super().__init__(model, cfg)
        self._g17_setup(fast)


_G17_MEM_CLS: Any = None


def g17_mem_streamer_class() -> Any:
    """`G17FastMemControlledStreamer(_G17FastTickMixin, MemControlledStreamer)` (built lazily, like G12's class)."""
    global _G17_MEM_CLS
    if _G17_MEM_CLS is None:
        base = G.mem_streamer_class()

        class G17FastMemControlledStreamer(_G17FastTickMixin, base):  # type: ignore[valid-type, misc]
            def __init__(self, model: nn.Module, cfg: Any, controller: G.CausalControllerGRU64,
                         mem_cfg: G.MemControlConfig | None = None, *, fast: bool = True) -> None:
                super().__init__(model, cfg, controller, mem_cfg)
                self._g17_setup(fast)

        _G17_MEM_CLS = G17FastMemControlledStreamer
    return _G17_MEM_CLS


def stream_config(k_mem: int = 16, *, cuda_graph: bool = True) -> p7.Phase7StreamConfig:
    return p7.Phase7StreamConfig(k_mem=int(k_mem), kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True,
                                 cuda_graph=bool(cuda_graph))


def make_controller(k_mem: int, device: torch.device, seed: int = 3) -> G.CausalControllerGRU64:
    torch.manual_seed(seed)
    M = int(k_mem) - 2
    return G.CausalControllerGRU64(G.mem_feat_dim(M), G.mem_n_actions(M)).to(device)


def make_streamer(fast_model: nn.Module, kind: str, *, k_mem: int = 16, ctrl: G.CausalControllerGRU64 | None = None,
                  decision_every: int = 2, cuda_graph: bool = True) -> Any:
    """kind: native_ref | native_opt | policy_ref | policy_opt (`_ref` = the unmodified G12 / Phase-7 classes)."""
    cfg = stream_config(k_mem, cuda_graph=cuda_graph)
    if kind == "native_ref":
        return p7.Phase7OnlineStreamer(fast_model, cfg)
    if kind == "native_opt":
        return G17FastPhase7Streamer(fast_model, cfg, fast=True)
    mcfg = G.MemControlConfig(decision_every=int(decision_every), default_mode="policy")
    if ctrl is None:
        raise ValueError("policy streamers need a controller")
    if kind == "policy_ref":
        return G.MemControlledStreamer(fast_model, cfg, ctrl, mcfg)
    if kind == "policy_opt":
        return g17_mem_streamer_class()(fast_model, cfg, ctrl, mcfg, fast=True)
    raise ValueError(kind)


def _close(st: Any) -> None:
    if hasattr(st, "close"):
        st.close()


# =============================================================================
# 3. Model + input regimes
# =============================================================================


def build_g17_model(S: int = 512, device: torch.device | None = None, seed: int = 1) -> nn.Module:
    """Real 128M SPRINT-VOS v2 + QM-K2 student, eval, QM zero-init params -> N(0, 0.02); asserts the convex carry."""
    dev = device or torch.device("cuda")
    torch.manual_seed(seed)
    model = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True).eval()
    with torch.no_grad():
        for _n, p in model.qm_refiner.named_parameters():
            if bool((p == 0).all()):
                p.normal_(0.0, 0.02)
    qm = model.qm_refiner
    assert qm.carry_mode == "convex", qm.carry_mode
    assert int(qm.num_queries) == 16 and int(qm.d_q) == 256, (qm.num_queries, qm.d_q)
    return model


def prompt_mask(S: int, device: torch.device) -> torch.Tensor:
    pm = torch.zeros(1, 1, S, S, device=device)
    pm[:, :, S // 4: S // 2, S // 4: S // 2] = 1.0
    return pm


def regime_frames(regime: str, S: int, T: int, device: torch.device, seed: int = 11) -> torch.Tensor:
    """[1, T, 3, S, S] FP32 frames (the stream cycles them)."""
    g = torch.Generator(device=device).manual_seed(seed)
    shape = (1, T, 3, S, S)
    if regime == "normal":
        return torch.rand(shape, device=device, generator=g)
    if regime == "adv_x1e3":
        return torch.rand(shape, device=device, generator=g) * 1e3
    if regime == "adv_x1e4":
        return torch.randn(shape, device=device, generator=g) * 1e4
    if regime == "zeros":
        return torch.zeros(shape, device=device)
    if regime == "alternating_extreme":
        f = torch.empty(shape, device=device)
        for t in range(T):        # period 4: +1e4 U(0,1), all-zero, -1e4 U(0,1), 1e4 N(0,1)
            k = t % 4
            if k == 0:
                f[:, t] = torch.rand((1, 3, S, S), device=device, generator=g) * 1e4
            elif k == 1:
                f[:, t] = 0.0
            elif k == 2:
                f[:, t] = torch.rand((1, 3, S, S), device=device, generator=g) * -1e4
            else:
                f[:, t] = torch.randn((1, 3, S, S), device=device, generator=g) * 1e4
        return f
    raise ValueError(regime)


def prepare_fast_model(model: nn.Module, S: int, k_mem: int, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """BF16 weight pre-cast probed on normal frames (the probe only decides WHICH weights autocast casts)."""
    fr = regime_frames("normal", S, 20, device, seed=1)
    fast, info = g12.prepare_g12_fast_stream_model(model, stream_config(k_mem, cuda_graph=False), fr[:, 0],
                                                   prompt_mask(S, device), fr[:, 1:20])
    for p in fast.parameters():
        p.requires_grad_(False)
    return fast, info


# =============================================================================
# 4. Gate 1: per-regime 1,100-frame streaming gate
# =============================================================================


class QMBoundAccumulator:
    """Zero-sync per-tick envelope checks on `state.qm_state` (device accumulators; ONE host read in `result()`)."""

    def __init__(self, fast_model: nn.Module, q0: torch.Tensor) -> None:
        qm = fast_model.qm_refiner
        w = qm.state_norm_new.weight.detach().double()
        self.state_dtype = q0.dtype
        self.d_q = int(q0.shape[-1])
        sq = math.sqrt(self.d_q)
        self.tol = BF16_ROUND if q0.dtype == torch.bfloat16 else FP32_ROUND
        q0d = q0.detach().double()
        self.b_elem = torch.maximum(q0d.abs(), sq * w.abs().view(1, 1, -1))                    # [B, Q, D]
        self.b_l2_implied = torch.linalg.vector_norm(self.b_elem, dim=-1)                      # [B, Q]
        self.b_l2_literal = torch.clamp_min(torch.linalg.vector_norm(q0d, dim=-1), sq * float(w.abs().max()))
        dev = q0.device
        z = lambda: torch.zeros((), device=dev, dtype=torch.int64)  # noqa: E731
        self.n_elem, self.n_elem_strict = z(), z()
        self.n_l2i, self.n_l2i_strict = z(), z()
        self.n_l2l, self.n_l2l_strict = z(), z()
        self.n_nan, self.n_inf = z(), z()
        self.max_ratio_elem = torch.zeros((), device=dev, dtype=torch.float64)
        self.max_ratio_l2i = torch.zeros((), device=dev, dtype=torch.float64)
        self.max_ratio_l2l = torch.zeros((), device=dev, dtype=torch.float64)
        self.max_abs = torch.zeros((), device=dev, dtype=torch.float64)
        self.min_l2 = torch.full((), float("inf"), device=dev, dtype=torch.float64)
        self.ticks = 0
        self.w_new_absmax = float(w.abs().max())

    @torch.no_grad()
    def update(self, q: torch.Tensor) -> None:
        qd = q.detach().double()
        a = qd.abs()
        n2 = torch.linalg.vector_norm(qd, dim=-1)
        self.n_nan += torch.isnan(qd).sum()
        self.n_inf += torch.isinf(qd).sum()
        self.n_elem += (a > self.b_elem * self.tol).sum()
        self.n_elem_strict += (a > self.b_elem).sum()
        self.n_l2i += (n2 > self.b_l2_implied * self.tol).sum()
        self.n_l2i_strict += (n2 > self.b_l2_implied).sum()
        self.n_l2l += (n2 > self.b_l2_literal * self.tol).sum()
        self.n_l2l_strict += (n2 > self.b_l2_literal).sum()
        torch.maximum(self.max_ratio_elem, (a / self.b_elem).amax(), out=self.max_ratio_elem)
        torch.maximum(self.max_ratio_l2i, (n2 / self.b_l2_implied).amax(), out=self.max_ratio_l2i)
        torch.maximum(self.max_ratio_l2l, (n2 / self.b_l2_literal).amax(), out=self.max_ratio_l2l)
        torch.maximum(self.max_abs, a.amax(), out=self.max_abs)
        torch.minimum(self.min_l2, n2.amin(), out=self.min_l2)
        self.ticks += 1

    def result(self) -> dict[str, Any]:
        f = lambda t: float(t.item())  # noqa: E731
        i = lambda t: int(t.item())  # noqa: E731
        return {
            "ticks_checked": self.ticks, "state_dtype": str(self.state_dtype).replace("torch.", ""),
            "tolerance_factor": self.tol,
            "tolerance_note": ("ONE BF16 rounding factor (1 + 2^-7): the state is stored in BF16" if self.tol == BF16_ROUND
                               else "FP32 state: (1 + 2^-20)"),
            "sqrt_Dq": math.sqrt(self.d_q), "w_new_absmax": self.w_new_absmax,
            "elem_violations": i(self.n_elem), "elem_violations_strict_no_tol": i(self.n_elem_strict),
            "l2_implied_violations": i(self.n_l2i), "l2_implied_violations_strict_no_tol": i(self.n_l2i_strict),
            "l2_literal_violations": i(self.n_l2l), "l2_literal_violations_strict_no_tol": i(self.n_l2l_strict),
            "nan": i(self.n_nan), "inf": i(self.n_inf),
            "max_ratio_elem": f(self.max_ratio_elem), "max_ratio_l2_implied": f(self.max_ratio_l2i),
            "max_ratio_l2_literal": f(self.max_ratio_l2l), "max_abs_q": f(self.max_abs), "min_l2_q": f(self.min_l2),
        }


def _mem_summary(mem: list[tuple[int, int, int]], capture_tick: int | None) -> dict[str, Any]:
    """`mem`: (tick, allocated, reserved) per tick. Drift over every tick strictly AFTER the capture tick."""
    post = [m for m in mem if capture_tick is not None and m[0] > capture_tick]
    log = {f"f{t}": {"allocated": a, "reserved": r} for (t, a, r) in mem if t in LOG_FRAMES}
    if not post:
        return {"post_capture_ticks": 0, "log": log}
    al = [m[1] for m in post]
    rs = [m[2] for m in post]
    return {"post_capture_ticks": len(post), "first_tick": post[0][0], "last_tick": post[-1][0],
            "allocated_drift_bytes": int(max(al) - min(al)), "reserved_drift_bytes": int(max(rs) - min(rs)),
            "allocated_bytes": int(al[0]), "reserved_bytes": int(rs[0]), "log": log}


def _run_pass(st: Any, frames: torch.Tensor, pm: torch.Tensor, n_frames: int, *, policy: bool, decision_every: int,
              fast_model: nn.Module | None = None, timed: bool = True) -> dict[str, Any]:
    """One 1,100-frame pass. timed: wall ms/frame after warmup (no checks). fast_model given: per-tick QM bounds."""
    dev = frames.device
    T = int(frames.shape[1])
    mem: list[tuple[int, int, int]] = []
    nonfin = torch.zeros((), device=dev, dtype=torch.int64)
    acc: QMBoundAccumulator | None = None
    capture_tick = None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st.reset(frames[:, 0], pm)
        if fast_model is not None:
            acc = QMBoundAccumulator(fast_model, st._state.qm_state.clone())
            acc.update(st._state.qm_state)
        warm = max(32, int(st.graph_warmup_ticks) + 4)
        t_w0 = None
        for t in range(1, n_frames + 1):
            if policy and decision_every > 1:
                st.set_decide((t % decision_every) == 0)
            was = st.graph_active
            o = st.step(frames[:, t % T], frame_idx=t)
            if capture_tick is None and st.graph_active and not was:
                capture_tick = t
            nonfin += (~torch.isfinite(o["mask_logits"])).sum()
            if acc is not None:
                acc.update(st._state.qm_state)
            if timed and t == warm:
                torch.cuda.synchronize(dev)
                t_w0 = time.perf_counter()
            mem.append((t, int(torch.cuda.memory_allocated(dev)), int(torch.cuda.memory_reserved(dev))))
        torch.cuda.synchronize(dev)
        t_end = time.perf_counter()
    out: dict[str, Any] = {"frames": n_frames, "capture_tick": capture_tick, "cuda_graph": bool(st.graph_active),
                           "mask_logits_nonfinite": int(nonfin), "mem": _mem_summary(mem, capture_tick)}
    if timed and t_w0 is not None:
        ms = (t_end - t_w0) * 1e3 / (n_frames - warm)
        out.update({"warmup_ticks": warm, "ms_per_frame": round(ms, 4), "fps": round(1000.0 / ms, 2)})
    if acc is not None:
        out["qm_bounds"] = acc.result()
    return out


def _leaf_snapshot(st: Any) -> list[torch.Tensor]:
    snap = [p7._path_get(st._state, pth).clone() for pth in p7._state_leaf_paths(st._state)]
    if hasattr(st, "buffers") and isinstance(getattr(st, "buffers"), dict):
        snap += [v.clone() for _k, v in sorted(st.buffers.items())]
    return snap


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_floating_point():
        return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
    return bool(torch.equal(a, b))


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if not a.is_floating_point():
        return float((a.long() - b.long()).abs().max()) if a.numel() else 0.0
    d = (a.double() - b.double()).abs()
    both_nan = torch.isnan(a) & torch.isnan(b)
    d = torch.where(both_nan, torch.zeros_like(d), d)
    return float(torch.nan_to_num(d, nan=float("inf")).max()) if d.numel() else 0.0


_OUT_KEYS = ("mask_logits", "occ_logits", "qm_coarse_logits")


def _record_run(st: Any, frames: torch.Tensor, pm: torch.Tensor, n: int, *, policy: bool, decision_every: int,
                noise_seed: int | None = None, snap_at: int | None = None, record_upto: int | None = None
                ) -> dict[str, Any]:
    """Per-tick outputs (+ q_score / mem_steps / QM state / controller logs) for t <= record_upto, and a full state
    snapshot after tick `snap_at`."""
    rec: dict[str, list[torch.Tensor]] = {}
    snap = None
    ru = n - 1 if record_upto is None else int(record_upto)
    gen = torch.Generator().manual_seed(int(noise_seed)) if noise_seed is not None else None

    def put(k: str, v: torch.Tensor | None) -> None:
        if isinstance(v, torch.Tensor):
            rec.setdefault(k, []).append(v.detach().clone())

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        o = st.reset(frames[:, 0], pm)
        for t in range(0, n):
            if t > 0:
                if policy:
                    if decision_every > 1:
                        st.set_decide((t % decision_every) == 0)
                    if gen is not None:
                        st.set_noise(G.gumbel_noise((int(frames.shape[0]), st.ctrl.n_actions), gen).to(frames.device))
                o = st.step(frames[:, t], frame_idx=t)
            if t <= ru:
                for k in _OUT_KEYS:
                    put(k, o.get(k))
                put("q_score", o["info"].get("q_score"))
                put("mem_steps", o["info"].get("mem_steps"))
                put("qm_state", st._state.qm_state)
                if policy:
                    for k in ("last_action", "last_logp", "last_feat", "h", "p_prev"):
                        put("ctrl_" + k, st.buffers[k])
            else:
                put("after_mask_logits", o["mask_logits"])
            if snap_at is not None and t == snap_at:
                snap = _leaf_snapshot(st)
        torch.cuda.synchronize()
        final = _leaf_snapshot(st)
    return {"rec": rec, "snap": snap, "final": final, "graph": bool(st.graph_active),
            "softmax_stats": dict(getattr(st, "g17_stats", {}))}


def _compare_recs(a: dict[str, list[torch.Tensor]], b: dict[str, list[torch.Tensor]], keys: Any = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in (keys if keys is not None else sorted(set(a) | set(b))):
        if k not in a or k not in b or len(a[k]) != len(b[k]):
            out[k] = {"missing_or_len_mismatch": True}
            continue
        mism = sum(0 if _bit_equal(x, y) else 1 for x, y in zip(a[k], b[k]))
        out[k] = {"ticks": len(a[k]), "mismatched_ticks": mism, "max_abs_diff": max(_max_abs(x, y) for x, y in zip(a[k], b[k]))}
    return out


def _compare_leaves(a: list[torch.Tensor] | None, b: list[torch.Tensor] | None) -> dict[str, Any]:
    if a is None or b is None or len(a) != len(b):
        return {"leaves": -1, "mismatched": -1}
    mism = sum(0 if _bit_equal(x, y) else 1 for x, y in zip(a, b))
    return {"leaves": len(a), "mismatched": mism, "max_abs_diff": max((_max_abs(x, y) for x, y in zip(a, b)), default=0.0)}


def causal_leak(st: Any, frames: torch.Tensor, pm: torch.Tensor, *, n: int = 200, t0: int = 100, policy: bool,
                decision_every: int = 2, seed: int = 999) -> dict[str, Any]:
    """Frames t > t0 replaced by independent noise: outputs, per-tick QM state, controller logs (t <= t0) and the
    full streamer state after tick t0 must be bit-identical (0.0); outputs after t0 must change (sanity)."""
    dev = frames.device
    T = int(frames.shape[1])
    idx = torch.arange(n) % T
    fa = frames[:, idx]
    fb = fa.clone()
    g = torch.Generator(device=dev).manual_seed(seed)
    fb[:, t0 + 1:] = torch.randn(fb[:, t0 + 1:].shape, device=dev, generator=g) * 3.0 + 0.5
    ra = _record_run(st, fa, pm, n, policy=policy, decision_every=decision_every, snap_at=t0, record_upto=t0)
    rb = _record_run(st, fb, pm, n, policy=policy, decision_every=decision_every, snap_at=t0, record_upto=t0)
    cmp_ = _compare_recs({k: v for k, v in ra["rec"].items() if not k.startswith("after_")},
                         {k: v for k, v in rb["rec"].items() if not k.startswith("after_")})
    leak = max((v.get("max_abs_diff", float("inf")) for v in cmp_.values()), default=float("inf"))
    mism = sum(v.get("mismatched_ticks", 1) for v in cmp_.values())
    st_cmp = _compare_leaves(ra["snap"], rb["snap"])
    after = max(_max_abs(x, y) for x, y in zip(ra["rec"]["after_mask_logits"], rb["rec"]["after_mask_logits"]))
    return {"frames": n, "t0": t0, "graph": ra["graph"] and rb["graph"], "max_abs_leak_t_le_t0": leak,
            "mismatched_tick_records_t_le_t0": int(mism), "state_at_t0": st_cmp,
            "outputs_compared": sorted(cmp_), "max_abs_change_after_t0": after,
            "pass": bool(leak == 0.0 and mism == 0 and st_cmp["mismatched"] == 0 and after > 0.0)}


def stream_gate_regimes(fast_model: nn.Module, *, kinds: tuple[str, ...] = ("native_opt", "policy_opt"),
                        regimes: tuple[str, ...] = REGIMES, S: int = 512, k_mem: int = 16, n_frames: int = 1100,
                        clip_len: int = 128, decision_every: int = 2, leak_n: int = 200, leak_t0: int = 100,
                        ctrl: G.CausalControllerGRU64 | None = None) -> dict[str, Any]:
    """Gate 1 (a) + (b) + (c) for every (streamer kind, input regime)."""
    dev = next(fast_model.parameters()).device
    pm = prompt_mask(S, dev)
    out: dict[str, Any] = {"img": S, "k_mem": k_mem, "frames": n_frames, "clip_len": clip_len,
                           "decision_every": decision_every, "results": {}}
    with p7.tf32_enabled():
        ctrl = ctrl if ctrl is not None else make_controller(k_mem, dev)
        sts = {k: make_streamer(fast_model, k, k_mem=k_mem, ctrl=ctrl, decision_every=decision_every) for k in kinds}
        try:
            for ri, regime in enumerate(regimes):
                frames = regime_frames(regime, S, clip_len, dev, seed=101 + ri)
                for kind, st in sts.items():
                    pol = kind.startswith("policy")
                    timed = _run_pass(st, frames, pm, n_frames, policy=pol, decision_every=decision_every, timed=True)
                    bound = _run_pass(st, frames, pm, n_frames, policy=pol, decision_every=decision_every,
                                      fast_model=fast_model, timed=False)
                    leak = causal_leak(st, frames, pm, n=leak_n, t0=leak_t0, policy=pol, decision_every=decision_every)
                    qb = bound["qm_bounds"]
                    mem_ok = all(p["mem"].get("post_capture_ticks", 0) >= 1000 and p["mem"]["allocated_drift_bytes"] == 0
                                 and p["mem"]["reserved_drift_bytes"] == 0 for p in (timed, bound))
                    bnd_ok = (qb["elem_violations"] == 0 and qb["l2_implied_violations"] == 0
                              and qb["l2_literal_violations"] == 0 and qb["nan"] == 0 and qb["inf"] == 0
                              and qb["ticks_checked"] == n_frames + 1)
                    out["results"][f"{kind}/{regime}"] = {
                        "timed_pass": timed, "bound_pass": bound, "causal_leak": leak,
                        "pass_mem_0B_drift": bool(mem_ok), "pass_qm_bounds": bool(bnd_ok),
                        "literal_l2_form_violations": qb["l2_literal_violations"],
                        "pass_causal_no_leak": bool(leak["pass"]),
                        "pass": bool(mem_ok and bnd_ok and leak["pass"]),
                    }
                    print(f"[g17-stream] gate {kind}/{regime}: mem={mem_ok} bounds={bnd_ok} leak={leak['pass']} "
                          f"fps={timed.get('fps')} qm={ {k: qb[k] for k in ('elem_violations', 'l2_implied_violations', 'l2_literal_violations', 'nan', 'inf', 'max_ratio_elem')} }",
                          flush=True)
                del frames
                torch.cuda.empty_cache()
        finally:
            for st in sts.values():
                _close(st)
    out["all_pass"] = all(v["pass"] for v in out["results"].values())
    return out


# =============================================================================
# 5. Gate 2: FPS + bit-exactness of the optimized streamers
# =============================================================================


def fps_bench(fast_model: nn.Module, *, kinds: tuple[str, ...] = ("native_ref", "native_opt", "policy_ref", "policy_opt"),
              S: int = 512, k_mem: int = 16, n_frames: int = 1100, reps: int = 3, clip_len: int = 121,
              decision_every: int = 2, ctrl: G.CausalControllerGRU64 | None = None) -> dict[str, Any]:
    """`reps` x `n_frames` per streamer kind (reps interleaved across kinds), G15 loop (`set_decide` per tick in policy
    mode + a non-finite counter on the mask logits), wall ms/frame after warmup. Reports median and min FPS."""
    dev = next(fast_model.parameters()).device
    pm = prompt_mask(S, dev)
    frames = regime_frames("normal", S, clip_len, dev, seed=1)
    res: dict[str, Any] = {"img": S, "k_mem": k_mem, "frames": n_frames, "reps": reps, "decision_every": decision_every,
                           "clip_len": clip_len, "fps_gate": FPS_GATE, "kinds": {}}
    with p7.tf32_enabled():
        ctrl = ctrl if ctrl is not None else make_controller(k_mem, dev)
        sts = {k: make_streamer(fast_model, k, k_mem=k_mem, ctrl=ctrl, decision_every=decision_every) for k in kinds}
        runs: dict[str, list[dict[str, Any]]] = {k: [] for k in kinds}
        try:
            for _rep in range(int(reps)):
                for k, st in sts.items():
                    runs[k].append(_run_pass(st, frames, pm, n_frames, policy=k.startswith("policy"),
                                             decision_every=decision_every, timed=True))
        finally:
            for st in sts.values():
                _close(st)
    for k, rs in runs.items():
        ms = [r["ms_per_frame"] for r in rs]
        med = statistics.median(ms)
        res["kinds"][k] = {"ms_per_frame_reps": ms, "ms_per_frame_median": round(med, 4),
                           "fps_median": round(1000.0 / med, 2), "fps_min_rep": round(1000.0 / max(ms), 2),
                           "fps_max_rep": round(1000.0 / min(ms), 2),
                           "allocated_drift_bytes_per_rep": [r["mem"]["allocated_drift_bytes"] for r in rs],
                           "reserved_drift_bytes_per_rep": [r["mem"]["reserved_drift_bytes"] for r in rs],
                           "mask_logits_nonfinite": sum(r["mask_logits_nonfinite"] for r in rs),
                           "cuda_graph": all(r["cuda_graph"] for r in rs),
                           "pass_166": bool(1000.0 / max(ms) >= FPS_GATE)}
    for base in ("native", "policy"):
        r_, o_ = res["kinds"].get(f"{base}_ref"), res["kinds"].get(f"{base}_opt")
        if r_ and o_:
            res[f"{base}_speedup_median"] = round(r_["ms_per_frame_median"] / o_["ms_per_frame_median"], 4)
    return res


def bitexact_opt_vs_ref(fast_model: nn.Module, *, S: int = 512, k_mem: int = 16, n: int = 200,
                        regimes: tuple[str, ...] = ("normal", "adv_x1e4", "alternating_extreme"), decision_every: int = 2,
                        ctrl: G.CausalControllerGRU64 | None = None) -> dict[str, Any]:
    """Optimized vs reference streamer, graphed, `n` frames per regime (policy mode with seeded Gumbel noise so the
    controller takes non-trivial actions): every per-tick output / state / controller log and the full final state."""
    dev = next(fast_model.parameters()).device
    pm = prompt_mask(S, dev)
    out: dict[str, Any] = {"frames": n, "results": {}}
    with p7.tf32_enabled():
        ctrl = ctrl if ctrl is not None else make_controller(k_mem, dev)
        for ri, regime in enumerate(regimes):
            frames = regime_frames(regime, S, n, dev, seed=201 + ri)
            for base in ("native", "policy"):
                pol = base == "policy"
                recs = {}
                for kind in (f"{base}_ref", f"{base}_opt"):
                    st = make_streamer(fast_model, kind, k_mem=k_mem, ctrl=ctrl, decision_every=decision_every)
                    try:
                        recs[kind] = _record_run(st, frames, pm, n, policy=pol, decision_every=decision_every,
                                                 noise_seed=(7 + ri) if pol else None)
                    finally:
                        _close(st)
                a, b = recs[f"{base}_ref"], recs[f"{base}_opt"]
                cmp_ = _compare_recs(a["rec"], b["rec"])
                fin = _compare_leaves(a["final"], b["final"])
                mism = sum(v.get("mismatched_ticks", 1) for v in cmp_.values())
                acts = torch.stack(a["rec"]["ctrl_last_action"]) if pol else None
                out["results"][f"{base}/{regime}"] = {
                    "per_tick": cmp_, "final_state": fin, "graph": a["graph"] and b["graph"],
                    "opt_softmax_stats": b["softmax_stats"], "ref_softmax_stats": a["softmax_stats"],
                    "controller_decisions": int((acts >= 0).sum()) if acts is not None else None,
                    "distinct_actions": int(torch.unique(acts[acts >= 0]).numel()) if acts is not None else None,
                    "bit_exact": bool(mism == 0 and fin["mismatched"] == 0 and b["softmax_stats"].get("g17_softmax", 0) > 0),
                }
                print(f"[g17-stream] bitexact {base}/{regime}: {out['results'][f'{base}/{regime}']['bit_exact']} "
                      f"softmax={b['softmax_stats']}", flush=True)
            del frames
            torch.cuda.empty_cache()
    out["all_bit_exact"] = all(v["bit_exact"] for v in out["results"].values())
    return out


def softmax_bitexact_fuzz(device: torch.device | None = None, seed: int = 0) -> dict[str, Any]:
    """`g17_spatial_softmax` vs `torch.softmax(dim=-2 / dim=1)` on adversarial inputs (NaN-aware bitwise compare)."""
    dev = device or torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g)  # noqa: E731
    cases: list[tuple[str, torch.Tensor, int]] = []
    for sc in (1e-3, 1.0, 10.0, 50.0, 1e3, 1e30):
        cases.append((f"randn*{sc:g}", rn(1, 1, 1024, 1024) * sc, -2))
    phi = torch.nn.functional.normalize(rn(1, 1024, 64), dim=-1)
    phi0 = torch.nn.functional.normalize(rn(1, 1024, 64) + phi, dim=-1)
    cases.append(("cos_sim*50", (phi @ phi0.transpose(1, 2) * 50.0).view(1, 1, 1024, 1024), -2))
    cases.append(("zeros", torch.zeros(1, 1, 1024, 1024, device=dev), -2))
    t = rn(1, 1, 1024, 1024)
    t[..., 5] = float("-inf"); t[0, 0, 3, 7] = float("nan"); t[0, 0, 9, 11] = float("inf"); t[0, 0, :, 2] = float("-inf")
    cases.append(("special_inf_nan_allneginf", t, -2))
    cases.append(("signed_zeros", torch.where(rn(1, 1, 1024, 1024) < 0, -0.0, 0.0), -2))
    cases.append(("ties_constant_cols", torch.full((1, 1, 1024, 1024), 3.0, device=dev), -2))
    cases.append(("b2c3_300x70", rn(2, 3, 300, 70) * 7, -2))
    cases.append(("17x65", rn(1, 1, 17, 65), -2))
    cases.append(("4096x1024", rn(1, 1, 4096, 1024) * 30, -2))
    cases.append(("dim1_of_4d", rn(2, 37, 9, 11) * 5, 1))
    cases.append(("1000x129_uneven", rn(1000, 129) * 20, 0))
    res = {}
    bad = 0
    for name, x, d in cases:
        ok_el = g17_softmax_eligible(x, d)
        ref = torch.softmax(x, dim=d)
        y = g17_spatial_softmax(x, d) if ok_el else ref
        eq = _bit_equal(ref, y)
        bad += 0 if (eq and ok_el) else 1
        res[name] = {"eligible": ok_el, "bit_exact": eq, "nan_outputs": int(torch.isnan(ref).sum())}
    # ineligible inputs fall through to torch (inner <= 64, last dim, bf16, non-contiguous)
    inel = {"inner_64": g17_softmax_eligible(rn(1, 1024, 64), 1), "last_dim": g17_softmax_eligible(rn(4, 1024), -1),
            "bf16": g17_softmax_eligible(rn(1, 1, 128, 128).bfloat16(), -2),
            "non_contig": g17_softmax_eligible(rn(1, 1, 128, 256)[..., ::2], -2)}
    # timing (graphed, 1024 x 1024)
    x = cases[6][1]
    tm = {}
    for nm, fn in (("torch_us", lambda: torch.softmax(x, dim=-2)), ("g17_us", lambda: g17_spatial_softmax(x, -2))):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(10):
                fn()
        gr.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(5):
            gr.replay()
        e1.record()
        torch.cuda.synchronize()
        tm[nm] = round(e0.elapsed_time(e1) * 1e3 / 50, 2)
        del gr
    return {"cases": res, "failures": bad, "ineligible_fallthrough": inel, "all_ineligible_rejected": not any(inel.values()),
            "timing_1024x1024_dim_m2": tm}


# =============================================================================
# 6. PTX gate
# =============================================================================


def ptx_gate(device: torch.device | None = None, tmp_dir: str | None = None) -> dict[str, Any]:
    """ptxas sm_103a `-O3` and `-O3 -lineinfo --regAllocOptLevel=2`: regs / stack / spills of every compiled
    `_g17_smx_*` specialization, atomics (`atom.` / `red.`) and the divergent-barrier scan."""
    import os
    import re

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    global _PTX_SINK
    dev = device or torch.device("cuda")
    _PTX_SINK = []
    try:
        for shp, d in (((1, 1, 1024, 1024), -2), ((2, 3, 300, 70), -2), ((1, 1, 17, 65), -2), ((1, 1, 4096, 1024), -2),
                       ((1, 1, 2048, 2048), -2)):
            g17_spatial_softmax(torch.randn(shp, device=dev), d)
        torch.cuda.synchronize()
        ks = list(_PTX_SINK)
    finally:
        _PTX_SINK = None
    td = tmp_dir or os.environ.get("TMPDIR") or os.environ.get("TRITON_CACHE_DIR")
    seen: dict[str, Any] = {}
    for k in ks:
        ptx = k.asm["ptx"]
        name = re.search(r"\.entry\s+(\w+)", ptx).group(1)
        key = name + "_" + str(hash(ptx))
        if key in seen:
            continue
        rows = {}
        for tag, f in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2"))):
            regs, stack, sst, sld = ptxas_stats(ptx, flag_sets=(f,), arch="sm_103a", tmp_dir=td)
            rows[tag] = {"regs": regs, "stack": stack, "spill_st": sst, "spill_ld": sld}
        smem = int(getattr(k.metadata, "shared", 0) or 0)
        seen[key] = {"kernel": name, **rows, "atomics": len(re.findall(r"\b(atom|red)\.", ptx)),
                     "divergent_barriers": len(scan(ptx)), "bar_sync": len(re.findall(r"\bbar(rier)?\.sync\b", ptx)),
                     "smem": smem}
    specs = list(seen.values())
    worst = max(max(r[t]["stack"], r[t]["spill_st"], r[t]["spill_ld"]) for r in specs for t in ("O3", "RA2_lineinfo"))
    return {"specializations": len(specs), "kernels": sorted({r["kernel"] for r in specs}), "rows": specs,
            "worst_spill_or_stack_bytes": worst, "atomics": sum(r["atomics"] for r in specs),
            "divergent_barriers": sum(r["divergent_barriers"] for r in specs),
            "max_regs": max(max(r["O3"]["regs"], r["RA2_lineinfo"]["regs"]) for r in specs),
            "max_smem": max(r["smem"] for r in specs),
            "pass": bool(worst == 0 and sum(r["atomics"] for r in specs) == 0
                         and sum(r["divergent_barriers"] for r in specs) == 0)}


# =============================================================================
# 7. Driver
# =============================================================================


def run_all(out_json: str | None = None, *, S: int = 512, k_mem: int = 16, quick: bool = False) -> dict[str, Any]:
    """Every gate on the current GPU. `quick`: 2 regimes, 1 rep (smoke)."""
    dev = torch.device("cuda")
    t0 = time.time()
    res: dict[str, Any] = {"device": torch.cuda.get_device_name(dev), "torch": torch.__version__}
    with p7.tf32_enabled():
        res["tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
        model = build_g17_model(S, dev)
        res["model"] = {"carry_mode": model.qm_refiner.carry_mode, "num_queries": int(model.qm_refiner.num_queries),
                        "d_q": int(model.qm_refiner.d_q), "params": int(sum(p.numel() for p in model.parameters()))}
        fast, info = prepare_fast_model(model, S, k_mem, dev)
        del model
        res["precast"] = {k: v for k, v in info.items() if isinstance(v, (int, float, str))}
        ctrl = make_controller(k_mem, dev)
        res["softmax_fuzz"] = softmax_bitexact_fuzz(dev)
        print("[g17-stream] softmax fuzz failures", res["softmax_fuzz"]["failures"], res["softmax_fuzz"]["timing_1024x1024_dim_m2"], flush=True)
        res["ptx"] = ptx_gate(dev)
        print("[g17-stream] ptx", {k: res["ptx"][k] for k in ("pass", "worst_spill_or_stack_bytes", "atomics", "divergent_barriers", "max_regs")}, flush=True)
        res["bitexact"] = bitexact_opt_vs_ref(fast, S=S, k_mem=k_mem, ctrl=ctrl,
                                              regimes=("normal", "alternating_extreme") if quick else ("normal", "adv_x1e4", "alternating_extreme"))
        res["fps"] = fps_bench(fast, S=S, k_mem=k_mem, reps=1 if quick else 3, ctrl=ctrl)
        print("[g17-stream] fps", {k: (v["fps_median"], v["fps_min_rep"]) for k, v in res["fps"]["kinds"].items()}, flush=True)
        res["stream_gate"] = stream_gate_regimes(fast, S=S, k_mem=k_mem, ctrl=ctrl,
                                                 regimes=("normal", "alternating_extreme") if quick else REGIMES)
    k = res["fps"]["kinds"]
    res["summary"] = {
        "softmax_fuzz_pass": res["softmax_fuzz"]["failures"] == 0 and res["softmax_fuzz"]["all_ineligible_rejected"],
        "ptx_pass": res["ptx"]["pass"], "bit_exact_opt_vs_ref": res["bitexact"]["all_bit_exact"],
        "fps_native_opt_median_min": [k["native_opt"]["fps_median"], k["native_opt"]["fps_min_rep"]],
        "fps_policy_opt_median_min": [k["policy_opt"]["fps_median"], k["policy_opt"]["fps_min_rep"]],
        "fps_native_ref_median_min": [k["native_ref"]["fps_median"], k["native_ref"]["fps_min_rep"]],
        "fps_policy_ref_median_min": [k["policy_ref"]["fps_median"], k["policy_ref"]["fps_min_rep"]],
        "fps_gate_166_pass": bool(k["native_opt"]["pass_166"] and k["policy_opt"]["pass_166"]),
        "stream_gate_all_pass": res["stream_gate"]["all_pass"],
        "wall_s": round(time.time() - t0, 1),
    }
    res["summary"]["all_pass"] = bool(res["summary"]["softmax_fuzz_pass"] and res["summary"]["ptx_pass"]
                                      and res["summary"]["bit_exact_opt_vs_ref"] and res["summary"]["fps_gate_166_pass"]
                                      and res["summary"]["stream_gate_all_pass"])
    if out_json:
        with open(out_json, "w") as f:
            json.dump(res, f, indent=1, default=str)
    print("[g17-stream] SUMMARY", json.dumps(res["summary"]), flush=True)
    return res


__all__ = ["FPS_GATE", "REGIMES", "g17_softmax_eligible", "g17_spatial_softmax", "G17SoftmaxMode", "G17FastPhase7Streamer",
           "g17_mem_streamer_class", "stream_config", "make_controller", "make_streamer", "build_g17_model", "prompt_mask",
           "regime_frames", "prepare_fast_model", "QMBoundAccumulator", "causal_leak", "stream_gate_regimes", "fps_bench",
           "bitexact_opt_vs_ref", "softmax_bitexact_fuzz", "ptx_gate", "run_all"]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run_all(a.out, quick=a.quick)
