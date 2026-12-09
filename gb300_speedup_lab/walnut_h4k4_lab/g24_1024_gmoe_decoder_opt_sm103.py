#!/usr/bin/env python3
"""Task G24-A2: 1024^2 GMoE hot-path optimisation for the Walnut 400M H4-K4 (`score="sigmoid"` grouped router).

Pilot (Rule 2): one GMoE layer at 1024:16 mbs=2 (t = 131,088 tokens, G = 4 groups x N = 64 experts, top-4,
d_g = 512) costs ~24.5 ms fwd+bwd; 8 calls per step (4 GMoE blocks x ga=2) = ~196 ms.  The `score="sigmoid"` router
has no fused path upstream (`VideoGroupedMoE._can_use_fused_router` is softmax-only), so it runs eagerly
(`gmoe/layers.py` L660-680, `routing.grouped_topk_route` L63-84):
  * `probs = sigmoid(logits)` [t, G, N] FP32 is SAVED by `SigmoidBackward0` (0.134 GB per layer at 1024:16, 0.54 GB
    over the 4 GMoE layers) although only the top-4 gathered gates are used;
  * `GatherBackward0` materialises a dense 96.9 %-zero gradient, then a full sigmoid-backward pass, then a separate
    `LogsumexpBackward` (router z-loss) pass and dense adds;
  * `expert_counts` runs a scatter_add, and the experts re-sort the tokens (`g8._route_full`): upstream only passes
    route metadata when the PARENT's `use_gluon_fc2_combine_tma` is set (Trainer23A sets it on the child experts).

`FusedSigmoidRouterFn` keeps the forward EXACTLY the eager op sequence (bitwise identical flat_idx / gate / z-loss)
but saves only `[t*G, k]` tensors (+ the logits / lse the z-loss already needs; the logits are read in place through
their group-major einsum strides) and computes the whole router backward in ONE Triton pass per row:
`d_logits = 2 c (lse - ln n0) / R * dz * softmax(logits)` (z-loss) plus, on the k selected experts, the
normalised-gate quotient rule `d_s = (d_gate - sum(d_gate * gate)) / sum(s)` (clamp branch, RAW FP32
`sum(s) <= fp32(1e-9)` = torch's clamp gradient mask: `d_s = d_gate / 1e-9`; norm_topk off: `d_s = d_gate`) times
`s (1 - s)`.  `router_bwd_reference` is the pure-torch (CPU-testable) mirror of the kernel.  `fused_sigmoid_route`
also emits the counting-sort route metadata (`fused_counting_sort_route_meta`, bitwise the experts' own sort), which
`g24_gmoe_forward` ALWAYS hands to the experts (0 `_route_full` re-sorts), and derives the per-expert counts from it
(no scatter_add).  `patch_gmoe_fused_sigmoid_router(model)` installs it on every `score="sigmoid"` `VideoGroupedMoE`
(reversible instance-forward override; falls back to the original forward for any configuration it does not cover:
softmax, aux_coef > 0, router telemetry, non-CUDA, no grad, eval, FP64, unsupported (N, k)).  RECOMMENDED / ON.

Dropped after the Rule-2 pilots (record in `DROPPED_PILOTS`, stamped into the bench JSON):
  * small-C 3x3 decoder / stem convs (cuDNN runs sm80 kernels for C_in = 3 / 16): Triton NHWC implicit-GEMM fprop +
    split-K wgrad saved 5.04 ms per micro-step STANDALONE, but the real 1024:16 end-to-end A/B on top of G23-B was
    neutral (+0.05 %: inside the compiled regions the baseline convs are already cheaper) and two tuned configs spilled
    under sm_103a ptxas (fprop (16, 128) 3172 / 4708 B, wgrad 108 / 224 B) -> removed from this module (task #2929).
  * GMoE expert grouped GEMMs: `torch._grouped_mm` on the 1024:16 shapes (0.9-1.5 PF/s) leaves only ~0.5 ms / call
    (4.12 ms / step projected) vs the fused G13 / G8 / G14 kernels once the fused gather / SwiGLU epilogues are
    accounted for -> below the 5 ms / step bar; no expert-kernel rewrite.
"""
from __future__ import annotations

import hashlib
import math
import sys
import threading
import weakref
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

DROPPED_PILOTS: dict[str, Any] = {
    "small_c_conv_triton": {
        "standalone_ms_saved_per_micro": {"stem.s2_in 3->64 s2": 0.945, "convex_up.conv_b 16->48": 1.688,
                                          "iter_fb_s4.0.conv_b 16->128": 2.403, "total": 5.036},
        "e2e_1024_16_g23b_router_plus_conv_vs_base_pct": 0.047, "e2e_router_only_vs_base_pct": -0.139,
        "ptxas_sm103a_spills_B": {"fprop_16_128_cfg_128x256_w4_s3": [3172, 4708], "wgrad_v2_16_x_cfg_64x64_w4_s2": [108, 224]},
        "decision": "dropped (E2E neutral + spills); cuDNN kept"},
    "gmoe_expert_grouped_mm": {"projected_ms_saved_per_step_8calls": 4.12,
                               "per_call_ms_saved": {"fc2_fwd": 0.329, "wgrad": 0.186},
                               "decision": "below the 5 ms/step bar; fused G13/G8/G14 kernels kept"},
}
TOUCHED = ("g24_1024_gmoe_decoder_opt_sm103.py", "tests/test_g24_1024_gmoe_decoder_opt_sm103.py")
CLAMP_MIN = 1e-9                      # routing.grouped_topk_route: gate / gate.sum().clamp(min=1e-9)


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in TOUCHED if (_HERE / f).exists()}


# =============================================================================
# 1. Fused router backward (one program per (token, group) row; N <= 1024, K <= 16)
# =============================================================================


@triton.jit
def _g24_sig_router_bwd_kernel(logits_ptr, lse_ptr, idx_ptr, ssel_ptr, gate_ptr, dgate_ptr, ssum_ptr, dz_ptr, out_ptr,
                               R, N, G, s_lt, s_lg, zc, center, HAS_Z: tl.constexpr, HAS_DG: tl.constexpr,
                               NORM: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    cm = cols < N
    base = row * N
    dl = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if HAS_Z:
        # logits are read IN PLACE through their (t, g) strides (upstream einsum "tgd,gnd->tgn" is group-major,
        # stride (N, T*N, 1)) -- no contiguous copy; the column stride is 1 (checked by the launcher)
        lrow = (row // G) * s_lt + (row % G) * s_lg
        l_row = tl.load(logits_ptr + lrow + cols, mask=cm, other=-float("inf")).to(tl.float32)
        lse = tl.load(lse_ptr + row).to(tl.float32)
        dz = tl.load(dz_ptr).to(tl.float32)
        coef = dz * zc * (lse - center)                         # d/d lse of c * mean((lse - c0)^2) times dz
        dl = coef * tl.exp(l_row - lse)
    if HAS_DG:
        kk = tl.arange(0, K)
        dg = tl.load(dgate_ptr + row * K + kk).to(tl.float32)
        s = tl.load(ssel_ptr + row * K + kk).to(tl.float32)
        ix = tl.load(idx_ptr + row * K + kk)
        if NORM:
            g = tl.load(gate_ptr + row * K + kk).to(tl.float32)
            ssum = tl.load(ssum_ptr + row).to(tl.float32)        # RAW sum(s) (pre-clamp)
            dot = tl.sum(dg * g, axis=0)
            clamped = ssum <= 1e-9                               # == torch's clamp mask (see gate_ds_reference)
            den = tl.where(clamped, 1e-9, ssum)                  # == sum.clamp(min=1e-9) (NaN propagates)
            ds = tl.where(clamped, dg / den, (dg - dot) / den)
        else:
            ds = dg                                              # gate = s (no quotient: no inf * 0 NaN)
        val = ds * (1.0 - s) * s                                 # torch sigmoid_backward: grad * (1 - y) * y
        for k in tl.static_range(K):
            v_k = tl.sum(tl.where(kk == k, val, 0.0), axis=0)
            i_k = tl.sum(tl.where(kk == k, ix, 0), axis=0)
            dl += tl.where(cols == i_k, v_k, 0.0)
    tl.store(out_ptr + base + cols, dl, mask=cm)


def router_shape_supported(n: int, k: int) -> bool:
    """(N experts per group, top-k) the fused router covers: 1 <= N <= 1024 (BLOCK_N <= 1024), K a power of two <= 16
    (`tl.arange(0, K)`)."""
    return bool(1 <= int(n) <= 1024 and 1 <= int(k) <= 16 and (int(k) & (int(k) - 1)) == 0 and int(k) <= int(n))


class FusedSigmoidRouterFn(torch.autograd.Function):
    """Grouped sigmoid top-k router (+ optional N-centred router z-loss) with a compact-save fused backward.

    forward(logits [t, G, N] float (any strides), bias [G, N] | None, k, norm_topk, z_coef, z_center) ->
        (flat_idx [t*G, k] int32, gate [t*G, k] fp32, z_loss [] fp32, lse [t, G] fp32)
    The forward is the exact eager op sequence (bitwise identical to `grouped_topk_route` + `router_z_loss`).
    Unsupported (N, k) (`router_shape_supported`) or FP64 logits raise in forward (never a late backward failure).
    Grads are NOT materialised: a missing d_gate / d_z skips that term (no `[R, N]` logits read for d_z = None)."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, bias: torch.Tensor | None, k: int, norm_topk: bool, z_coef: float,
                z_center: float) -> tuple[torch.Tensor, ...]:
        from second_opt.vos.gmoe.routing import _atleast_fp32, _topk_indices

        if logits.dim() != 3 or not router_shape_supported(int(logits.shape[-1]), int(k)):
            raise ValueError(f"FusedSigmoidRouterFn: unsupported logits {tuple(logits.shape)} / k={k} "
                             "(need [t, G, N], 1 <= N <= 1024, k a power of two <= min(16, N))")
        if logits.dtype == torch.float64:
            raise ValueError("FusedSigmoidRouterFn: FP64 logits are not supported (use the eager upstream router)")
        ctx.set_materialize_grads(False)
        t, g, n = logits.shape
        lf = _atleast_fp32(logits)
        probs = torch.sigmoid(lf)
        sel = probs if bias is None else (probs + bias.to(probs.dtype).unsqueeze(0))
        idx_local = _topk_indices(sel.reshape(t * g, n), k).view(t, g, k)
        s_sel = probs.gather(-1, idx_local.long())
        del probs, sel
        if norm_topk:
            ssum = s_sel.sum(dim=-1, keepdim=True)                # RAW sum saved (the clamp mask is on the raw sum)
            gate = s_sel / ssum.clamp(min=CLAMP_MIN)
        else:
            ssum = s_sel.new_empty((0,))
            gate = s_sel
        group_off = (torch.arange(g, device=logits.device, dtype=torch.int32) * n).view(1, g, 1)
        flat_idx = (idx_local + group_off).reshape(t * g, k)
        has_z = bool(z_coef != 0.0 and logits.numel() > 0)
        if has_z:
            lse = torch.logsumexp(lf, dim=-1)
            lc = lse - z_center if z_center != 0.0 else lse
            z = float(z_coef) * lc.pow(2).mean()
        else:
            lse = lf.new_zeros((t, g))
            z = lf.new_zeros(())
        ctx.save_for_backward(lf if has_z else lf.new_empty((0,)), lse, idx_local, s_sel,
                              gate if norm_topk else gate.new_empty((0,)), ssum)
        ctx.meta = (t, g, n, int(k), bool(norm_topk), float(z_coef), float(z_center), has_z, logits.dtype)
        ctx.mark_non_differentiable(flat_idx, lse)
        if not has_z:
            ctx.mark_non_differentiable(z)
        return flat_idx, gate.reshape(t * g, k), z, lse

    @staticmethod
    def backward(ctx: Any, d_idx: Any, d_gate: torch.Tensor | None, d_z: torch.Tensor | None, d_lse: Any) -> tuple[Any, ...]:
        lf, lse, idx_local, s_sel, gate, ssum = ctx.saved_tensors
        t, g, n, k, norm_topk, z_coef, z_center, has_z, ldt = ctx.meta
        R = t * g
        use_z = bool(has_z and d_z is not None)
        if R == 0 or (d_gate is None and not use_z):
            return None, None, None, None, None, None
        out = router_bwd_launch(n, g, lf if use_z else None, lse, idx_local, s_sel, gate if norm_topk else None,
                                ssum if norm_topk else None, d_gate, d_z if use_z else None, (2.0 * z_coef / float(R)),
                                float(z_center)).view(t, g, n)
        return (out if ldt == torch.float32 else out.to(ldt)), None, None, None, None, None


def _router_bwd_check(n: int, idx_local: torch.Tensor) -> tuple[int, int]:
    k = int(idx_local.shape[-1])
    if not router_shape_supported(n, k):
        raise ValueError(f"router bwd: unsupported N={n} K={k}")
    return k, int(idx_local.numel()) // k


def _logits_rows(lf: torch.Tensor, g: int, n: int) -> tuple[torch.Tensor, int, int]:
    """`lf` [t, G, N] (any (t, g) strides, unit column stride) or [R, N] -> (tensor, stride_t, stride_g)."""
    if lf.dim() == 2:
        lf = lf.view(-1, g, n) if lf.is_contiguous() else lf.contiguous().view(-1, g, n)
    if lf.stride(-1) != 1:
        lf = lf.contiguous()
    return lf, int(lf.stride(0)), int(lf.stride(1))


def router_bwd_launch(n: int, g: int, lf: torch.Tensor | None, lse: torch.Tensor, idx_local: torch.Tensor,
                      s_sel: torch.Tensor, gate: torch.Tensor | None, ssum: torch.Tensor | None, dg: torch.Tensor | None,
                      dz: torch.Tensor | None, zc: float, center: float) -> torch.Tensor:
    """Launch `_g24_sig_router_bwd_kernel` -> d_logits [R, N] FP32 (R = t * G rows, row = t_idx * G + g_idx).
    `lf` [t, G, N] FP32 logits, any (t, g) strides (None: no z-term); `lse` [t, G]; `idx_local` (local expert ids) /
    `s_sel` (raw selected sigmoids) [t, G, K]; `gate` (normalised gates) + `ssum` [t, G, 1] RAW (pre-clamp) sum of
    `s_sel` -- both None when norm_topk is off (gate = s); `dg` [R, K] (None: no gate grad); `dz` [1] (None: no
    z-term); `zc` = 2 c / R; `center` = z-loss centre.  Same contract as `router_bwd_reference` (pure torch)."""
    k, R = _router_bwd_check(n, idx_local)
    out = torch.empty((R, n), device=idx_local.device, dtype=torch.float32)
    if R == 0:
        return out
    use_z = lf is not None and dz is not None
    has_dg = dg is not None
    norm = gate is not None
    lfr, s_lt, s_lg = _logits_rows(lf, g, n) if use_z else (out, 0, 0)
    _g24_sig_router_bwd_kernel[(R,)](
        lfr, lse.contiguous(), idx_local.contiguous(), s_sel.contiguous(),
        gate.contiguous() if (has_dg and norm) else out, dg.reshape(R, k).float().contiguous() if has_dg else out,
        ssum.reshape(R).contiguous() if (has_dg and norm) else out,
        dz.reshape(1).float().contiguous() if use_z else out, out, R, n, g, s_lt, s_lg, float(zc), float(center),
        HAS_Z=use_z, HAS_DG=has_dg, NORM=norm, K=k, BLOCK_N=triton.next_power_of_2(n), num_warps=1 if n <= 128 else 4)
    return out


def router_bwd_reference(n: int, g: int, lf: torch.Tensor | None, lse: torch.Tensor, idx_local: torch.Tensor,
                         s_sel: torch.Tensor, gate: torch.Tensor | None, ssum: torch.Tensor | None,
                         dg: torch.Tensor | None, dz: torch.Tensor | None, zc: float, center: float) -> torch.Tensor:
    """Pure-torch mirror of `_g24_sig_router_bwd_kernel` (CPU-runnable; same contract as `router_bwd_launch`)."""
    k, R = _router_bwd_check(n, idx_local)
    out = torch.zeros((R, n), device=idx_local.device, dtype=torch.float32)
    if lf is not None and dz is not None:
        lse_f = lse.reshape(R, 1).float()
        out = out + (dz.reshape(()).float() * zc * (lse_f - center)) * torch.exp(lf.reshape(R, n).float() - lse_f)
    if dg is not None:
        dgf, s = dg.reshape(R, k).float(), s_sel.reshape(R, k).float()
        ds = gate_ds_reference(dgf, gate.reshape(R, k).float(), ssum.reshape(R, 1).float()) if gate is not None else dgf
        out = out.scatter_add(1, idx_local.reshape(R, k).long(), ds * (1.0 - s) * s)
    return out


def gate_ds_reference(dg: torch.Tensor, gate_k: torch.Tensor, ssum: torch.Tensor) -> torch.Tensor:
    """d L / d s of `gate = s / sum(s).clamp(min=1e-9)` given dg = d L / d gate (quotient rule; clamped rows see a
    constant denominator).  Clamp mask: torch's clamp backward passes the gradient iff `sum >= min` with `min` the
    DOUBLE 1e-9; fp32(1e-9) = 9.99999972e-10 < 1e-9, so an FP32 sum EQUAL to fp32(1e-9) is clamped (verified on CPU and
    CUDA, `test_cpu_clamp_boundary_exact`), i.e. clamped <=> FP32 `sum <= fp32(1e-9)` (the kernel's test)."""
    clamped = ssum <= torch.tensor(CLAMP_MIN, dtype=torch.float32, device=ssum.device)
    den = torch.where(clamped, torch.full_like(ssum, CLAMP_MIN), ssum)
    dot = (dg * gate_k).sum(-1, keepdim=True)
    return torch.where(clamped, dg / den, (dg - dot) / den)


def fused_sigmoid_route(logits: torch.Tensor, k: int, *, bias: torch.Tensor | None = None, norm_topk: bool = True,
                        z_coef: float = 0.0, z_center: float = 0.0, with_stats: bool = True,
                        compute_sort: bool = True) -> dict[str, Any]:
    """`grouped_topk_route(score="sigmoid")` + `router_z_loss` (+ counting-sort route meta and counts) in one module.
    Returns the `fused_grouped_topk_route` dict layout (`flat_idx`, `gate`, `counts`, `perm`, `sorted_tok`, ...) plus
    `z_loss`."""
    from second_opt.vos.gmoe.fused_router_sort import fused_counting_sort_route_meta

    t, g, n = logits.shape
    flat_idx, gate, z, lse = FusedSigmoidRouterFn.apply(logits, bias, int(k), bool(norm_topk), float(z_coef),
                                                        float(z_center))
    out: dict[str, Any] = {"flat_idx": flat_idx, "gate": gate, "z_loss": z, "lse": lse}
    if compute_sort or with_stats:
        perm, st, ss, inv, offs, counts32 = fused_counting_sort_route_meta(flat_idx, g * n)
        if compute_sort:
            out.update(perm=perm, sorted_tok=st, sorted_slot=ss, inv=inv, offs=offs, sort_counts=counts32)
        if with_stats:
            out["counts"] = counts32[: g * n].to(torch.int64).view(g, n)
    return out


# =============================================================================
# 2. VideoGroupedMoE forward with the fused sigmoid router (instance override)
# =============================================================================


def _g24_supported(m: Any, x: torch.Tensor) -> bool:
    return bool(getattr(m, "score", "") == "sigmoid" and x.is_cuda and torch.is_grad_enabled() and m.training
                and float(getattr(m, "aux_coef", 0.0)) == 0.0 and not bool(getattr(m, "capture_router_telemetry", False))
                and router_shape_supported(int(getattr(m, "experts_per_group", 0)), int(getattr(m, "top_k", 0)))
                and x.dtype != torch.float64 and getattr(getattr(m, "router_w", None), "dtype", None) != torch.float64)


def g24_gmoe_forward(self: Any, x: torch.Tensor, *, return_aux: bool = False, aux_z_loss: Any = None) -> Any:
    """`VideoGroupedMoE.forward` (gmoe/layers.py L608-725) with the eager sigmoid branch replaced by
    `fused_sigmoid_route`; every other line follows upstream.  Unsupported configurations use the original forward."""
    from second_opt.vos.gmoe import layers as GL

    if not _g24_supported(self, x):
        return self._g24_orig_forward(x, return_aux=return_aux, aux_z_loss=aux_z_loss)
    orig_shape = x.shape
    if orig_shape[-1] != self.d_model:
        raise ValueError(f"VideoGroupedMoE expected last dim {self.d_model}, got {orig_shape[-1]}")
    x2 = x.reshape(-1, self.d_model)
    t = x2.shape[0]
    z_pre = self.proj(x2)
    z, logits = self._router_logits(z_pre)
    z_coef = float(self.router_z_loss_coef) if t > 0 else 0.0
    center = math.log(float(int(self.experts_per_group))) if getattr(self, "z_loss_centered", False) else 0.0
    r_out = fused_sigmoid_route(logits, self.top_k, bias=self.route_bias, norm_topk=self.norm_topk, z_coef=z_coef,
                                z_center=center, with_stats=True, compute_sort=True)
    flat_idx, gate, counts = r_out["flat_idx"], r_out["gate"], r_out["counts"]
    aux = logits.new_zeros(())
    z_loss = None
    if z_coef > 0.0:
        z_loss = r_out["z_loss"]
        aux = aux + z_loss
    # the counting sort already ran (it yields the counts), so ALWAYS hand its metadata to the experts: upstream only
    # does so when the PARENT's `use_gluon_fc2_combine_tma` is set, but Trainer23A sets it on the RoutedExperts child
    # and the G8 / Gluon expert paths re-sort (`_route_full`) when `route` is None; the plain Triton path ignores it
    route_meta = r_out
    self.last_counts = counts.detach()
    self._step_train_forward_ran = True
    gate_eff = gate * self.routed_scale if self.routed_scale != 1.0 else gate
    yg = self.experts(z.view(t * self.groups, self.d_g), flat_idx, gate_eff, route=route_meta)
    out = (self.merge(yg.view(t, self.d_model)) + self.shared(x2)).view(orig_shape)
    has_live_aux = bool(self.aux_coef > 0.0 or self.router_z_loss_coef > 0.0)
    target_acc = aux_z_loss if aux_z_loss is not None else GL.get_active_gmoe_aux_accumulator()
    if target_acc is not None and has_live_aux:
        if isinstance(target_acc, GL.GMoEAuxAccumulator):
            target_acc.add(aux, z_loss=z_loss)
        else:
            target_acc.append(aux)
    if not torch.compiler.is_compiling():
        self._g24_calls = getattr(self, "_g24_calls", 0) + 1
    if return_aux:
        self.last_aux_loss = None
        self.last_z_loss = None
        return out, aux
    if has_live_aux and target_acc is None:
        self.last_aux_loss = aux
        self.last_z_loss = z_loss
    else:
        self.last_aux_loss = None
        self.last_z_loss = None
    return out


_LOCK = threading.RLock()


class G24Handle:
    def __init__(self, model: nn.Module, mods: list[tuple[nn.Module, Any]], report: dict[str, Any]) -> None:
        self.model_ref, self._mods, self.report, self._live = weakref.ref(model), mods, report, True

    def uninstall(self) -> None:
        with _LOCK:
            if not self._live:
                return
            self._live = False
            for m, prev in self._mods:
                cur = m.__dict__.get("forward")
                if getattr(cur, "__func__", None) not in _G24_FORWARDS:
                    # someone chained another instance forward on top of ours: keep the chain intact (it still calls
                    # our forward -> `_g24_orig_forward`) rather than silently dropping THEIR patch
                    self.report.setdefault("uninstall_skipped_overpatched", []).append(type(m).__name__)
                    continue
                m.__dict__.pop("_g24_orig_forward", None)
                m.__dict__.pop("_g24_calls", None)
                if prev is not None:
                    m.forward = prev
                else:
                    m.__dict__.pop("forward", None)


_G24_FORWARDS = (g24_gmoe_forward,)


def patch_gmoe_fused_sigmoid_router(model: nn.Module) -> G24Handle:
    """Install `g24_gmoe_forward` on every `score="sigmoid"` `VideoGroupedMoE` (chains in front of any existing
    instance forward; transactional; double install rejected)."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    done: list[tuple[nn.Module, Any]] = []
    with _LOCK:
        try:
            for m in model.modules():
                if isinstance(m, VideoGroupedMoE) and getattr(m, "score", "") == "sigmoid":
                    if "_g24_orig_forward" in m.__dict__:
                        raise RuntimeError("VideoGroupedMoE already carries the G24 router forward (double patch)")
                    prev = m.__dict__.get("forward")
                    m._g24_orig_forward = m.forward
                    m.forward = g24_gmoe_forward.__get__(m, type(m))
                    done.append((m, prev))
        except BaseException:
            G24Handle(model, done, {}).uninstall()
            raise
    return G24Handle(model, done, {"n_gmoe_patched": len(done)})


__all__ = ["FusedSigmoidRouterFn", "router_shape_supported", "fused_sigmoid_route", "g24_gmoe_forward", "patch_gmoe_fused_sigmoid_router",
           "G24Handle", "files_sha256", "CLAMP_MIN", "router_bwd_launch", "router_bwd_reference", "gate_ds_reference",
           "DROPPED_PILOTS"]
