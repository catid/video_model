#!/usr/bin/env python3
"""Standalone verification + benchmark runner for Task G6 (`phase7_128m_online_distill.py`).

Modes (pytest is not installed in the env; every test is a plain function):
  --mode cpu          eviction-policy parity vs origin/main `mem_policy.py`, bank data placement, mini-model
                      streamer parity (full clip, prefix clips, original fifo streamer past eviction), QM
                      online carry parity, strict causality (exact 0.0), 120-frame constant state bytes,
                      B>1 per-sample eviction invariance.
  --mode gpu          zero-sync steady-state stream (`set_sync_debug_mode("error")`), cached-kf owned CUDA FFT
                      parity + activation, 120-frame constant CUDA memory, mini distill harness under
                      `DDP(static_graph=True)` + fullgraph KD compile (0 recompiles, frozen teacher, 0 syncs).
  --mode spills       ptxas 0/0/0 B spill + 0 divergent-barrier audit of the inductor Triton kernels emitted
                      for the fullgraph KD region (the only Triton code G6 introduces).
  --mode bench_stream real 128M (+QM) 512^2 single-pass streaming ms/frame + steady VRAM (fifo/two_timescale,
                      QM on/off, cached-kf on/off).
  --mode bench_distill 12-step compiled 400M H4-K4 -> 128M distill ms/step + peak VRAM.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CACHE_DIR = Path(
    os.environ.get("G6_CACHE_DIR")
    or os.path.join(os.environ.get("TMPDIR") or "/home/catid/gb300_runs/alf_128m/cache", "tmp_g6")
)
RUNS_DIR = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from gb300_speedup_lab.walnut_h4k4_lab import phase7_128m_online_distill as p7  # noqa: E402
from gb300_speedup_lab.walnut_h4k4_lab.stateful_streaming_128m import (  # noqa: E402
    StatefulStreamConfig,
    StatefulVOSStreamer,
)


def _import_stream_test_helpers() -> Any:
    """Import `test_stateful_streaming_128m` helpers WITHOUT letting it hide the GPU (it sets CVD='')."""
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import test_stateful_streaming_128m as h
    finally:
        if prev is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev
    return h


H = _import_stream_test_helpers()


def _mad(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def _load_ref_mem_policy() -> Any:
    """Load the W28-P2 reference `origin/main:hyena_attn_128m/src/models/mem_policy.py` (read-only)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = CACHE_DIR / "mem_policy_origin_main.py"
    try:
        src = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", "origin/main:hyena_attn_128m/src/models/mem_policy.py"],
            check=True, capture_output=True, text=True, timeout=60,
        ).stdout
        dst.write_text(src)
    except Exception:
        if not dst.exists():  # no git remote ref and no cached copy -> cannot build the reference
            raise
    spec = importlib.util.spec_from_file_location("_g6_ref_mem_policy", str(dst))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@dataclasses.dataclass
class _RefMem:
    fifo_k: torch.Tensor
    fifo_v: torch.Tensor
    fifo_valid: torch.Tensor
    step_idx: int
    fifo_step: torch.Tensor | None = None
    prompt_step: torch.Tensor | None = None
    fifo_qual: torch.Tensor | None = None


# =============================================================================
# CPU tests
# =============================================================================


def test_evict_idx_parity_random() -> dict[str, int]:
    """`compute_kv_evict_idx` == reference `compute_eval_mem_evict_idx` on random banks (all 5 policies)."""
    ref = _load_ref_mem_policy()
    g = torch.Generator().manual_seed(7)
    n_cases = 0
    for pol in p7.KV_POLICIES:
        for M in (1, 2, 3, 6, 9):
            for nk in (1, 2, 3):
                for trial in range(40):
                    B, K = 3, 2
                    valid = torch.rand(B, K, M, generator=g) > 0.3
                    # right-aligned chronological valid suffix (+ occasionally arbitrary masks)
                    if trial % 4 != 0:
                        n_v = torch.randint(0, M + 1, (B, K), generator=g)
                        valid = torch.arange(M).view(1, 1, M) >= (M - n_v).unsqueeze(-1)
                    steps = torch.sort(torch.randint(1, 60, (B, K, M), generator=g), dim=-1).values.to(torch.int32)
                    steps = torch.where(valid, steps, torch.full_like(steps, -1))
                    prompt = torch.randint(0, 3, (B, K), generator=g).to(torch.int32) * (trial % 3 == 0)
                    qual = torch.rand(B, K, M, generator=g)
                    if trial % 5 == 0:
                        qual = (qual * 4).round() / 4  # exact ties
                    cur = int(steps.max().item()) + 1 + trial % 3
                    kw = dict(fifo_valid=valid, fifo_step=steps, prompt_step=prompt, cur_step=cur,
                              fifo_qual=qual, min_gap=1 + trial % 6, num_key=nk)
                    a = p7.compute_kv_evict_idx(policy=pol, **kw)
                    b = ref.compute_eval_mem_evict_idx(policy=pol, **kw)
                    assert torch.equal(a, b), f"evict mismatch pol={pol} M={M} nk={nk} trial={trial}: {a} vs {b}"
                    n_cases += 1
    print(f"  [evict_idx parity] {n_cases} random banks x 5 policies: exact")
    return {"evict_idx_cases": n_cases}


def _bank_vs_ref_sequence(pol: str, M: int, nk: int, T: int, seed: int, B: int = 3) -> int:
    ref = _load_ref_mem_policy()
    g = torch.Generator().manual_seed(seed)
    L0, L, Hh, D = 3, 2, 1, 2
    bank = p7.TwoTimescaleKVBank(cap_dyn=M)
    k0 = torch.zeros(B, L0, Hh, D)
    k_all, _ = bank.stage_current(k0, k0.clone(), step_idx=0)
    assert torch.equal(k_all, k0)
    bank.commit(torch.ones(B), cur_step=0, policy=pol, min_gap=4, num_key=nk, validate=True)
    rm = _RefMem(
        fifo_k=torch.zeros(B, 1, M, 1, 1), fifo_v=torch.zeros(B, 1, M, 1, 1),
        fifo_valid=torch.zeros(B, 1, M, dtype=torch.bool), step_idx=1,
    )
    checks = 0
    for t in range(1, T):
        kt = torch.full((B, L, Hh, D), float(t))
        prev_steps = None if bank.step is None else bank.step.clone()
        prev_valid = None if bank.valid is None else bank.valid.clone()
        k_all, v_all = bank.stage_current(kt, kt + 0.5, step_idx=t)
        # attended view = [t0 | retained (physical order) | current]
        assert int(k_all.shape[1]) == L0 + (bank.n_valid + 1) * L
        assert float(k_all[:, :L0].abs().max()) == 0.0
        for b in range(B):
            ids = sorted({int(x) for x in k_all[b, L0:, 0, 0].tolist()})
            exp = sorted(({int(s) for s, v in zip(prev_steps[b].tolist(), prev_valid[b].tolist()) if v} if prev_steps is not None else set()) | {t})
            assert ids == exp, f"attended ids {ids} != {exp} (pol={pol}, t={t}, b={b})"
            assert torch.equal(v_all[b, L0:, 0, 0], k_all[b, L0:, 0, 0] + 0.5)
        q = torch.rand(B, generator=g)
        if t % 7 == 3:
            q[0] = 0.0
        bank.commit(q, cur_step=t, policy=pol, min_gap=4, num_key=nk, validate=True)
        # reference step
        nxt = dataclasses.replace(
            rm,
            fifo_k=torch.cat([rm.fifo_k[:, :, 1:], torch.full((B, 1, 1, 1, 1), float(t))], dim=2),
            fifo_v=torch.cat([rm.fifo_v[:, :, 1:], torch.full((B, 1, 1, 1, 1), float(t))], dim=2),
            step_idx=t + 1,
        )
        rm, _ = ref.apply_eval_mem_policy(
            policy=pol, min_gap=4, prev_mem_state=rm, next_mem_state=nxt,
            hp_mask=torch.zeros(B, 1, dtype=torch.bool), wrote_mask=torch.ones(B, 1, dtype=torch.bool),
            q_cur=q.view(B, 1), num_key=nk,
        )
        assert torch.equal(bank.step, rm.fifo_step[:, 0].to(torch.int32)), f"steps {bank.step} vs {rm.fifo_step[:, 0]}"
        assert torch.equal(bank.valid, rm.fifo_valid[:, 0])
        assert torch.allclose(bank.qual, rm.fifo_qual[:, 0].float())
        # physical data placement: slot phys[b, j] holds frame step[b, j]
        slots = bank.buf_k[:, L0:].view(B, M + 1, L, Hh, D)
        for b in range(B):
            for j in range(M):
                if bool(bank.valid[b, j]):
                    pj = int(bank.phys[b, j])
                    assert float(slots[b, pj].min()) == float(slots[b, pj].max()) == float(bank.step[b, j])
                    assert float(rm.fifo_k[b, 0, j, 0, 0]) == float(bank.step[b, j])
            assert sorted(bank.phys[b].tolist()) == list(range(M)), "phys must stay a permutation"
        checks += 1
    return checks


def test_bank_sequence_parity_vs_apply_eval_mem_policy() -> dict[str, int]:
    n = 0
    for pol in p7.KV_POLICIES:
        for M in (1, 2, 4, 6):
            for nk in (1, 2, 3):
                n += _bank_vs_ref_sequence(pol, M, nk, T=40, seed=100 + M * 7 + nk)
    print(f"  [bank vs apply_eval_mem_policy] {n} commits (5 policies x M in 1,2,4,6 x num_key 1..3): exact steps/"
          f"valid/qual + K/V physical placement + attended view")
    return {"bank_commit_checks": n}


def _mini(seed: int, *, mf: bool = False, ic2: bool = False, qm: bool = False, alf: Any = None, t_len: int = 8) -> nn.Module:
    m = H._build_mini_corrgdn2(img_size=64, t_len=t_len, use_mf_bank=mf, alf_cfg=alf, seed=seed)
    H._activate_zero_init_weights(m, activate_mf_occ=mf, activate_ic2=ic2, seed=seed)
    if qm:
        from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import (
            make_walnut_h4k4_qm_k2_config,
            patch_walnut_h4k4_query_mask_k2,
        )

        patch_walnut_h4k4_query_mask_k2(m, make_walnut_h4k4_qm_k2_config(), iter1_aux=False, strict_pattern=False)
        g = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            for _n, p in m.qm_refiner.named_parameters():
                if bool((p == 0).all()):
                    p.copy_(torch.randn(p.shape, generator=g) * 1.0)
    m.eval()
    return m


def _cfg(**kw: Any) -> p7.Phase7StreamConfig:
    base = dict(k_mem=8, kv_policy="two_timescale", use_nvsubq_fft=False, validate_bank=True)
    base.update(kw)
    return p7.Phase7StreamConfig(**base)


@torch.inference_mode()
def test_streamer_parity_full_clip() -> dict[str, float]:
    torch.manual_seed(11)
    B, T = 2, 8
    frames = torch.rand(B, T, 3, 64, 64)
    pm = H._make_prompt_mask(B, 64, 64, seed=12)
    errs: dict[str, float] = {}
    m = _mini(201)
    ref = m(frames, pm, return_aux=False)
    for pol in ("fifo", "two_timescale", "quality"):
        st = p7.Phase7OnlineStreamer(m, _cfg(k_mem=T, kv_policy=pol)).run_clip(frames, pm)
        e = max(_mad(ref["mask_logits"], st["mask_logits"]), _mad(ref["occ_logits"], st["occ_logits"]))
        errs[f"plain_{pol}_vs_full_clip"] = e
        assert e < 1e-4, (pol, e)
    # all-active (MFBank + FastIC2) vs causal-patched reference
    m2 = _mini(202, mf=True, ic2=True)
    st2 = p7.Phase7OnlineStreamer(m2, _cfg(k_mem=T)).run_clip(frames, pm)
    H._patch_causal_mfbank_and_ic2_for_ref(m2)
    ref2 = m2(frames, pm, return_aux=False)
    errs["all_active_vs_causal_ref"] = max(_mad(ref2["mask_logits"], st2["mask_logits"]), _mad(ref2["occ_logits"], st2["occ_logits"]))
    assert errs["all_active_vs_causal_ref"] < 1e-4, errs
    print("  [streamer vs full clip T<=k_mem] " + "  ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    return errs


@torch.inference_mode()
def test_streamer_qm_online_carry_parity() -> dict[str, float]:
    """QM K=2 online_state carry: streamer == full-clip QM forward AND == every clipped prefix (T=1 steps)."""
    torch.manual_seed(21)
    B, T = 2, 7
    frames = torch.rand(B, T, 3, 64, 64)
    pm = H._make_prompt_mask(B, 64, 64, seed=22)
    m = _mini(211, qm=True)
    ref = m(frames, pm, return_aux=False)
    st = p7.Phase7OnlineStreamer(m, _cfg(k_mem=T + 1))
    out = st.run_clip(frames, pm)
    e_full = max(_mad(ref["mask_logits"], out["mask_logits"]), _mad(ref["occ_logits"], out["occ_logits"]),
                 _mad(ref["qm_coarse_logits"], out["qm_coarse_logits"]))
    assert e_full < 1e-4, e_full
    e_pref = 0.0
    for t in range(T):
        rp = m(frames[:, : t + 1], pm, return_aux=False)
        e_pref = max(e_pref, _mad(rp["mask_logits"][:, -1], out["mask_logits"][:, t]),
                     _mad(rp["occ_logits"][:, -1], out["occ_logits"][:, t]))
    assert e_pref < 1e-4, e_pref
    # QM must be live (removing it changes the outputs)
    st_noqm = p7.Phase7OnlineStreamer(m, _cfg(k_mem=T + 1, use_qm=False)).run_clip(frames, pm)
    eff = _mad(st_noqm["mask_logits"][:, 1:], out["mask_logits"][:, 1:])
    assert eff > 100.0 * max(e_full, 1e-7), f"QM refiner had no effect ({eff} vs parity err {e_full})"
    assert st._state is not None and st._state.qm_state is not None
    assert tuple(st._state.qm_state.shape) == (B, m.qm_refiner.num_queries, m.qm_refiner.d_q)
    print(f"  [QM K=2 online carry] full-clip={e_full:.2e} prefix-clips(max over t)={e_pref:.2e} qm_effect={eff:.2e}")
    return {"qm_full_clip": e_full, "qm_prefix_clips": e_pref, "qm_effect": eff}


@torch.inference_mode()
def test_fifo_matches_original_streamer_past_eviction() -> dict[str, float]:
    """With `fifo` the tensorized bank must reproduce the original Python-list streamer for T >> k_mem."""
    torch.manual_seed(31)
    B, T = 2, 16
    frames = torch.rand(B, T, 3, 64, 64)
    pm = H._make_prompt_mask(B, 64, 64, seed=32)
    m = _mini(221, mf=True, ic2=True)
    errs = {}
    for km, asym in ((4, "match_causal_full"), (5, "match_causal_full"), (3, "match_causal_full"), (2, "match_causal_full")):
        a = StatefulVOSStreamer(m, StatefulStreamConfig(k_mem=km, eviction_policy="fifo", asym_kv_mode=asym)).run_clip(frames, pm)
        b = p7.Phase7OnlineStreamer(m, _cfg(k_mem=km, kv_policy="fifo", asym_kv_mode=asym)).run_clip(frames, pm)
        e = max(_mad(a["mask_logits"], b["mask_logits"]), _mad(a["occ_logits"], b["occ_logits"]))
        errs[f"k{km}_{asym}"] = e
        assert e < 1e-4, (km, e)
    print("  [fifo vs original streamer, T=16] " + "  ".join(f"{k}={v:.2e}" for k, v in errs.items()))
    return errs


@torch.inference_mode()
def test_strict_causality_with_eviction() -> dict[str, float]:
    torch.manual_seed(41)
    B, T, cut = 2, 14, 9
    fa = torch.rand(B, T, 3, 64, 64)
    fb = fa.clone()
    fb[:, cut:] = (fb[:, cut:] + 5.0 * torch.randn_like(fb[:, cut:])).clamp(0.0, 1.0)
    pm = H._make_prompt_mask(B, 64, 64, seed=42)
    m = _mini(231, mf=True, ic2=True, qm=True)
    out = {}
    for pol in ("two_timescale", "quality", "spread"):
        st = p7.Phase7OnlineStreamer(m, _cfg(k_mem=5, kv_policy=pol))
        a = st.run_clip(fa, pm)
        b = st.run_clip(fb, pm)
        past = max(_mad(a["mask_logits"][:, :cut], b["mask_logits"][:, :cut]), _mad(a["occ_logits"][:, :cut], b["occ_logits"][:, :cut]),
                   _mad(a["q_score"][:, :cut], b["q_score"][:, :cut]))
        fut = _mad(a["mask_logits"][:, cut:], b["mask_logits"][:, cut:])
        assert past == 0.0, (pol, past)
        assert fut > 1e-3, (pol, fut)
        out[pol] = past
    print(f"  [strict causality k_mem=5 T=14, perturb t>={cut}] past diff = 0.0 exact for {list(out)} (future changed)")
    return {"past_diff_max": max(out.values())}


@torch.inference_mode()
def test_constant_state_bytes_120_frames() -> dict[str, int]:
    torch.manual_seed(51)
    T, K = 120, 8
    frames = torch.rand(1, T, 3, 64, 64)
    pm = H._make_prompt_mask(1, 64, 64, seed=52)
    m = H._build_mini_corrgdn2(img_size=64, asym_kv_min_hw=4, seed=241)
    H._activate_zero_init_weights(m, activate_mf_occ=True, activate_ic2=True, seed=241)
    m.eval()
    res = {}
    for pol, asym in (("two_timescale", "match_causal_full"), ("two_timescale", "pool_t_gt_0"), ("fifo", "match_causal_full")):
        st = p7.Phase7OnlineStreamer(m, _cfg(k_mem=K, kv_policy=pol, asym_kv_mode=asym))
        st.reset(frames[:, 0], pm)
        trace = [st.state_bytes()]
        bank_trace: list[int] = []
        for t in range(1, T):
            o = st.step(frames[:, t], frame_idx=t)
            assert torch.isfinite(o["mask_logits"]).all()
            trace.append(st.state_bytes())
            bank_trace.append(p7._tensor_nbytes(st._state.kv_banks))
            bank = st._state.kv_banks[m.first_a_idx]
            assert bank.n_valid == min(t, K - 2) and o["info"]["kv_slots_stored"] == 1 + min(t, K - 2)
        steady = trace[K - 1 :]  # hyena/MF rings fill until t = K-1; the KV bank buffer is fixed from t = 1
        assert min(bank_trace) == max(bank_trace), f"KV bank bytes drift {sorted(set(bank_trace))}"
        assert min(steady) == max(steady), f"state drift {pol}/{asym}: {sorted(set(steady))}"
        if pol == "two_timescale":
            # long-horizon keyframes: the pinned 2 slots retain frames far older than the recent window
            assert min(int(s) for s in bank.step[0].tolist()) < T - 1 - (K - 2), bank.step
        res[f"{pol}:{asym}"] = steady[-1]
        res[f"{pol}:{asym}:kv_bank"] = bank_trace[-1]
    print("  [120-frame state bytes] KV bank constant from t=1, total constant from t=K-1: "
          + "  ".join(f"{k}={v}B" for k, v in res.items()))
    assert res["two_timescale:pool_t_gt_0"] < res["two_timescale:match_causal_full"]
    return res


@torch.inference_mode()
def test_batch_per_sample_eviction_invariance() -> dict[str, float]:
    torch.manual_seed(61)
    T = 12
    frames = torch.rand(2, T, 3, 64, 64)
    pm = H._make_prompt_mask(2, 64, 64, seed=62)
    m = _mini(251, mf=False, ic2=False, qm=True)
    st = p7.Phase7OnlineStreamer(m, _cfg(k_mem=5))
    both = st.run_clip(frames, pm)
    st_b = [p7.Phase7OnlineStreamer(m, _cfg(k_mem=5)).run_clip(frames[b : b + 1], pm[b : b + 1]) for b in range(2)]
    e = max(_mad(both["mask_logits"][b : b + 1], st_b[b]["mask_logits"]) for b in range(2))
    assert e < 1e-4, e
    print(f"  [B=2 per-sample two_timescale eviction == 2x B=1] max={e:.2e}")
    return {"batch_invariance": e}


def test_bern_kl_identity() -> dict[str, float]:
    """`_bern_kl` (softplus form) == BCE-difference definition, == 0 at z_s == z_t, matching gradients."""
    g = torch.Generator().manual_seed(9)
    zs = (torch.randn(4, 3, 1, 17, 19, generator=g, dtype=torch.float64) * 6).requires_grad_(True)
    zt = torch.randn(4, 3, 1, 17, 19, generator=g, dtype=torch.float64) * 6
    inv_tau = torch.tensor(0.5, dtype=torch.float64)
    a = p7._bern_kl(zs, zt, inv_tau)
    pt = torch.sigmoid(zt.float() * inv_tau)
    ref = (torch.nn.functional.binary_cross_entropy_with_logits(zs.float() * inv_tau, pt, reduction="none")
           - torch.nn.functional.binary_cross_entropy_with_logits(zt.float() * inv_tau, pt, reduction="none")).mean() / inv_tau**2
    ga, = torch.autograd.grad(a, zs)
    zs2 = zs.detach().clone().requires_grad_(True)
    ref2 = (torch.nn.functional.binary_cross_entropy_with_logits(zs2.float() * inv_tau, pt, reduction="none")
            - torch.nn.functional.binary_cross_entropy_with_logits(zt.float() * inv_tau, pt, reduction="none")).mean() / inv_tau**2
    gr, = torch.autograd.grad(ref2, zs2)
    e_val, e_grad = abs(float(a - ref)), float((ga - gr).abs().max())
    z0 = float(p7._bern_kl(zt, zt, inv_tau))
    assert e_val < 1e-5 and e_grad < 1e-8 and abs(z0) < 1e-6, (e_val, e_grad, z0)
    print(f"  [bern_kl] softplus form vs BCE definition: val {e_val:.1e} grad {e_grad:.1e} | KL(x||x)={z0:.1e}")
    return {"val_err": e_val, "grad_err": e_grad, "kl_self": z0}


def run_cpu() -> dict[str, Any]:
    torch.set_num_threads(min(16, os.cpu_count() or 1))
    res: dict[str, Any] = {}
    for fn in (
        test_bern_kl_identity,
        test_evict_idx_parity_random,
        test_bank_sequence_parity_vs_apply_eval_mem_policy,
        test_streamer_parity_full_clip,
        test_streamer_qm_online_carry_parity,
        test_fifo_matches_original_streamer_past_eviction,
        test_strict_causality_with_eviction,
        test_constant_state_bytes_120_frames,
        test_batch_per_sample_eviction_invariance,
    ):
        t0 = time.time()
        print(f"[cpu] {fn.__name__} ...", flush=True)
        res[fn.__name__] = fn()
        print(f"[cpu] {fn.__name__} PASS ({time.time() - t0:.1f}s)", flush=True)
    return res


# =============================================================================
# GPU tests
# =============================================================================


def _gpu_mini(seed: int, **kw: Any) -> nn.Module:
    return _mini(seed, **kw).cuda()


def test_gpu_zero_sync_stream_and_nvsubq() -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(71)
    T, K = 130, 6
    frames = torch.rand(1, T, 3, 64, 64, device=dev)
    pm = H._make_prompt_mask(1, 64, 64, seed=72).to(dev)
    m = _gpu_mini(261, mf=True, ic2=True, qm=True)
    out: dict[str, Any] = {}
    ml_nv = torch.zeros(1, T, 1, 64, 64, device=dev)   # preallocated sinks: no growing output lists
    ml_pt = torch.zeros(1, T, 1, 64, 64, device=dev)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st_nv = p7.Phase7OnlineStreamer(m, p7.Phase7StreamConfig(k_mem=K, kv_policy="two_timescale", use_nvsubq_fft=True))
        st_pt = p7.Phase7OnlineStreamer(m, p7.Phase7StreamConfig(k_mem=K, kv_policy="two_timescale", use_nvsubq_fft=False))
        ml_nv[:, 0].copy_(st_nv.reset(frames[:, 0], pm)["mask_logits"][:, 0])
        ml_pt[:, 0].copy_(st_pt.reset(frames[:, 0], pm)["mask_logits"][:, 0])
        hs = [s for s in st_nv._state.hyena_states.values()]
        assert hs and all(s.nvsubq_on and s.kf_nvsubq is not None for s in hs), "cached-kf CUDA FFT not active"
        assert all(not s.nvsubq_on for s in st_pt._state.hyena_states.values())
        ml_nv[:, 1].copy_(st_nv.step(frames[:, 1])["mask_logits"][:, 0])
        torch.cuda.synchronize()
        mem_trace = []
        torch.cuda.set_sync_debug_mode("error")
        try:
            for t in range(2, T):
                ml_nv[:, t].copy_(st_nv.step(frames[:, t], frame_idx=t)["mask_logits"][:, 0])
                mem_trace.append(torch.cuda.memory_allocated())
        finally:
            torch.cuda.set_sync_debug_mode("default")
        for t in range(1, T):
            ml_pt[:, t].copy_(st_pt.step(frames[:, t], frame_idx=t)["mask_logits"][:, 0])
        torch.cuda.synchronize()
    rel = float(((ml_nv - ml_pt).abs().max() / ml_pt.abs().max().clamp_min(1e-6)).item())
    out["nvsubq_vs_torch_fft_e2e_rel"] = rel
    assert rel < 5e-2, rel
    steady = mem_trace[K:]  # t >= K+2: every ring / bank is full
    out["cuda_mem_steady_min"], out["cuda_mem_steady_max"] = min(steady), max(steady)
    assert max(steady) - min(steady) == 0, f"CUDA memory drift {min(steady)}..{max(steady)}"
    out["zero_sync_steps"] = T - 2
    print(f"  [gpu stream] 0 syncs over {T - 2} steady steps (sync_debug=error) | CUDA mem constant over "
          f"{len(steady)} frames = {steady[-1] / 2**20:.2f} MiB | cached-kf vs torch FFT e2e rel={rel:.2e}")
    return out


def test_gpu_nvsubq_layer_parity() -> dict[str, float]:
    """Single HyenaND3D layer: cached-kf owned CUDA FFT step == FP32 torch FFT step (bf16 tolerance)."""
    dev = torch.device("cuda")
    m = _gpu_mini(271)
    blk = next(b for b in m.blocks if getattr(b, "kind", "H") == "H")
    mixer = blk.mixer
    torch.manual_seed(5)
    Hp = Wp = 4
    errs = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        s_nv, s_pt = p7._Phase7HyenaState(), p7._Phase7HyenaState()
        for t in range(6):
            x = torch.randn(1, 1, Hp, Wp, mixer.d_model if mixer.wq.in_features == mixer.d_model else mixer.wq.in_features, device=dev)
            y_nv = p7._phase7_hyena_step(mixer, x, s_nv, step_idx=t, max_hist=8, use_nvsubq=True)
            y_pt = p7._phase7_hyena_step(mixer, x, s_pt, step_idx=t, max_hist=8, use_nvsubq=False)
            errs.append(float(((y_nv.float() - y_pt.float()).abs().max() / y_pt.float().abs().max().clamp_min(1e-6)).item()))
        assert s_nv.nvsubq_on and not s_pt.nvsubq_on
    e = max(errs)
    assert e < 3e-2, errs
    print(f"  [gpu nvsubq layer] cached-kf vs torch FFT rel max over 6 ticks = {e:.2e}")
    return {"nvsubq_layer_rel": e}


def _mini_distill_student(T: int, seed: int) -> nn.Module:
    """`_build_mini_corrgdn2` kwargs + `use_motion_gate=False`.

    Upstream `SAMURAIMotionGate` (models.py:19150) computes `where(in_prod, a, 1).prod(-1)`: its EAGER `ProdBackward`
    host-syncs (zero check) and its INDUCTOR backward produces non-finite grads on this mini config (scratch bisect:
    compiling only `mid_corr_block` -> 117/317 NaN grads; `decoder`/`stem` alone -> 0). Both are upstream of G6, so
    the mini harness test drops the gate; the real 128M bench keeps it and reports clip_scale / sync sites.
    """
    from gb300_speedup_lab.alf_128m.alf_module import build_slimb_ic2_128m

    torch.manual_seed(seed)
    return build_slimb_ic2_128m(
        d_model=64, d_ff=128, kernel_groups=8, img_size=64, t_len=T, causal_temporal=True, device="cpu",
        extra_model_kwargs={
            "patch_size": 16, "head_dim": 16, "hyena_backend": "pytorch", "use_gluon_gdn2": False, "use_fp8_sdpa": False,
            "asym_kv_min_hw": 24, "corr_feat_dim": 32, "corr_out_dim": 32, "corr_mid_dim": 32, "corr_mid_out_dim": 32,
            "mf_bank_dim": 24, "use_mf_bank": False, "dec_dim": 32, "stem_c2": 16, "stem_c4": 32, "fast_2tap_d2": 16,
            "use_iter_corr_2pass": True, "iter_corr_dim": 16, "use_s8_anchor_corr": False, "num_registers": 0,
            "delta_num_anchors": 0, "use_motion_gate": False,
        },
    )


def test_gpu_distill_harness_ddp_compile() -> dict[str, Any]:
    """Mini teacher (D=96) -> mini student (+QM): DDP(static_graph) + regional fullgraph compile + fullgraph KD region."""
    import torch._dynamo
    from torch._dynamo.utils import counters

    dev = torch.device("cuda")
    torch.manual_seed(81)
    B, T = 2, 4
    teacher = H._build_mini_corrgdn2(img_size=64, t_len=T, d_model=96, d_ff=192, use_mf_bank=False, seed=281)
    H._activate_zero_init_weights(teacher, activate_mf_occ=False, activate_ic2=True, seed=281)
    teacher = teacher.to(dev)
    student = _mini_distill_student(T, seed=282).to(dev)
    from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import (
        make_walnut_h4k4_qm_k2_config,
        patch_walnut_h4k4_query_mask_k2,
    )

    patch_walnut_h4k4_query_mask_k2(student, make_walnut_h4k4_qm_k2_config(), iter1_aux=True, strict_pattern=False)
    with p7.tf32_enabled():
        # Regional fullgraph compile of the student's `stem` + `decoder` (+ the fullgraph KD region in the harness).
        # `mid_corr_block` stays eager on this MINI config: upstream compiled mid_corr_block -> non-finite grads here
        # (scratch bisect: region_mid_corr_block 117/317 NaN, region_decoder / region_stem 0). The real 128M bench
        # runs the full production `apply_regional_compile` and reports clip_scale (0.0 == guarded non-finite step).
        harness = p7.build_phase7_distill_harness(student, teacher, device=dev, ddp=True, compile_student=False,
                                                  compile_teacher=False, fast_teacher=False, compile_qm=True)
        for region in ("stem", "decoder"):
            getattr(student, region).compile(mode="default", dynamic=False, fullgraph=True)
        assert isinstance(harness.student, torch.nn.parallel.DistributedDataParallel)
        assert harness.student.static_graph
        frames = torch.rand(B, T, 3, 64, 64, device=dev)
        pm = H._make_prompt_mask(B, 64, 64, seed=83).to(dev)
        tgt = (torch.rand(B, T, 1, 64, 64, device=dev) > 0.6).float()
        t_before = [p.detach().clone() for p in teacher.parameters()]
        s_before = [p.detach().clone() for p in student.parameters()]
        logs = []
        for i in range(3):
            logs.append(harness.step(frames, pm, tgt))
        torch.cuda.synchronize()
        frames_kd = dict(counters["stats"])
        n_graphs = int(counters["stats"].get("unique_graphs", 0))
        # (a) harness-owned fwd/bwd/loss/zclip: hard zero-sync gate
        torch.cuda.set_sync_debug_mode("error")
        try:
            for i in range(2):
                logs.append(harness.forward_backward(frames, pm, tgt))
                torch.cuda.set_sync_debug_mode("default")
                harness.clip_and_step()
                torch.cuda.set_sync_debug_mode("error")
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        n_graphs_after = int(counters["stats"].get("unique_graphs", 0))
    assert n_graphs_after == n_graphs, f"recompiles after warmup: {n_graphs} -> {n_graphs_after}"
    assert all(torch.equal(a, b) for a, b in zip(t_before, teacher.parameters())), "teacher weights changed"
    assert all(p.grad is None for p in teacher.parameters()), "teacher accumulated grads"
    moved = sum(int(not torch.equal(a, b)) for a, b in zip(s_before, student.parameters()))
    assert moved > 0.5 * len(s_before), f"only {moved}/{len(s_before)} student params moved"
    clip_scales = torch.stack([l["clip_scale"] for l in logs]).tolist()
    assert all(c > 0.0 for c in clip_scales), f"zclip guarded non-finite grads: {clip_scales}"
    losses = torch.stack([l["loss"] for l in logs]).tolist()
    kd = logs[-1]["kd_terms"].tolist()
    # (b) upstream Walnut optimizer step: report (not gate) its first host sync -- run LAST (may abort mid-step)
    with p7.tf32_enabled():
        harness.forward_backward(frames, pm, tgt)
        opt_sites = _first_sync_site(harness.clip_and_step)
    assert all(x == x and abs(x) < 1e4 for x in losses), losses
    assert all(x >= -1e-6 for x in kd) and kd[0] > 0 and kd[3] > 0, kd
    print(f"  [gpu distill mini] DDP(static_graph) + fullgraph stem/decoder/KD | 0 syncs in fwd/bwd/loss/zclip over 2 "
          f"steps | unique_graphs {n_graphs} (0 recompiles) | student params moved {moved}/{len(s_before)} | teacher frozen | "
          f"losses={['%.4f' % x for x in losses]} kd={['%.4f' % x for x in kd]}")
    print(f"  [gpu distill mini] upstream Walnut optimizer.step first host sync (report-only): {opt_sites}")
    del frames_kd
    return {"losses": losses, "kd_terms": kd, "unique_graphs": n_graphs, "student_params_moved": moved,
            "upstream_optimizer_first_sync": opt_sites}


def _first_sync_site(fn: Any) -> str | None:
    """Run `fn()` under `sync_debug_mode=error`; return the innermost repo `file:line` of the first host sync, or None.

    (Warn mode de-duplicates per call site in C++, so it under-counts; error mode is exact for the FIRST sync.)
    Only call this LAST on a stateful object: an exception mid-`fn` can leave it half-updated.
    """
    import traceback

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn()
        return None
    except RuntimeError as e:
        if "synchronizing" not in str(e):
            raise
        frames = [f for f in traceback.extract_tb(e.__traceback__) if "site-packages" not in f.filename]
        f = frames[-1]
        return f"{os.path.relpath(f.filename, REPO_ROOT)}:{f.lineno} ({(f.line or '').strip()[:90]})"
    finally:
        torch.cuda.set_sync_debug_mode("default")


def test_gpu_compile_qm_parity_zero_sync() -> dict[str, float]:
    """`compile_qm=True` (fullgraph QM refiner) == eager QM streaming, and steady ticks stay host-sync free."""
    dev = torch.device("cuda")
    torch.manual_seed(91)
    T = 16
    frames = torch.rand(1, T, 3, 64, 64, device=dev)
    pm = H._make_prompt_mask(1, 64, 64, seed=92).to(dev)
    m = _gpu_mini(291, mf=True, ic2=True, qm=True)
    outs = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for tag, cq in (("eager", False), ("compiled", True)):
            st = p7.Phase7OnlineStreamer(m, p7.Phase7StreamConfig(k_mem=6, compile_qm=cq))
            ml = torch.zeros(1, T, 1, 64, 64, device=dev)
            ml[:, 0].copy_(st.reset(frames[:, 0], pm)["mask_logits"][:, 0])
            for t in range(1, 4):
                ml[:, t].copy_(st.step(frames[:, t])["mask_logits"][:, 0])
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                for t in range(4, T):
                    ml[:, t].copy_(st.step(frames[:, t])["mask_logits"][:, 0])
            finally:
                torch.cuda.set_sync_debug_mode("default")
            outs[tag] = ml.float()
    rel = float(((outs["eager"] - outs["compiled"]).abs().max() / outs["eager"].abs().max().clamp_min(1e-6)).item())
    assert rel < 2e-2, rel
    print(f"  [gpu compile_qm] compiled-QM vs eager-QM stream rel={rel:.2e} | 0 syncs over {T - 4} steady ticks (both)")
    return {"compile_qm_rel": rel}


def _stream_collect(m: nn.Module, cfg: p7.Phase7StreamConfig, frames: torch.Tensor, pm: torch.Tensor,
                    *, sync_check_from: int | None = None) -> tuple[dict[str, torch.Tensor], Any, list[int]]:
    """Stream a clip into preallocated sinks; optional hard zero-sync gate from tick `sync_check_from` on."""
    B, T = int(frames.shape[0]), int(frames.shape[1])
    H, W = int(frames.shape[-2]), int(frames.shape[-1])
    dev = frames.device
    ml = torch.zeros(B, T, 1, H, W, device=dev)
    ol = torch.zeros(B, T, 1, device=dev)
    qs = torch.zeros(B, T, device=dev)
    st = p7.Phase7OnlineStreamer(m, cfg)
    mem: list[int] = []
    o = st.reset(frames[:, 0], pm)
    ml[:, 0].copy_(o["mask_logits"][:, 0]); ol[:, 0].copy_(o["occ_logits"][:, 0]); qs[:, 0].copy_(o["info"]["q_score"])
    for t in range(1, T):
        if sync_check_from is not None and t == sync_check_from:
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
        try:
            o = st.step(frames[:, t], frame_idx=t)
            ml[:, t].copy_(o["mask_logits"][:, 0]); ol[:, t].copy_(o["occ_logits"][:, 0]); qs[:, t].copy_(o["info"]["q_score"])
        finally:
            if sync_check_from is not None and t == T - 1:
                torch.cuda.set_sync_debug_mode("default")
        del o
        mem.append(torch.cuda.memory_allocated())
    torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    return {"mask_logits": ml, "occ_logits": ol, "q_score": qs}, st, mem


def test_gpu_cuda_graph_parity_causality_o1() -> dict[str, Any]:
    """Per-tick CUDA graph == eager streaming (FP32 <= 1e-5, BF16 exact), 0 syncs on replays, constant CUDA memory
    over 130 frames, exact 0.0 causality under future-frame perturbation."""
    dev = torch.device("cuda")
    torch.manual_seed(301)
    T, K = 130, 6
    frames = torch.rand(1, T, 3, 64, 64, device=dev)
    pm = H._make_prompt_mask(1, 64, 64, seed=302).to(dev)
    m = _gpu_mini(311, mf=True, ic2=True, qm=True)
    res: dict[str, Any] = {}
    with torch.inference_mode():
        for tag, ac in (("fp32", False), ("bf16", True)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
                base = dict(k_mem=K, kv_policy="two_timescale", use_nvsubq_fft=ac)
                ref, _st0, _ = _stream_collect(m, p7.Phase7StreamConfig(**base), frames, pm)
                gph, stg, mem = _stream_collect(m, p7.Phase7StreamConfig(**base, cuda_graph=True), frames, pm,
                                                sync_check_from=K + 6)
            assert stg.graph_active, "graph was never captured"
            d = max(_mad(ref[k], gph[k]) for k in ref)
            res[f"graph_vs_eager_{tag}"] = d
            if ac:
                assert d == 0.0, f"bf16 graph replay not bit-exact vs eager: {d}"
            else:
                assert d <= 1e-5, f"fp32 graph replay diff {d}"
            steady = mem[K + 8:]
            res[f"cuda_mem_drift_{tag}"] = int(max(steady) - min(steady))
            assert max(steady) == min(steady), f"graph-mode CUDA memory drift {min(steady)}..{max(steady)}"
        # causality in graph mode (bf16)
        cut = 70
        fb = frames.clone()
        fb[:, cut:] = (fb[:, cut:] + 5.0 * torch.randn_like(fb[:, cut:])).clamp(0.0, 1.0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cfgg = p7.Phase7StreamConfig(k_mem=K, kv_policy="two_timescale", cuda_graph=True)
            a, _, _ = _stream_collect(m, cfgg, frames, pm)
            b, _, _ = _stream_collect(m, cfgg, fb, pm)
        past = max(_mad(a[k][:, :cut], b[k][:, :cut]) for k in a)
        fut = _mad(a["mask_logits"][:, cut:], b["mask_logits"][:, cut:])
        assert past == 0.0 and fut > 1e-3, (past, fut)
        res["graph_causality_past_diff"] = past
        # guards: premature capture (rings/banks not full) and eager-after-capture must both raise
        with torch.autocast("cuda", dtype=torch.bfloat16):
            st_early = p7.Phase7OnlineStreamer(m, p7.Phase7StreamConfig(k_mem=K, cuda_graph=True, graph_warmup=3))
            st_early.reset(frames[:, 0], pm)
            raised = False
            try:
                for t in range(1, 6):
                    st_early.step(frames[:, t])
            except RuntimeError as e:
                raised = "steady state" in str(e)
            assert raised, "premature CUDA-graph capture was not rejected"
            st_g = p7.Phase7OnlineStreamer(m, p7.Phase7StreamConfig(k_mem=K, cuda_graph=True))
            st_g.reset(frames[:, 0], pm)
            for t in range(1, st_g.graph_warmup_ticks + 2):
                st_g.step(frames[:, t])
            assert st_g.graph_active
            raised = False
            try:
                st_g.step(frames[:, 20].cpu())
            except RuntimeError as e:
                raised = "after CUDA-graph capture" in str(e)
            assert raised, "eager tick after capture was not rejected"
        res["graph_guards"] = "premature-capture + eager-after-capture rejected"
    print(f"  [gpu cuda-graph] replay vs eager fp32={res['graph_vs_eager_fp32']:.1e} bf16={res['graph_vs_eager_bf16']:.1e} | "
          f"0 syncs on replays | CUDA mem drift 0 B over {T - K - 9} graph ticks | causality past diff {past:.1f}")
    return res


def test_gpu_cuda_graph_1024_frame_qm_norm_bounded_zero_drift() -> dict[str, Any]:
    """G10: 1,024-frame CUDA-graphed BF16 stream with the convex QM carry: per-element norm envelope holds at every
    tick, 0 non-finite, 0 B CUDA-memory drift, and the first 140 ticks are bit-exact vs eager streaming."""
    dev = torch.device("cuda")
    torch.manual_seed(401)
    T, K = 1024, 6
    m = _gpu_mini(411, mf=True, ic2=True, qm=True)
    r = m.qm_refiner
    assert r.carry_mode == "convex"
    frames = torch.rand(1, T, 3, 64, 64, device=dev)
    pm = H._make_prompt_mask(1, 64, 64, seed=402).to(dev)
    w_env = (r.d_q ** 0.5) * r.state_norm_new.weight.detach().float().abs().view(1, 1, -1)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        cfg = p7.Phase7StreamConfig(k_mem=K, kv_policy="two_timescale", cuda_graph=True)
        st = p7.Phase7OnlineStreamer(m, cfg)
        st.reset(frames[:, 0], pm)
        q0 = st._state.qm_state.detach().float().clone()          # seeded + 1 carry step at t = 0
        env = torch.maximum(q0.abs(), w_env)
        viol = torch.zeros((), device=dev)
        nonfin = torch.zeros((), device=dev)
        norms = torch.zeros(T, device=dev)
        mem: list[int] = []
        for t in range(1, T):
            o = st.step(frames[:, t], frame_idx=t)
            q = st._state.qm_state.float()
            viol = torch.maximum(viol, (q.abs() - env * 1.01 - 1e-2).clamp_min(0.0).max())
            nonfin = nonfin + (~torch.isfinite(q)).sum() + (~torch.isfinite(o["mask_logits"])).sum()
            norms[t] = q.norm(dim=-1).max()
            if t > K + 8:
                mem.append(torch.cuda.memory_allocated())
            del o
        torch.cuda.synchronize()
        assert st.graph_active
        n140 = 140
        ref, _, _ = _stream_collect(m, p7.Phase7StreamConfig(k_mem=K, kv_policy="two_timescale"), frames[:, :n140], pm)
        gph, _, _ = _stream_collect(m, cfg, frames[:, :n140], pm)
    d = max(_mad(ref[k], gph[k]) for k in ref)
    assert float(nonfin) == 0.0, "non-finite QM state / logits in the 1,024-frame stream"
    assert float(viol) == 0.0, f"convex carry left its per-element envelope by {float(viol)}"
    assert max(mem) == min(mem), f"CUDA memory drift {min(mem)}..{max(mem)} over 1,024 graph ticks"
    assert d == 0.0, f"bf16 graph replay not bit-exact vs eager over {n140} ticks: {d}"
    nr = norms[1:].float()
    out = {"ticks": T, "qm_state_norm_max": float(nr.max()), "qm_state_norm_min": float(nr.min()),
           "qm_state_norm_last256_ratio": float(nr[-256:].max() / nr[-256:].min()), "cuda_mem_drift": 0,
           "graph_vs_eager_bf16_140": d}
    print(f"  [gpu 1024-frame QM convex carry] |q| in [{out['qm_state_norm_min']:.3f}, {out['qm_state_norm_max']:.3f}] "
          f"(last-256 ratio {out['qm_state_norm_last256_ratio']:.3f}) | envelope violations 0 | 0 non-finite | "
          f"CUDA mem drift 0 B | graph==eager bf16 (140 ticks)")
    return out


def test_gpu_distill_harness_unknown_void_isolation() -> dict[str, Any]:
    """G10: harness with ignore / valid-frame masks: all-void lane + void frames + void prompt pixels -> finite,
    zero-sync, the void lane's QM coarse logits get 0 grad from the GT term, and masks absent == original step."""
    dev = torch.device("cuda")
    torch.manual_seed(91)
    B, T = 2, 4
    teacher = H._build_mini_corrgdn2(img_size=64, t_len=T, d_model=96, d_ff=192, use_mf_bank=False, seed=291)
    H._activate_zero_init_weights(teacher, activate_mf_occ=False, activate_ic2=True, seed=291)
    teacher = teacher.to(dev)
    student = _mini_distill_student(T, seed=292).to(dev)
    from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import (
        make_walnut_h4k4_qm_k2_config,
        patch_walnut_h4k4_query_mask_k2,
    )

    patch_walnut_h4k4_query_mask_k2(student, make_walnut_h4k4_qm_k2_config(), iter1_aux=True, strict_pattern=False)
    with p7.tf32_enabled():
        harness = p7.build_phase7_distill_harness(student, teacher, device=dev, ddp=True, compile_student=False,
                                                  compile_teacher=False, fast_teacher=False, compile_qm=True)
        frames = torch.rand(B, T, 3, 64, 64, device=dev)
        pm = H._make_prompt_mask(B, 64, 64, seed=93).to(dev)
        tgt = (torch.rand(B, T, 1, 64, 64, device=dev) > 0.6).float()
        ign = torch.zeros(B, T, 64, 64, device=dev)
        ign[1] = 1.0                                   # lane 1: unknown_void (all pixels / frames)
        ign[0, :, :8, :8] = 1.0                        # lane 0: partial-void pixels incl. the prompt frame
        vf = torch.ones(B, T, device=dev)
        vf[1] = 0.0
        vf[0, 3] = 0.0                                 # lane 0: one void frame
        tgt_v = tgt.clone()
        tgt_v[1] = float("nan")                        # garbage labels in the void lane must not leak
        # 3 warm steps: DDP rebuilds its buckets once (a one-time host sync) before the zero-sync gate, as above
        logs = [harness.step(frames, pm, tgt_v, ignore_pixel_mask=ign, valid_frame_mask=vf) for _ in range(3)]
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            logs.append(harness.forward_backward(frames, pm, tgt_v, ignore_pixel_mask=ign, valid_frame_mask=vf))
        finally:
            torch.cuda.set_sync_debug_mode("default")
        harness.clip_and_step()
        logs.append(harness.step(frames, pm, tgt))      # masks absent: original path still works
        torch.cuda.synchronize()
    vals = torch.stack([torch.stack([l["loss"], l["loss_gt"]]) for l in logs]).tolist()
    assert all(all(v == v and abs(v) < 1e4 for v in row) for row in vals), vals
    assert all(float(l["clip_scale"]) > 0.0 for l in logs), "non-finite grads guarded (void leak)"
    assert all(bool(torch.isfinite(l["kd_terms"]).all()) for l in logs)
    print(f"  [gpu distill unknown_void] all-void lane + void frame + void prompt px: finite, 0 syncs, "
          f"clip_scale>0 | losses={[round(r[0], 4) for r in vals]}")
    return {"losses": [r[0] for r in vals]}


def test_gpu_graphed_teacher_exact() -> dict[str, float]:
    """`_Phase7GraphedTeacher` replay == eager teacher (bit-exact) incl. the re-fired decoder feature tap."""
    dev = torch.device("cuda")
    torch.manual_seed(401)
    B, T = 2, 4
    tm = H._build_mini_corrgdn2(img_size=64, t_len=T, d_model=96, d_ff=192, use_mf_bank=False, seed=402)
    H._activate_zero_init_weights(tm, activate_mf_occ=False, activate_ic2=True, seed=402)
    tm = tm.to(dev).eval()
    fa = torch.rand(B, T, 3, 64, 64, device=dev)
    fb = torch.rand(B, T, 3, 64, 64, device=dev)
    pm = H._make_prompt_mask(B, 64, 64, seed=403).to(dev)
    eager = p7.Phase7FrozenTeacher(copy.deepcopy(tm))
    graphed = p7.Phase7FrozenTeacher(p7._Phase7GraphedTeacher(tm))
    worst = 0.0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        held = None
        for fr in (fa, fb, fa):
            e = eager(fr, pm)
            g = graphed(fr, pm)
            worst = max(worst, *(_mad(e[k], g[k]) for k in e))
            if held is None:
                held = {k: v.clone() for k, v in g.items()}
                g0 = g
        assert max(_mad(held[k], g0[k]) for k in held) == 0.0, "held graph outputs overwritten by later replays"
    assert worst == 0.0, f"graphed teacher not bit-exact vs eager: {worst}"
    assert len(graphed.teacher._graphs) == 1
    print(f"  [gpu graphed teacher] replay vs eager (mask/occ/s4/feat) max diff = {worst:.1e} over A,B,A | outputs not aliased")
    return {"graphed_teacher_diff": worst}


def run_gpu() -> dict[str, Any]:
    res: dict[str, Any] = {}
    only = os.environ.get("G6_GPU_ONLY", "")
    fns = (test_gpu_nvsubq_layer_parity, test_gpu_zero_sync_stream_and_nvsubq, test_gpu_compile_qm_parity_zero_sync,
           test_gpu_cuda_graph_parity_causality_o1, test_gpu_graphed_teacher_exact, test_gpu_distill_harness_ddp_compile,
           test_gpu_cuda_graph_1024_frame_qm_norm_bounded_zero_drift, test_gpu_distill_harness_unknown_void_isolation)
    for fn in fns:
        if only and only not in fn.__name__:
            continue
        t0 = time.time()
        print(f"[gpu] {fn.__name__} ...", flush=True)
        res[fn.__name__] = fn()
        print(f"[gpu] {fn.__name__} PASS ({time.time() - t0:.1f}s)", flush=True)
    return res


# =============================================================================
# Spill / divergent-barrier audit of the inductor KD-region Triton kernels
# =============================================================================

def _compile_kd_region_once() -> None:
    """Compile + run fwd/bwd of the fullgraph KD region at the REAL 512^2 / T=8 / D_t=2048 distill shapes, then dump
    the PTX of the autotuner-SELECTED launcher of every inductor Triton kernel into `$G6_SELECTED_PTX_DIR`."""
    import torch._inductor.config as icfg
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    icfg.use_static_cuda_launcher = False   # keep `launcher.bin.asm` available (launch mechanism only, same kernels)
    icfg.triton.store_cubin = True          # `TritonCompileResult.make_launcher` attaches `launcher.bin` only then
    dev = torch.device("cuda")
    B, T, S, Hp, D = 2, 8, 512, 32, 2048
    bf = torch.bfloat16
    args = (
        torch.randn(B, T, 1, S, S, device=dev, dtype=bf, requires_grad=True), torch.randn(B, T, 1, S, S, device=dev, dtype=bf),
        torch.randn(B, T, 1, device=dev, dtype=bf, requires_grad=True), torch.randn(B, T, 1, device=dev, dtype=bf),
        torch.randn(B, T, 1, S // 4, S // 4, device=dev, dtype=bf, requires_grad=True),
        torch.randn(B, T, 1, S // 4, S // 4, device=dev, dtype=bf),
        torch.randn(B, T, Hp, Hp, D, device=dev, dtype=bf, requires_grad=True), torch.randn(B, T, Hp, Hp, D, device=dev, dtype=bf),
        torch.tensor([0.5, 0.1, 0.1, 0.25, 0.5], device=dev),
    )
    fn = torch.compile(p7.phase7_kd_terms, fullgraph=True, dynamic=False)
    for _ in range(2):
        s, _ = fn(*args)
        s.backward()
    # G10: unknown_void-masked KD region + the isolated QM aux loss region (no masks = production default, and with
    # ignore / valid-frame masks), all at the real 8-frame 512^2 shapes -> gated with the KD kernels below
    fv = torch.ones(B, T, device=dev)
    fv[1, 5:] = 0.0
    fn_m = torch.compile(p7.phase7_kd_terms_masked, fullgraph=True, dynamic=False)
    for _ in range(2):
        s, _ = fn_m(*args, fv)
        s.backward()
    from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import compute_qm_mask_loss_isolated

    lg_q = torch.randn(B, T, 1, Hp, Hp, device=dev, requires_grad=True)
    tg_q = (torch.rand(B, T, 1, S, S, device=dev) > 0.6).float()
    ign_q = (torch.rand(B, T, S, S, device=dev) > 0.95).float()
    for kw in ({}, {"ignore_pixel_mask": ign_q, "valid_frame_mask": fv}):
        for _ in range(2):
            compute_qm_mask_loss_isolated(lg_q, tg_q, **kw).backward()
    torch.cuda.synchronize()
    kd_mod_ids = {id(m) for m in list(PyCodeCache.modules) + list(getattr(PyCodeCache, "modules_no_attr", {}).values())}
    # G7: the student's QM K=2 refiner region compiled by `build_phase7_distill_harness(compile_qm=True)`
    # (real 128M D=1024, 8x8 clips, 32x32 tokens, iter-1 aux on, train mode)
    from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import (
        G3QueryMaskRefinerLoop,
        make_walnut_h4k4_qm_k2_config,
    )

    ref = G3QueryMaskRefinerLoop(1024, make_walnut_h4k4_qm_k2_config(), device=dev).train()
    ref.carry_mode = "convex"  # G10 production carry (patch default)
    with torch.no_grad():
        for _n, prm in ref.named_parameters():
            if bool((prm == 0).all()):
                prm.normal_(0.0, 0.02)
    from gb300_speedup_lab.walnut_h4k4_lab.alf_and_query_mask_dropin import QM_INDUCTOR_OPTIONS

    # exactly the production policy of `compile_walnut_h4k4_g3_regions` (default mode + QM_INDUCTOR_OPTIONS)
    ref.compile(dynamic=False, fullgraph=True, options=dict(QM_INDUCTOR_OPTIONS))
    x_top = torch.randn(B, T, Hp, Hp, 1024, device=dev, dtype=bf, requires_grad=True)
    pm_q = (torch.rand(B, 1, S, S, device=dev) > 0.7).float()
    pm_q[:, :, :16, :16] = float("nan")  # G10 void prompt pixels (qm_prompt_ignore path) through the seeding
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r = ref(x_top, pm_q, online_state=None, loop_k=None, return_iter1=True)
            lq = r[0].float().square().mean() + r[1].float().square().mean() + r[3].float().square().mean()
        lq.backward()
    torch.cuda.synchronize()
    root_dir = Path(os.environ["G6_SELECTED_PTX_DIR"])
    mods = list(PyCodeCache.modules) + list(getattr(PyCodeCache, "modules_no_attr", {}).values())
    n = 0
    for mod in mods:
        for name, v in vars(mod).items():
            if isinstance(v, CachingAutotuner):
                for li, lch in enumerate(v.launchers):
                    ptx = getattr(getattr(lch, "bin", None), "asm", {}).get("ptx")
                    assert ptx, f"no PTX for selected launcher of {name}"
                    out_dir = root_dir / ("kd" if id(mod) in kd_mod_ids else "qm")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f"m{mods.index(mod)}_{name}__sel{li}.ptx").write_text(ptx if isinstance(ptx, str) else ptx.decode())
                    n += 1
    assert n > 0, "no inductor Triton kernels found for the KD region"
    print(f"[spills_inner] dumped {n} selected launcher PTX into {root_dir}/{{kd,qm}}")


def run_spills() -> dict[str, Any]:
    """Fresh per-run TRITON/INDUCTOR cache dirs (child process) -> audit EXACTLY the KD-region kernels."""
    import glob
    import re

    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    root = CACHE_DIR / f"spills_{os.getpid()}_{int(time.time())}"
    tdir, idir = root / "triton", root / "inductor"
    tdir.mkdir(parents=True, exist_ok=False)
    idir.mkdir(parents=True, exist_ok=False)
    sel = root / "selected_ptx"
    env = dict(os.environ, TRITON_CACHE_DIR=str(tdir), TORCHINDUCTOR_CACHE_DIR=str(idir), G6_SELECTED_PTX_DIR=str(sel))
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mode", "spills_inner"], env=env, check=True, timeout=900)
    n_all = len(glob.glob(os.path.join(str(tdir), "**", "*.ptx"), recursive=True))
    ptxs = sorted(glob.glob(os.path.join(str(sel), "kd", "*.ptx")))
    qm_ptxs = sorted(glob.glob(os.path.join(str(sel), "qm", "*.ptx")))
    assert ptxs and qm_ptxs, f"no selected PTX dumped into {sel}"
    # QM refiner region = upstream G3 module (`compile_walnut_h4k4_g3_regions`): REPORT-ONLY audit
    qm_rows = []
    for ptx in qm_ptxs:
        txt = Path(ptx).read_text()
        st = {tag: ptxas_stats(ptx, flag_sets=(flags,), arch="sm_103a", tmp_dir=str(root))
              for tag, flags in (("O3", ("-O3",)), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2")))}
        w = max(max(v[1:]) for v in st.values())
        if w or scan(txt):
            qm_rows.append({"ptx": os.path.basename(ptx), "worst_bytes": w, "divergent_barriers": len(scan(txt)),
                            "ptxas": {k: list(v) for k, v in st.items()}})
    rows = []
    worst = 0
    for ptx in ptxs:
        txt = Path(ptx).read_text()
        m = re.search(r"\.target\s+(sm_\w+)", txt)
        arch = m.group(1) if m else "sm_103a"
        stats = {}
        for tag, flags in (("O3", ("-O3",)), ("O3_lineinfo", ("-O3", "-lineinfo")), ("RA2_lineinfo", ("-O3", "-lineinfo", "--regAllocOptLevel=2"))):
            regs, stack, sp_st, sp_ld = ptxas_stats(ptx, flag_sets=(flags,), arch=arch, tmp_dir=str(root))
            stats[tag] = {"regs": regs, "stack": stack, "spill_st": sp_st, "spill_ld": sp_ld}
            worst = max(worst, stack, sp_st, sp_ld)
        bars = scan(txt)
        rows.append({"ptx": os.path.basename(ptx), "arch": arch, "divergent_barriers": len(bars), "ptxas": stats})
        assert not bars, (ptx, bars)
    assert worst == 0, f"spills/stack: {worst} B"
    assert not qm_rows, f"QM-region kernels with stack/spill or divergent barriers: {qm_rows}"  # G10: gated
    print(f"  [spills] QM-region (G3 refiner, convex carry, QM_INDUCTOR_OPTIONS; gated): {len(qm_ptxs)} selected kernels, "
          f"{len(qm_rows)} with stack/spill or barriers: {[(r['ptx'][:60], r['worst_bytes']) for r in qm_rows]}")
    print(f"  [spills] {len(ptxs)} autotuner-selected inductor KD-region (real 512^2/T=8/D_t=2048 shapes, fresh "
          f"cache {root.name}; {n_all} PTX incl. rejected autotune candidates) x 3 ptxas flag sets: 0/0/0 B stack/spill, "
          f"0 divergent barriers")
    return {"kernels_selected": len(ptxs), "ptx_in_cache_incl_autotune_candidates": n_all, "worst_bytes": worst, "rows": rows,
            "qm_region_report_only": {"kernels_selected": len(qm_ptxs), "spilling_or_barrier": qm_rows}}


# =============================================================================
# Benchmarks
# =============================================================================


def bench_stream(a: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(0)
    S = int(a.img)
    with p7.tf32_enabled():
        model = p7.build_phase7_student_128m(dev, img_size=S, t_len=8, with_qm=True).eval()
        # Activate the zero-init QM residual gates so the refiner path is real work (not folded away)
        with torch.no_grad():
            for _n, p in model.qm_refiner.named_parameters():
                if bool((p == 0).all()):
                    p.normal_(0.0, 0.02)
        n_params = sum(p.numel() for p in model.parameters())
        g = torch.Generator(device=dev).manual_seed(1)
        T = int(a.frames)
        frames = torch.rand(1, T, 3, S, S, device=dev, generator=g)
        pm = torch.zeros(1, 1, S, S, device=dev)
        pm[:, :, S // 4 : S // 2, S // 4 : S // 2] = 1.0
        arms = [
            ("two_timescale+qm+cached_kf", dict(kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True)),
            ("two_timescale+qm(compiled)+cached_kf", dict(kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True, compile_qm=True)),
            ("two_timescale+qm+torch_fft", dict(kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=False)),
            ("two_timescale+cached_kf(no_qm)", dict(kv_policy="two_timescale", use_qm=False, use_nvsubq_fft=True)),
            ("fifo+qm+cached_kf", dict(kv_policy="fifo", use_qm=True, use_nvsubq_fft=True)),
            ("base_StatefulVOSStreamer(fifo,no_qm)", None),
            ("graph:two_timescale+qm+cached_kf", dict(kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=True, cuda_graph=True)),
            ("graph:two_timescale+qm+torch_fft", dict(kv_policy="two_timescale", use_qm=True, use_nvsubq_fft=False, cuda_graph=True)),
            ("graph:two_timescale+cached_kf(no_qm)", dict(kv_policy="two_timescale", use_qm=False, use_nvsubq_fft=True, cuda_graph=True)),
            ("graph:fifo+qm+cached_kf", dict(kv_policy="fifo", use_qm=True, use_nvsubq_fft=True, cuda_graph=True)),
        ]
        if a.arms:
            keep = [x.strip() for x in a.arms.split(",") if x.strip()]
            arms = [(n, kw) for n, kw in arms if any(k == n or (k.endswith("*") and n.startswith(k[:-1])) for k in keep)]
        sinks: dict[str, torch.Tensor] = {}
        res: dict[str, Any] = {"img": S, "frames": T, "k_mem": int(a.k_mem), "params_total": int(n_params), "arms": {}}
        for name, kw in arms:
            torch.cuda.empty_cache()
            if kw is None:
                st = StatefulVOSStreamer(model, StatefulStreamConfig(k_mem=int(a.k_mem), eviction_policy="fifo"))
            else:
                st = p7.Phase7OnlineStreamer(model, p7.Phase7StreamConfig(k_mem=int(a.k_mem), **kw))
            times, mem = [], []
            sink = torch.zeros(T, 1, S, S, device=dev)
            warm_g = st.graph_warmup_ticks if isinstance(st, p7.Phase7OnlineStreamer) else 0
            torch.cuda.reset_peak_memory_stats(dev)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for rep in range(2):  # rep 0 = warm (lazy inits / ext load), rep 1 timed
                    st.reset(frames[:, 0], pm)
                    torch.cuda.synchronize()
                    for t in range(1, T):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        o = st.step(frames[:, t], frame_idx=t)
                        e1.record()
                        if rep == 1:
                            sink[t].copy_(o["mask_logits"][0, 0])
                            times.append((e0, e1))
                            mem.append(torch.cuda.memory_allocated(dev))
                        del o
                    torch.cuda.synchronize()
                # wall-clock throughput (host pacing included, no per-step sync)
                st.reset(frames[:, 0], pm)
                t_w = max(12, warm_g + 2)                 # exclude warm-up / capture ticks from the wall clock
                for t in range(1, t_w):
                    st.step(frames[:, t], frame_idx=t)
                torch.cuda.synchronize()
                w0 = time.perf_counter()
                for t in range(t_w, T):
                    st.step(frames[:, t], frame_idx=t)
                torch.cuda.synchronize()
                wall = (time.perf_counter() - w0) * 1e3 / (T - t_w)
            skip = max(10, warm_g + 1)
            ms = sorted(e0.elapsed_time(e1) for e0, e1 in times[skip:])
            steady = mem[skip:]
            sinks[name] = sink
            sb = st.state_breakdown()
            row = {
                "ms_per_frame_median_gpu": round(ms[len(ms) // 2], 3),
                "ms_per_frame_p90_gpu": round(ms[int(0.9 * (len(ms) - 1))], 3),
                "ms_per_frame_wall": round(wall, 3),
                "fps_wall": round(1000.0 / wall, 1),
                "steady_vram_alloc_mib_min": round(min(steady) / 2**20, 2),
                "steady_vram_alloc_mib_max": round(max(steady) / 2**20, 2),
                "steady_vram_drift_bytes": int(max(steady) - min(steady)),
                "peak_vram_mib": round(torch.cuda.max_memory_allocated(dev) / 2**20, 1),
                "state_bytes": int(sb["total_bytes"]),
                "state_breakdown": {k: int(v) for k, v in sb.items()},
                "cuda_graph": bool(isinstance(st, p7.Phase7OnlineStreamer) and st.graph_active),
            }
            eager_twin = name[len("graph:"):] if name.startswith("graph:") else None
            if eager_twin is not None and eager_twin in sinks:
                row["max_abs_diff_vs_eager_twin_bf16"] = float((sinks[name] - sinks[eager_twin]).abs().max().item())
            res["arms"][name] = row
            print(f"  [{name:40s}] {row['ms_per_frame_median_gpu']:.2f} ms/frame (gpu med) | wall {row['ms_per_frame_wall']:.2f} ms "
                  f"({row['fps_wall']} FPS) | steady VRAM {row['steady_vram_alloc_mib_max']:.1f} MiB drift {row['steady_vram_drift_bytes']} B "
                  f"| state {row['state_bytes'] / 2**20:.2f} MiB | diff_vs_eager {row.get('max_abs_diff_vs_eager_twin_bf16', '-')}", flush=True)
            del st
    return res


def bench_distill(a: argparse.Namespace) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(0)
    torch._dynamo.config.cache_size_limit = max(16, torch._dynamo.config.cache_size_limit)
    B, T, S = int(a.mbs), 8, int(a.img)
    with p7.tf32_enabled():
        t0 = time.time()
        teacher = p7.build_phase7_teacher_400m_h4k4(dev, img_size=S, t_len=T)
        student = p7.build_phase7_student_128m(dev, img_size=S, t_len=T, with_qm=True, sm103_stack=a.student_stack)
        n_t = sum(p.numel() for p in teacher.parameters())
        n_s = sum(p.numel() for p in student.parameters())
        harness = p7.build_phase7_distill_harness(
            student, teacher, device=dev, ddp=True, compile_student=True, compile_teacher=bool(a.compile_teacher),
            fast_teacher=bool(a.fast_teacher), teacher_fp8=bool(a.teacher_fp8), compile_qm=bool(a.compile_qm),
        )
        print(f"[{time.strftime('%H:%M:%S')}] built teacher {n_t / 1e6:.1f}M + student {n_s / 1e6:.1f}M in {time.time() - t0:.0f}s", flush=True)
        g = torch.Generator(device=dev).manual_seed(123)
        frames = torch.rand(B, T, 3, S, S, device=dev, generator=g)
        pm = (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float()
        tgt = (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float()
        probe = [p for p in student.parameters()][:: 7]
        probe0 = [p.detach().clone() for p in probe]
        for i in range(int(a.warmup)):
            harness.step(frames, pm, tgt)
        torch.cuda.synchronize()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(int(a.steps))]
        logs = []
        w0 = time.perf_counter()
        for (e0, e1) in ev:
            e0.record()
            logs.append(harness.step(frames, pm, tgt))
            e1.record()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - w0) * 1e3 / len(ev)
        ms = [e0.elapsed_time(e1) for e0, e1 in ev]
        msd = sorted(ms)
        # teacher-only forward cost (frozen 400M, no_grad, compiled regions) for the step breakdown
        tev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(4)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for (e0, e1) in tev:
                e0.record()
                harness.teacher(frames, pm)
                e1.record()
        torch.cuda.synchronize()
        teacher_ms = sorted(e0.elapsed_time(e1) for e0, e1 in tev)[len(tev) // 2]
        clip_scales = torch.stack([l["clip_scale"] for l in logs]).tolist()
        moved = sum(int(not torch.equal(a0, p)) for a0, p in zip(probe0, probe))
        harness.forward_backward(frames, pm, tgt)
        # sync audit (report) AFTER timing (an aborted call can leave optimizer/DDP state half-updated):
        opt_sites = _first_sync_site(harness.clip_and_step)
        fb_sites = _first_sync_site(lambda: harness.forward_backward(frames, pm, tgt))
    assert all(c > 0.0 for c in clip_scales), f"zclip guarded non-finite grads: {clip_scales}"
    assert moved > 0.5 * len(probe), f"only {moved}/{len(probe)} probed student params moved"
    losses = torch.stack([l["loss"] for l in logs]).tolist()
    res = {
        "clip_scale_min": round(min(clip_scales), 5), "probed_params_moved": f"{moved}/{len(probe)}",
        "first_sync_forward_backward_zclip": fb_sites, "first_sync_upstream_optimizer_step": opt_sites,
        "mbs": B, "T": T, "img": S, "teacher_params": int(n_t), "student_params": int(n_s),
        "compile_teacher": bool(a.compile_teacher), "student_stack": a.student_stack,
        "fast_teacher": bool(a.fast_teacher), "teacher_fp8": bool(a.teacher_fp8), "compile_qm": bool(a.compile_qm), "steps_timed": len(ms), "warmup": int(a.warmup),
        "ms_per_step_median": round(msd[len(msd) // 2], 2), "ms_per_step_mean": round(sum(ms) / len(ms), 2),
        "ms_per_step_min": round(msd[0], 2), "ms_per_step_wall": round(wall, 2),
        "ms_per_step_all": [round(x, 1) for x in ms],
        "teacher_fwd_ms_median": round(teacher_ms, 2),
        "student_fwd_bwd_loss_opt_ms_est": round(msd[len(msd) // 2] - teacher_ms, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2),
        "loss_first": round(losses[0], 5), "loss_last": round(losses[-1], 5),
        "kd_terms_last": [round(x, 5) for x in logs[-1]["kd_terms"].tolist()],
    }
    print(json.dumps(res), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cpu", "gpu", "spills", "spills_inner", "bench_stream", "bench_distill"), required=True)
    ap.add_argument("--img", type=int, default=512)
    ap.add_argument("--frames", type=int, default=121)
    ap.add_argument("--k-mem", type=int, default=8)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--compile-teacher", type=int, default=1)
    ap.add_argument("--arms", type=str, default="")
    ap.add_argument("--fast-teacher", type=int, default=1)
    ap.add_argument("--teacher-fp8", type=int, default=0)
    ap.add_argument("--compile-qm", type=int, default=1)
    ap.add_argument("--student-stack", type=str, default="none", choices=("none", "bf16", "mxfp8", "nvfp4"))
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--key", type=str, default="")
    a = ap.parse_args()
    if a.mode == "cpu":
        res = run_cpu()
    elif a.mode == "gpu":
        res = run_gpu()
    elif a.mode == "spills":
        res = run_spills()
    elif a.mode == "spills_inner":
        _compile_kd_region_once()
        return
    elif a.mode == "bench_stream":
        res = bench_stream(a)
    else:
        res = bench_distill(a)
    if a.out:
        out = Path(a.out)
        blob: dict[str, Any] = json.loads(out.read_text()) if out.exists() else {}
        blob[a.key or a.mode] = {"result": res, "gpu": (torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"),
                                 "time": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__}
        out.write_text(json.dumps(blob, indent=2, default=str))
    print(f"[{a.mode}] ALL PASS")


if __name__ == "__main__":
    main()
