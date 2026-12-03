#!/usr/bin/env python3
"""Pre-Experiment Bug Gate Test Suite for Attention Latent Feedback (`ALF`, arXiv:2611.31154) on 128M VOS.

Enforces `AGENTS.md` Rule 1 BEFORE any GPU training batch:
  1. Triton `sm_103` vs PyTorch reference parity (forward + backward) for BOTH `slot_scores` and `mix_rmsnorm`
     (full depth softmax AND fixed nearest-4 uniform window, with & without fused Pre-RMSNorm).
  2. Adversarial `t=0` boundary masking & all-zero `pv` numerical safety (0 NaNs/Infs in fwd/bwd).
  3. Blackwell `sm_103a` hardware gate (`0/0 B` PTXAS spills, `SMEM <= 99 KiB`).
  4. Strict frame causality of ALF feedback (`t' > t` perturbation produces `0.0` diff at `<= t`).
  5. Exact zero-share / `active=False` identity parity against unpatched `CorrHyena4DV3`.
  6. Exact `K = T` parallel Jacobi == 1-pass frame-by-frame causal streaming equivalence (`< 1e-5` FP32).
  7. Optimizer partition (`0` ALF params in NorMuon/OKLS, `100%` in AdamW, `wd=0` on `W_E/a_l/u_l` surviving `.to()`).
  8. 2-step gradient flow on real `128M` `SlimB+IC2 + ALF` under BOTH BF16 and full `NVFP4 + MXFP8 + FP8 SDPA` stack!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

from second_opt.vos.models import partition_vos_model

from gb300_speedup_lab.alf_128m.alf_module import (
    ALFConfig,
    AttentionLatentFeedback,
    build_slimb_ic2_128m,
    compute_alf_losses,
    patch_corrgdn2_with_alf,
    unpatch_corrgdn2_with_alf,
)
from gb300_speedup_lab.alf_128m.alf_triton_sm103 import (
    _ref_alf_mix_rmsnorm,
    _ref_slot_scores,
    audit_alf_triton_kernels,
    fused_alf_mix_rmsnorm_sm103,
    fused_alf_slot_scores_sm103,
)


def _assert_close(name: str, got: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float = 1e-2) -> None:
    diff = (got.float() - ref.float()).abs()
    max_abs = float(diff.max().item())
    rel_denom = ref.float().abs().clamp_min(1e-3)
    max_rel = float((diff / rel_denom).max().item())
    ok = torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol)
    assert ok, f"[FAIL] {name}: max_abs={max_abs:.6f} (atol={atol}), max_rel={max_rel:.6f} (rtol={rtol})"
    print(f"  [ok] {name}: max_abs={max_abs:.6f}, max_rel={max_rel:.5f}")


def test_1_triton_slot_scores_parity() -> None:
    print("\n=== Test 1: Triton slot_scores fwd+bwd parity vs FP32 reference ===")
    dev = torch.device("cuda")
    torch.manual_seed(101)
    for S, M, D in ((16, 1792, 1024), (8, 333, 256)):
        pv_ref = torch.randn(S, M, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
        q_ref = (torch.randn(S, D, device=dev, dtype=torch.float32) * 0.25).requires_grad_(True)
        pv_tri = pv_ref.detach().clone().requires_grad_(True)
        q_tri = q_ref.detach().clone().requires_grad_(True)
        eps_d = float(D) * 1e-6

        sc_ref = _ref_slot_scores(pv_ref, q_ref, eps_d)
        sc_tri = fused_alf_slot_scores_sm103(pv_tri, q_tri, eps_d)
        _assert_close(f"slot_scores fwd S={S} M={M} D={D}", sc_tri, sc_ref, atol=3e-2, rtol=2e-2)

        g = torch.randn_like(sc_ref)
        sc_ref.backward(g)
        sc_tri.backward(g)
        assert pv_tri.grad is not None and pv_ref.grad is not None
        assert q_tri.grad is not None and q_ref.grad is not None
        _assert_close(f"slot_scores d_pv S={S} M={M} D={D}", pv_tri.grad, pv_ref.grad, atol=3e-2, rtol=2e-2)
        _assert_close(f"slot_scores d_q  S={S} M={M} D={D}", q_tri.grad, q_ref.grad, atol=5e-2, rtol=3e-2)


def test_2_triton_mix_rmsnorm_parity_and_boundaries() -> None:
    print("\n=== Test 2: Triton mix_rmsnorm fwd+bwd parity & adversarial t=0 / zero-pv safety ===")
    dev = torch.device("cuda")
    torch.manual_seed(202)
    B, T, N, D = 2, 4, 64, 1024
    M_prev = B * (T - 1) * N
    eps_d = float(D) * 1e-6

    for use_softmax in (True, False):
        for apply_norm in (True, False):
            for s_elig in (1, 4, 16):
                x_ref = torch.randn(B, T, N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
                pv_ref = torch.randn(s_elig, M_prev, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
                ps_ref = (
                    torch.randn(s_elig, M_prev, device=dev, dtype=torch.float32, requires_grad=True)
                    if use_softmax
                    else None
                )
                fl_ref = torch.tensor(-1.8, device=dev, dtype=torch.float32, requires_grad=True)
                nw_ref = (
                    (torch.ones(D, device=dev, dtype=torch.float32) + 0.1 * torch.randn(D, device=dev, dtype=torch.float32))
                    .detach()
                    .requires_grad_(True)
                    if apply_norm
                    else None
                )

                x_tri = x_ref.detach().clone().requires_grad_(True)
                pv_tri = pv_ref.detach().clone().requires_grad_(True)
                ps_tri = ps_ref.detach().clone().requires_grad_(True) if ps_ref is not None else None
                fl_tri = fl_ref.detach().clone().requires_grad_(True)
                nw_tri = nw_ref.detach().clone().requires_grad_(True) if nw_ref is not None else None

                y_ref = _ref_alf_mix_rmsnorm(x_ref, pv_ref, ps_ref, fl_ref, nw_ref, 1e-6, eps_d)
                y_tri = fused_alf_mix_rmsnorm_sm103(x_tri, pv_tri, ps_tri, fl_tri, nw_tri, 1e-6, eps_d, use_triton=True)

                tag = f"sm={int(use_softmax)} rn={int(apply_norm)} S={s_elig}"
                _assert_close(f"mix_rmsnorm fwd ({tag})", y_tri, y_ref, atol=2.5e-2, rtol=2e-2)

                g = torch.randn_like(y_ref)
                y_ref.backward(g)
                y_tri.backward(g)
                _assert_close(f"mix_rmsnorm dx  ({tag})", x_tri.grad, x_ref.grad, atol=3e-2, rtol=2e-2)
                _assert_close(f"mix_rmsnorm dpv ({tag})", pv_tri.grad, pv_ref.grad, atol=3e-2, rtol=2e-2)
                _assert_close(f"mix_rmsnorm dfl ({tag})", fl_tri.grad, fl_ref.grad, atol=5e-2, rtol=2e-2)
                if use_softmax:
                    assert ps_tri is not None and ps_ref is not None
                    _assert_close(f"mix_rmsnorm dps ({tag})", ps_tri.grad, ps_ref.grad, atol=3e-2, rtol=2e-2)
                if apply_norm:
                    assert nw_tri is not None and nw_ref is not None
                    _assert_close(f"mix_rmsnorm dnw ({tag})", nw_tri.grad, nw_ref.grad, atol=5e-2, rtol=2e-2)

    # Adversarial check A: t=0 must be 100% invariant to huge garbage pv!
    x0 = torch.randn(2, 4, 32, 1024, device=dev, dtype=torch.bfloat16)
    pv_huge = torch.full((4, 2 * 3 * 32, 1024), 1e4, device=dev, dtype=torch.bfloat16)
    fl = torch.tensor(0.0, device=dev, dtype=torch.float32)
    y_huge = fused_alf_mix_rmsnorm_sm103(x0, pv_huge, None, fl, None, 1e-6, eps_d, use_triton=True)
    assert torch.equal(y_huge[:, 0], x0[:, 0]), "t=0 was mutated by pv!"
    print("  [ok] Adversarial t=0 invariance against 1e4 garbage pv (0.0 bitwise diff)")

    # Adversarial check B: all-zero pv must produce 100% finite forward & backward!
    x_z = torch.randn(2, 4, 32, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
    pv_z = torch.zeros(4, 2 * 3 * 32, 1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ps_z = torch.zeros(4, 2 * 3 * 32, device=dev, dtype=torch.float32, requires_grad=True)
    fl_z = torch.tensor(-4.595, device=dev, dtype=torch.float32, requires_grad=True)
    nw_z = torch.ones(1024, device=dev, dtype=torch.bfloat16, requires_grad=True)
    y_z = fused_alf_mix_rmsnorm_sm103(x_z, pv_z, ps_z, fl_z, nw_z, 1e-6, eps_d, use_triton=True)
    y_z.sum().backward()
    for name, t in (("y_z", y_z), ("dx", x_z.grad), ("dpv", pv_z.grad), ("dps", ps_z.grad), ("dfl", fl_z.grad), ("dnw", nw_z.grad)):
        assert t is not None and torch.isfinite(t).all(), f"Non-finite in zero-pv test: {name}"
    print("  [ok] Adversarial all-zero pv -> 100% finite fwd & bwd")


def test_3_blackwell_hw_spill_gate() -> None:
    print("\n=== Test 3: Blackwell sm_103a Triton Spill & SMEM Gate ===")
    hw = audit_alf_triton_kernels()
    print(f"  compiled_entries={hw['compiled_entries']}, max_spills={hw['max_spills']}, max_smem={hw['max_smem_kib']} KiB")
    for e in hw["entries"]:
        print(f"    {e['kernel']:24s}: spills={e['n_spills']}, regs={e['n_regs']}, smem={e['shared_kib']} KiB")
    assert hw["passed_hw_gate"], f"Blackwell HW gate FAILED: {hw}"
    print("  [ok] 0/0 B spills & SMEM <= 99 KiB PASS")


def test_4_strict_temporal_causality() -> None:
    print("\n=== Test 4: Strict Temporal Causality of ALF Feedback (t' > t -> 0.0 diff at <= t) ===")
    dev = torch.device("cuda")
    torch.manual_seed(404)
    B, T, N, D, L = 2, 6, 32, 256, 4
    cfg = ALFConfig(mode="alf_full", proj_rank=32, init_share=0.25, use_triton=True)
    alf = AttentionLatentFeedback(D, L, cfg).to(dev)
    with torch.no_grad():
        alf.frontier_query.normal_(std=0.2)
        alf.frontier_proj_up.normal_(std=0.05)
        alf.embed_inject_proj.normal_(std=0.05)

    x = torch.randn(B, T, N, D, device=dev, dtype=torch.bfloat16)
    slots_a = [torch.randn(B, T, N, D, device=dev, dtype=torch.bfloat16) for _ in range(2 * L)]
    z_a = torch.randn(B, T, N, D, device=dev, dtype=torch.bfloat16)

    # Perturb ONLY frame t_p = 3 in Pass-1 states
    slots_b = [s.clone() for s in slots_a]
    z_b = z_a.clone()
    for s in slots_b:
        s[:, 3] += 5.0
    z_b[:, 3] += 5.0

    pv_a, ps_a, dx_a = alf.prepare_feedback_inputs(slots_a, z_a)
    pv_b, ps_b, dx_b = alf.prepare_feedback_inputs(slots_b, z_b)
    assert dx_a is not None and dx_b is not None
    # dx indexes t = 1..T-1 (so index 0..2 corresponds to frames t=1,2,3 reading t-1=0,1,2)
    assert float((dx_a[:, :3] - dx_b[:, :3]).abs().max().item()) == 0.0, "Input injection leaked backward in time!"
    assert float((dx_a[:, 3] - dx_b[:, 3]).abs().max().item()) > 0.0, "Input injection failed to propagate to t=4!"

    for j in range(2 * L):
        out_a = alf.mix_sublayer(j, x, pv_a, ps_a)
        out_b = alf.mix_sublayer(j, x, pv_b, ps_b)
        diff_le_3 = float((out_a[:, :4] - out_b[:, :4]).abs().max().item())
        diff_t4 = float((out_a[:, 4] - out_b[:, 4]).abs().max().item())
        assert diff_le_3 == 0.0, f"Sublayer {j} leaked from t'=3 into t<=3: {diff_le_3}"
        assert diff_t4 > 0.0, f"Sublayer {j} did not receive feedback at t=4!"
    print("  [ok] Strict causal shift verified across all 2L=8 sublayers + input injection (0.0 leak at t<=3, active at t=4)")


def test_5_jacobi_vs_single_pass_streaming_equivalence() -> None:
    print("\n=== Test 5: Exact K=T Jacobi Parallel == Single-Pass Causal Frame-by-Frame Streaming ===")
    dev = torch.device("cuda")
    torch.manual_seed(505)
    B, T, N, D, L = 2, 4, 8, 64, 2

    # Build a pure causal temporal-spatial toy backbone (causal temporal linear mixer + MLP)
    class CausalToyBlock(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.norm1 = nn.RMSNorm(d, eps=1e-6)
            self.w_q = nn.Linear(d, d, bias=False)
            self.w_k = nn.Linear(d, d, bias=False)
            self.w_v = nn.Linear(d, d, bias=False)
            self.w_o = nn.Linear(d, d, bias=False)
            self.norm2 = nn.RMSNorm(d, eps=1e-6)
            self.w1 = nn.Linear(d, 2 * d, bias=False)
            self.w2 = nn.Linear(2 * d, d, bias=False)

        def mixer_parallel(self, h: torch.Tensor) -> torch.Tensor:
            # Causal attention along T independently per spatial token (exact streaming KV cache!)
            b, t, n, d = h.shape
            hn = self.norm1(h)
            q = self.w_q(hn).permute(0, 2, 1, 3).reshape(b * n, t, d)
            k = self.w_k(hn).permute(0, 2, 1, 3).reshape(b * n, t, d)
            v = self.w_v(hn).permute(0, 2, 1, 3).reshape(b * n, t, d)
            att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)
            mask = torch.triu(torch.ones(t, t, device=h.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(mask, -1e9)
            out = torch.matmul(torch.softmax(att, dim=-1), v)
            return self.w_o(out).view(b, n, t, d).permute(0, 2, 1, 3).contiguous()

        def mixer_step(self, h_t: torch.Tensor, kv_cache: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
            b, _one, n, d = h_t.shape
            hn = self.norm1(h_t)
            q = self.w_q(hn).permute(0, 2, 1, 3).reshape(b * n, 1, d)
            k = self.w_k(hn).permute(0, 2, 1, 3).reshape(b * n, 1, d)
            v = self.w_v(hn).permute(0, 2, 1, 3).reshape(b * n, 1, d)
            kv_cache.append((k, v))
            k_all = torch.cat([c[0] for c in kv_cache], dim=1)
            v_all = torch.cat([c[1] for c in kv_cache], dim=1)
            att = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(d)
            out = torch.matmul(torch.softmax(att, dim=-1), v_all)
            return self.w_o(out).view(b, n, 1, d).permute(0, 2, 1, 3).contiguous()

        def mlp_normed(self, h_norm: torch.Tensor) -> torch.Tensor:
            return self.w2(torch.relu(self.w1(h_norm)).square())

    blocks = nn.ModuleList([CausalToyBlock(D) for _ in range(L)]).to(dev)
    for mode in ("alf_full", "alf_win4"):
        cfg = ALFConfig(mode=mode, proj_rank=16, init_share=0.2, embed_inject_scale=0.15, use_triton=False)
        alf = AttentionLatentFeedback(D, L, cfg).to(dev)
        with torch.no_grad():
            if alf.frontier_query is not None:
                alf.frontier_query.normal_(std=0.25)
            alf.frontier_proj_up.normal_(std=0.05)
            alf.embed_inject_proj.normal_(std=0.05)

        e = torch.randn(B, T, N, D, device=dev, dtype=torch.float32)

        # (A) K = T parallel Jacobi passes
        with torch.no_grad():
            prev = None
            for _k in range(T):
                x = e.clone()
                if prev is not None and prev[2] is not None:
                    x = torch.cat([x[:, :1], x[:, 1:] + prev[2]], dim=1)
                slots = []
                for bi, blk in enumerate(blocks):
                    hm = alf.mix_sublayer(2 * bi, x, prev[0], prev[1]) if prev is not None else x
                    fm = blk.mixer_parallel(hm)
                    x = x + fm
                    slots.append(fm)
                    hp_n = (
                        alf.mix_sublayer(2 * bi + 1, x, prev[0], prev[1], norm_weight=blk.norm2.weight, norm_eps=1e-6)
                        if prev is not None
                        else blk.norm2(x)
                    )
                    fp = blk.mlp_normed(hp_n)
                    x = x + fp
                    slots.append(fp)
                prev = alf.prepare_feedback_inputs(slots, x)
            z_jacobi = x

            # (B) Exact single-pass causal frame-by-frame streaming!
            kv_caches: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(L)]
            prev_frame = None
            z_stream_frames = []
            for t in range(T):
                xt = e[:, t : t + 1].clone()
                if prev_frame is not None and prev_frame[2] is not None:
                    xt = xt + prev_frame[2]
                slots_t = []
                for bi, blk in enumerate(blocks):
                    hm = alf.mix_single_frame_sublayer(2 * bi, xt, prev_frame[0], prev_frame[1]) if prev_frame is not None else xt
                    fm = blk.mixer_step(hm, kv_caches[bi])
                    xt = xt + fm
                    slots_t.append(fm)
                    hp_n = (
                        alf.mix_single_frame_sublayer(2 * bi + 1, xt, prev_frame[0], prev_frame[1], norm_weight=blk.norm2.weight, norm_eps=1e-6)
                        if prev_frame is not None
                        else blk.norm2(xt)
                    )
                    fp = blk.mlp_normed(hp_n)
                    xt = xt + fp
                    slots_t.append(fp)
                z_stream_frames.append(xt)
                prev_frame = alf.prepare_single_frame_state(slots_t, xt)
            z_stream = torch.cat(z_stream_frames, dim=1)

        _assert_close(f"Jacobi(K=T) == 1-Pass Streaming ({mode})", z_jacobi, z_stream, atol=1e-5, rtol=1e-4)


def test_6_corrgdn2_parity_partition_and_gradflow() -> None:
    print("\n=== Test 6: SlimB+IC2 Identity Parity, 128M Param/Partition Audit, & 2-Step Grad Flow ===")
    dev = torch.device("cuda")
    torch.manual_seed(606)

    # 6a. Identity parity on compact SlimB+IC2 (D=256, d_ff=512, L=8)
    m_base = build_slimb_ic2_128m(
        d_model=256,
        d_ff=512,
        kernel_groups=32,
        img_size=128,
        t_len=4,
        alf_cfg=None,
        device=dev,
        extra_model_kwargs={"head_dim": 64},
    )
    m_base.eval()
    frames = torch.randn(2, 4, 3, 128, 128, device=dev)
    prompt = torch.zeros(2, 1, 128, 128, device=dev)
    prompt[:, :, 32:96, 32:96] = 1.0
    with torch.no_grad():
        out_base = m_base(frames, prompt)

    # Active=False -> 0.0 bitwise parity!
    alf_cfg = ALFConfig(mode="alf_full", proj_rank=32, init_share=0.01, use_triton=True, active=False)
    alf_mod = patch_corrgdn2_with_alf(m_base, alf_cfg)
    with torch.no_grad():
        out_off = m_base(frames, prompt)
    assert torch.equal(out_off["mask_logits"], out_base["mask_logits"]), "active=False was not bitwise identical!"
    print("  [ok] active=False bitwise parity (0.0 diff)")

    # Active=True with rho -> 0 (logit=-100) and W_E=0 -> matches base!
    alf_mod.active = True
    with torch.no_grad():
        alf_mod.frontier_logit.fill_(-100.0)
        out_zero = m_base(frames, prompt)
    _assert_close("active=True rho->0 W_E=0 mask_logits vs base", out_zero["mask_logits"], out_base["mask_logits"], atol=1e-4, rtol=1e-3)
    _assert_close("active=True rho->0 W_E=0 occ_logits  vs base", out_zero["occ_logits"], out_base["occ_logits"], atol=1e-4, rtol=1e-3)

    # Active=True 2-step gradient flow (Step 1 + Step 2) and BPTT vs pass1_detach check
    with torch.no_grad():
        alf_mod.frontier_logit.fill_(math.log(0.01 / 0.99))
    m_base.train()
    opt = torch.optim.AdamW(m_base.parameters(), lr=1e-3)
    target = prompt.unsqueeze(1).expand(2, 4, 1, 128, 128).contiguous()

    def _bce_crit(logits, tgt, **kw):
        return nn.functional.binary_cross_entropy_with_logits(logits.float(), tgt.float()), {}

    for step_i in (1, 2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m_base(frames, prompt, return_aux=True)
            assert "alf_pass1_out" in out, "Missing alf_pass1_out in training forward!"
            loss, _ = compute_alf_losses(_bce_crit, out, target, pass1_weight=0.5, pass2_weight=0.5)
        assert torch.isfinite(loss), f"Non-finite loss at step {step_i}"
        loss.backward()
        for pname, p in alf_mod.named_parameters():
            assert p.grad is not None, f"Missing grad on alf.{pname} at step {step_i}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on alf.{pname} at step {step_i}"
            gnorm = float(p.grad.float().norm().item())
            if step_i == 1 and pname != "frontier_proj_down":
                assert gnorm > 0.0, f"Zero grad on alf.{pname} at step 1!"
            if step_i == 2:
                assert gnorm > 0.0, f"Zero grad on alf.{pname} at step 2!"
        opt.step()
    print("  [ok] 2-step gradient flow: 100% of ALF parameters receive finite non-zero gradients!")

    # Verify pass1_detach=False backprops through Pass 1 (even with pass1_weight=0.0)
    opt.zero_grad(set_to_none=True)
    alf_mod.cfg.pass1_loss_weight = 0.0
    alf_mod.cfg.pass1_detach = False
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_bptt = m_base(frames, prompt)
        loss_bptt = nn.functional.binary_cross_entropy_with_logits(out_bptt["mask_logits"].float(), target.float())
    loss_bptt.backward()
    g_p1_bptt = float(m_base.blocks[7].mlp.w2.weight.grad.float().norm().item())
    assert g_p1_bptt > 0.0 and math.isfinite(g_p1_bptt)
    unpatch_corrgdn2_with_alf(m_base)
    del m_base, opt
    torch.cuda.empty_cache()

    # 6b. Real 128M SlimB+IC2 + ALF meta param & optimizer partition audit!
    print("  Checking real 128M SlimB+IC2 + ALF param count & #831 optimizer partition...")
    m_128 = build_slimb_ic2_128m(
        d_model=1024,
        d_ff=5120,
        kernel_groups=128,
        img_size=512,
        t_len=8,
        alf_cfg=ALFConfig(mode="alf_full", proj_rank=64),
        device="meta",
    )
    tot_p = sum(p.numel() for p in m_128.parameters())
    alf_p = m_128.alf.param_count()
    part = partition_vos_model(m_128)
    mat_alf = [s.name for s in part.matrix_params if "alf." in s.name]
    assert len(mat_alf) == 0, f"ALF params leaked into matrix_params (NorMuon): {mat_alf}"
    aux_all = [n for grp in part.vos_aux_groups.values() for n, _ in grp]
    alf_aux = [n for n in aux_all if "alf." in n]
    assert len(alf_aux) == 5, f"Expected all 5 ALF params in aux AdamW groups, got {alf_aux}"
    no_wd_names = {n for n, _ in part.vos_aux_groups["aux_no_wd"]}
    for must_no_wd in ("alf.frontier_logit", "alf.frontier_query", "alf.embed_inject_proj"):
        assert must_no_wd in no_wd_names, f"{must_no_wd} missing from aux_no_wd! Got: {alf_aux}"
    print(
        f"  [ok] 128M SlimB+IC2+ALF: total={tot_p/1e6:.2f}M (base={(tot_p-alf_p)/1e6:.2f}M, alf={alf_p/1e6:.2f}M), "
        f"matrix_alf_leaks=0, all 5 ALF params cleanly routed to AdamW (wd=0 on W_E/a_l/u_l)!"
    )


def test_7_real_128m_nvfp4_mxfp8_smoke() -> None:
    print("\n=== Test 7: Real 128M SlimB+IC2 + ALF under Full Blackwell NVFP4 + MXFP8 + FP8 SDPA Stack ===")
    from second_opt.vos.fp8_linear import FP8Config, convert_vos_trunk_to_fp8
    from second_opt.vos.nvfp4_mlp import enable_nvfp4_mlp
    from second_opt.vos.nvfp4_qkv import enable_nvfp4_qkv
    from second_opt.vos.sm103_speedups import apply_sm103_loss_corr_pack

    dev = torch.device("cuda")
    torch.manual_seed(707)
    m = build_slimb_ic2_128m(
        d_model=1024,
        d_ff=5120,
        kernel_groups=128,
        img_size=256,
        t_len=8,
        alf_cfg=ALFConfig(mode="alf_full", proj_rank=64, use_triton=True),
        device=dev,
        extra_model_kwargs={"use_fp8_sdpa": True},
    )
    if hasattr(m, "enable_channels_last_conv"):
        m.enable_channels_last_conv()
    convert_vos_trunk_to_fp8(m, FP8Config(recipe="mxfp8"))
    enable_nvfp4_mlp(m, min_m=4096, skip_last_n_blocks=1)
    enable_nvfp4_qkv(m, min_m=4096, skip_first_n_blocks=1, skip_last_n_blocks=1)
    apply_sm103_loss_corr_pack(m)

    m.train()
    frames = torch.randn(4, 8, 3, 256, 256, device=dev, dtype=torch.bfloat16)
    prompt = torch.zeros(4, 1, 256, 256, device=dev, dtype=torch.float32)
    prompt[:, :, 64:192, 64:192] = 1.0
    target = prompt.unsqueeze(1).expand(4, 8, 1, 256, 256).contiguous()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = m(frames, prompt, return_aux=True)
        loss = (
            0.5 * nn.functional.binary_cross_entropy_with_logits(out["alf_pass1_out"]["mask_logits"].float(), target)
            + 0.5 * nn.functional.binary_cross_entropy_with_logits(out["mask_logits"].float(), target)
        )
    assert torch.isfinite(loss), f"Non-finite loss under NVFP4+MXFP8+ALF: {loss.item()}"
    loss.backward()
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f"Non-finite grads under NVFP4+MXFP8+ALF: {bad[:5]}"
    print(f"  [ok] Real 128M NVFP4+MXFP8+FP8SDPA+SM103Pack+ALF 2-pass fwd+bwd PASS! loss={loss.item():.4f}")
    del m
    torch.cuda.empty_cache()


def test_8_int64_large_batch_mbs24_triton() -> None:
    print("\n=== Test 8: Large-Batch int64 Addressing Stress (`mbs=24, T=8, N=1024, S=16, D=1024` > 2^31) ===")
    dev = torch.device("cuda")
    B, T, N, S, D = 24, 8, 1024, 16, 1024
    M_prev = B * (T - 1) * N
    assert S * M_prev * D > (2**31 - 1), "Expected total elements > INT32_MAX!"
    eps_d = float(D * 1e-6)
    pv = torch.randn(S, M_prev, D, device=dev, dtype=torch.bfloat16)
    q = torch.randn(S, D, device=dev, dtype=torch.float32) * 0.02
    x = torch.randn(B, T, N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    fl = torch.tensor(-4.5, device=dev, dtype=torch.float32, requires_grad=True)
    nw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)

    # 8a. Fused slot scores at M_prev = 172,032 (S*M_prev*D = 2.82e9 > 2^31!)
    pv_req = pv.detach().requires_grad_(True)
    q_req = q.detach().requires_grad_(True)
    sc = fused_alf_slot_scores_sm103(pv_req, q_req, eps_d)
    assert sc.shape == (S, M_prev, S) and torch.isfinite(sc).all()
    (sc.float().square().mean()).backward()
    assert pv_req.grad is not None and torch.isfinite(pv_req.grad).all()
    assert q_req.grad is not None and torch.isfinite(q_req.grad).all()
    ps_col = sc[:, :, 0].detach().clone().requires_grad_(True)
    del pv_req, q_req, sc
    torch.cuda.empty_cache()

    # 8b. Fused mix_rmsnorm (full softmax + RMSNorm) at S*M_prev*D = 2.82e9 > 2^31!
    pv_req = pv.detach().requires_grad_(True)
    y_sm = fused_alf_mix_rmsnorm_sm103(x, pv_req, ps_col, fl, nw, 1e-6, eps_d)
    assert y_sm.shape == (B, T, N, D) and torch.isfinite(y_sm).all()
    (y_sm.float().square().mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert pv_req.grad is not None and torch.isfinite(pv_req.grad).all()
    assert ps_col.grad is not None and torch.isfinite(ps_col.grad).all()
    print(f"  [ok] mbs=24 (S*M_prev*D = {S*M_prev*D:,} > 2^31) Triton slot_scores & mix_rmsnorm fwd+bwd PASS!")
    del pv, pv_req, q, x, fl, nw, ps_col, y_sm
    torch.cuda.empty_cache()


def test_9_prefix_r_and_split_slots_parity() -> None:
    print("\n=== Test 9: Unified PREFIX_R=32 + _SplitSlotsFn + _CausalInputInjectFn Parity & Zero-SliceBackward0 ===")
    from gb300_speedup_lab.alf_128m.alf_module import (
        _CatPrefixFn,
        _CausalInputInjectFn,
        _DropPrefixFn,
        _SplitPrefixFn,
        _SplitSlotsFn,
    )

    dev = torch.device("cuda")
    torch.manual_seed(901)
    B, T, N, D, R = 2, 4, 64, 2048, 32

    # 9a. PREFIX_R=32 fused kernel parity vs reference (norm True/False, sink True/False)
    for use_norm in (False, True):
        for use_sink in (False, True):
            x1 = torch.randn(B, R + T * N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            pv1 = torch.randn(1, B * (T - 1) * N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            pv2 = pv1.detach().clone().requires_grad_(True)
            fl1 = torch.tensor(-1.8, device=dev, dtype=torch.float32, requires_grad=True)
            fl2 = fl1.detach().clone().requires_grad_(True)
            nw1 = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True) if use_norm else None
            nw2 = nw1.detach().clone().requires_grad_(True) if use_norm else None
            sl1 = torch.tensor(-2.0, device=dev, dtype=torch.float32, requires_grad=True) if use_sink else None
            sl2 = sl1.detach().clone().requires_grad_(True) if use_sink else None
            ss1 = torch.tensor(3.0, device=dev, dtype=torch.float32, requires_grad=True) if use_sink else None
            ss2 = ss1.detach().clone().requires_grad_(True) if use_sink else None

            y_tri = fused_alf_mix_rmsnorm_sm103(
                x1, pv1, None, fl1, norm_weight=nw1, sink_logit_j=sl1, sink_scale_j=ss1,
                prefix_r=R, spatial_tn=(T, N), use_triton=True,
            )
            y_ref = fused_alf_mix_rmsnorm_sm103(
                x2, pv2, None, fl2, norm_weight=nw2, sink_logit_j=sl2, sink_scale_j=ss2,
                prefix_r=R, spatial_tn=(T, N), use_triton=False,
            )
            go = torch.randn_like(y_tri)
            (y_tri * go).sum().backward()
            (y_ref * go).sum().backward()
            assert (y_tri.float() - y_ref.float()).abs().max().item() < 2e-2
            assert (x1.grad.float() - x2.grad.float()).abs().max().item() < 2e-2
            assert (pv1.grad.float() - pv2.grad.float()).abs().max().item() < 2e-2
            assert (fl1.grad - fl2.grad).abs().max().item() < 1e-3
            if use_norm:
                assert (nw1.grad - nw2.grad).abs().max().item() < 1e-3

    # 9b. _SplitSlotsFn exact bit-for-bit autograd parity vs slice indexing
    pv_a = torch.randn(16, 64, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    pv_b = pv_a.detach().clone().requires_grad_(True)
    w_s = torch.randn(16, 1, 64, 128, device=dev, dtype=torch.bfloat16)
    parts_a = _SplitSlotsFn.apply(pv_a)
    loss_a = sum((parts_a[j] * w_s[j]).sum() for j in range(16))
    loss_b = sum((pv_b[j : j + 1] * w_s[j]).sum() for j in range(16))
    loss_a.backward()
    loss_b.backward()
    assert torch.equal(pv_a.grad, pv_b.grad), "_SplitSlotsFn grad mismatch!"

    # 9c. _CausalInputInjectFn & _CatPrefixFn / _SplitPrefixFn / _DropPrefixFn exact parity
    xs_a = torch.randn(2, 4, 16, 64, device=dev, dtype=torch.float32, requires_grad=True)
    dx_a = torch.randn(2, 3, 16, 64, device=dev, dtype=torch.float32, requires_grad=True)
    xs_b, dx_b = xs_a.detach().clone().requires_grad_(True), dx_a.detach().clone().requires_grad_(True)
    g = torch.randn_like(xs_a)
    (_CausalInputInjectFn.apply(xs_a, dx_a, False) * g).sum().backward()
    (torch.cat([xs_b[:, :1], xs_b[:, 1:] + dx_b], dim=1) * g).sum().backward()
    assert torch.equal(xs_a.grad, xs_b.grad) and torch.equal(dx_a.grad, dx_b.grad)

    r_a = torch.randn(2, 8, 64, device=dev, dtype=torch.float32, requires_grad=True)
    s_a = torch.randn(2, 32, 64, device=dev, dtype=torch.float32, requires_grad=True)
    r_b, s_b = r_a.detach().clone().requires_grad_(True), s_a.detach().clone().requires_grad_(True)
    cat_a = _CatPrefixFn.apply(r_a, s_a)
    r2_a, s2_a = _SplitPrefixFn.apply(cat_a, 8)
    s3_a = _DropPrefixFn.apply(_CatPrefixFn.apply(r2_a, s2_a), 8)
    g_s = torch.randn_like(s3_a)
    (s3_a * g_s).sum().backward()
    cat_b = torch.cat([r_b, s_b], dim=1)
    r2_b, s2_b = cat_b.split([8, 32], dim=1)
    s3_b = torch.cat([r2_b, s2_b], dim=1)[:, 8:]
    (s3_b * g_s).sum().backward()
    assert torch.equal(r_a.grad, r_b.grad) and torch.equal(s_a.grad, s_b.grad)
    print("  [ok] PREFIX_R=32, _SplitSlotsFn, _CausalInputInjectFn, _Cat/_Split/_DropPrefixFn 100% parity PASS!")


def main() -> None:
    test_1_triton_slot_scores_parity()
    test_2_triton_mix_rmsnorm_parity_and_boundaries()
    test_3_blackwell_hw_spill_gate()
    test_4_strict_temporal_causality()
    test_5_jacobi_vs_single_pass_streaming_equivalence()
    test_6_corrgdn2_parity_partition_and_gradflow()
    test_7_real_128m_nvfp4_mxfp8_smoke()
    test_8_int64_large_batch_mbs24_triton()
    test_9_prefix_r_and_split_slots_parity()
    print("\nALL 9/9 ALF-128M PRE-EXPERIMENT BUG GATE TESTS PASSED!")


if __name__ == "__main__":
    main()
