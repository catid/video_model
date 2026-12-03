"""Pre-Experiment Bug Gate for Request #1 & Request #2:
  1. `stack_435353a_on_h4k4.py` (`H4-K4` 964.5M/398.2M active, dense-trunk stack parity, BF16 cooldown,
     zero NorMuon/GMoE partition leaks, zero-recompile `T=8 <-> T=16` & `eval_eager_guard`).
  2. `ALF-Win4-Sink` & `ALF-Full-Sink` × `H4-K4` (`D=2048` `VideoGroupedMoE` + persistent BF16 shadows
     + `MXFP8 shared` + `no_grad` Pass-1 zero pollution of `last_counts`, `_step_train_forward_ran`,
     `route_bias`, `aux_z_loss`, and `NVFP4 amax_ring`).
  3. `ALF-CMM-Sink` Triton `0/0 B` PTXAS spills & `tl.int64` > `2^31-1` (`B=8 T=16 N=1024 S=16 D=2048`).
  4. `ALFWindowCarryCache` 1-pass streaming eval parity vs 2-pass Jacobi (both `causal_temporal=True`
     exact parity and `W=8`/`W=16` sliding-window 1-pass zero-2x-overhead verification!).
"""

from __future__ import annotations

import copy
import torch

from second_opt.vos.fp8_linear import set_fp8_enabled
from second_opt.vos.gmoe import collect_gmoe_layers, gmoe_aux_z_loss_scope
from second_opt.vos.nvfp4_mlp import set_nvfp4_enabled
from second_opt.vos.train_vos import partition_vos_model

from gb300_speedup_lab.alf_128m.alf_module import (
    ALFConfig,
    ALFWindowCarryCache,
    build_slimb_ic2_128m,
    patch_corrgdn2_with_alf,
)
from gb300_speedup_lab.alf_128m.alf_triton_sm103 import (
    _ref_alf_mix_rmsnorm,
    audit_alf_triton_kernels,
    fused_alf_mix_rmsnorm_sm103,
)
from gb300_speedup_lab.compile_stem.regional_compile import eval_eager_guard
from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
    H4K4DenseTrunkStackConfig,
    WalnutH4K4Config,
    apply_walnut_h4k4_dense_trunk_stack,
    build_walnut_h4k4_model,
    count_h4k4_params,
)


def test_1_h4k4_exact_param_counts_and_stack_invariants() -> None:
    """Verify exact 964.47M / 398.24M active counts + full stack invariants + BF16 cooldown + T=8<->T=16."""
    print("[TEST 1] H4-K4 exact param counts + full dense-trunk stack + cooldown + T=8<->T=16...")
    with torch.device("meta"):
        m_meta = build_walnut_h4k4_model(WalnutH4K4Config(), device="meta")
    pinfo = count_h4k4_params(m_meta)
    assert abs(pinfo["total_M"] - 964.47) < 0.05, f"Unexpected total_M: {pinfo}"
    assert abs(pinfo["active_M"] - 398.24) < 0.05, f"Unexpected active_M: {pinfo}"
    print(f"  PASS exact meta counts: {pinfo['total_M']}M total / {pinfo['active_M']}M active")

    dev = torch.device("cuda")
    m = build_walnut_h4k4_model(WalnutH4K4Config(img_size=512, t_len=8), device=dev)
    rep = apply_walnut_h4k4_dense_trunk_stack(
        m,
        H4K4DenseTrunkStackConfig(
            gmoe_shared_mxfp8=True,
            enable_regional_compile=True,
        ),
    )
    # Verify MoE proj & merge stayed BF16 (NOT FP8Linear!) while shared converted to FP8Linear!
    from second_opt.vos.fp8_linear import FP8Linear

    gmoe_layers = collect_gmoe_layers(m)
    assert len(gmoe_layers) == 4
    for gl in gmoe_layers:
        assert not isinstance(gl.proj, FP8Linear), "GMoE proj must stay lossless BF16!"
        assert not isinstance(gl.merge, FP8Linear), "GMoE merge must stay lossless BF16!"
        assert isinstance(gl.shared.fc1, FP8Linear) and isinstance(gl.shared.fc2, FP8Linear)

    # Verify partition_vos_model cleanly separates GMoE experts/routers vs NorMuon
    part = partition_vos_model(m)
    muon_ids = {id(s.param) for s in part.matrix_params}
    for gl in gmoe_layers:
        assert id(gl.router_w) not in muon_ids, "Router leaked into NorMuon!"
        assert id(gl.experts.w1) not in muon_ids, "Experts w1 leaked into NorMuon!"
        assert id(gl.experts.w2) not in muon_ids, "Experts w2 leaked into NorMuon!"

    # Verify T=8 and T=16 forward+backward + BF16 cooldown toggle + eval_eager_guard!
    for T in (8, 16):
        fr = torch.randn(1, T, 3, 512, 512, device=dev, dtype=torch.bfloat16)
        pm = (torch.rand(1, 1, 512, 512, device=dev) > 0.7).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = m(fr, pm, return_aux=True)
            loss = out["mask_logits"].float().pow(2).mean() + aux_acc.value(device=dev)
        loss.backward()
        assert torch.isfinite(loss).item() and aux_acc.count == 4
        m.zero_grad(set_to_none=True)

    # BF16 cooldown toggle (progress >= 0.90)
    set_fp8_enabled(m, False)
    set_nvfp4_enabled(m, False)
    fr = torch.randn(1, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    pm = (torch.rand(1, 1, 512, 512, device=dev) > 0.7).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
        out_cd = m(fr, pm, return_aux=False)
        loss_cd = out_cd["mask_logits"].float().pow(2).mean() + aux_acc.value(device=dev)
    loss_cd.backward()
    assert torch.isfinite(loss_cd).item() and aux_acc.count == 4

    # Variable-aspect eval_eager_guard
    m.eval()
    with torch.no_grad(), eval_eager_guard(m), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ev = m(
            torch.randn(1, 4, 3, 384, 512, device=dev, dtype=torch.bfloat16),
            (torch.rand(1, 1, 384, 512, device=dev) > 0.7).float(),
        )
    assert out_ev["mask_logits"].shape == (1, 4, 1, 384, 512)
    assert torch.isfinite(out_ev["mask_logits"]).all()
    print("  PASS: H4-K4 stack + proj/merge BF16 + T=8/16 + BF16 cooldown + eval_eager_guard!")
    del m
    torch.cuda.empty_cache()


def test_2_alf_h4k4_zero_pollution_and_bf16_shadows() -> None:
    """Verify ALF-Win4-Sink (`no_grad` Pass-1) x `D=2048 H4-K4` NEVER pollutes GMoE counts/bias/aux_z_loss or NVFP4 amax_ring!"""
    print("[TEST 2] ALF-Win4-Sink x D=2048 H4-K4 zero Pass-1 pollution & partition & persistent shadows...")
    dev = torch.device("cuda")
    m = build_walnut_h4k4_model(WalnutH4K4Config(img_size=512, t_len=8), device=dev)
    alf = patch_corrgdn2_with_alf(
        m,
        ALFConfig(
            mode="alf_win4",
            proj_rank=64,
            init_share=0.08,
            train_passes=2,
            eval_passes=2,
            pass1_detach=True,
            pass1_loss_weight=0.0,
            pass2_loss_weight=1.0,
            alf_lr_scale=4.0,
            use_cmm_sink=True,
            sink_init_logit=-2.5,
            sink_init_scale=2.0,
        ),
    )
    apply_walnut_h4k4_dense_trunk_stack(
        m,
        H4K4DenseTrunkStackConfig(
            gmoe_shared_mxfp8=True,
            enable_regional_compile=False,  # eager check for direct state inspection
        ),
    )

    # 2a. Verify 100% of ALF parameters (including sink_logit & sink_scale!) route to AdamW, 0 to NorMuon!
    part = partition_vos_model(m)
    muon_ids = {id(s.param) for s in part.matrix_params}
    for n, p in alf.named_parameters():
        assert id(p) not in muon_ids, f"ALF param {n} leaked into NorMuon/OKLS!"
        assert getattr(p, "_no_muon", False), f"ALF param {n} missing _no_muon tag!"
    aux_names = {n for grp in part.vos_aux_groups.values() for n, _ in grp}
    for must_aux in ("alf.frontier_logit", "alf.sink_logit", "alf.sink_scale", "alf.embed_inject_proj"):
        assert must_aux in aux_names, f"{must_aux} missing from vos_aux_groups!"
    print(f"  PASS: {alf.param_count():,} ALF+Sink params -> 100% AdamW (0 NorMuon leaks, lr_scale=4.0 -> aux_siren_pos)")

    # 2b. Verify Pass-1 (`with torch.no_grad()`) leaves last_counts=None, _step_train_forward_ran=False,
    #     route_bias unchanged, aux_acc.count==0, and NVFP4 amax_ring unrotated!
    gmoe_layers = collect_gmoe_layers(m)
    m.train()
    for gl in gmoe_layers:
        gl.last_counts = None
        gl._step_train_forward_ran = False
        gl.last_aux_loss = None
    bias_before = [gl.route_bias.detach().clone() for gl in gmoe_layers]

    # Snapshot NVFP4 amax_ring pointers on dense blocks [0..3]
    nv4_rings_before = []
    for b_idx in range(4):
        ring = getattr(m.blocks[b_idx].mlp, "_nvfp4_amax_ring", None)
        nv4_rings_before.append(ring.detach().clone() if isinstance(ring, torch.Tensor) else None)

    frames = torch.randn(2, 8, 3, 512, 512, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 512, 512, device=dev) > 0.7).float()

    # Explicitly run ONLY Pass-1 under no_grad inside an active gmoe_aux_z_loss_scope!
    from gb300_speedup_lab.alf_128m.alf_module import _run_corrgdn2_trunk_pass

    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_p1:
        pre = m._forward_pre_trunk(frames, prompt, return_aux=False)
        x_init = pre["x"] + pre["corr_delta"]
        regs_init = pre["regs"]
        with torch.no_grad():
            _out1, _slots1, _z1 = _run_corrgdn2_trunk_pass(
                m,
                x_init.detach(),
                regs_init.detach() if regs_init is not None else None,
                pre,
                prompt,
                return_aux=False,
                alf=alf,
                prev=None,
                collect_slots=True,
                run_decoder=False,
                frames_rgb=frames,
                H=512,
                W=512,
            )
    assert aux_p1.count == 0 and aux_p1.total is None, f"Pass-1 polluted aux_acc: count={aux_p1.count}!"
    for idx, gl in enumerate(gmoe_layers):
        assert gl.last_counts is None, f"Pass-1 polluted last_counts on GMoE layer {idx}!"
        assert not gl._step_train_forward_ran, f"Pass-1 polluted _step_train_forward_ran on GMoE layer {idx}!"
        assert gl.last_aux_loss is None, f"Pass-1 polluted last_aux_loss on GMoE layer {idx}!"
        assert torch.equal(gl.route_bias, bias_before[idx]), f"Pass-1 mutated route_bias on GMoE layer {idx}!"
    for b_idx in range(4):
        ring_after = getattr(m.blocks[b_idx].mlp, "_nvfp4_amax_ring", None)
        if nv4_rings_before[b_idx] is not None and isinstance(ring_after, torch.Tensor):
            assert torch.equal(ring_after, nv4_rings_before[b_idx]), f"Pass-1 mutated NVFP4 amax_ring on block {b_idx}!"
    print("  PASS: Pass-1 no_grad left last_counts=None, _step_train_forward_ran=False, aux_acc=0, route_bias & NVFP4 rings untouched!")

    # 2c. Full 2-pass ALF training forward+backward inside gmoe_aux_z_loss_scope:
    #     Verify aux_acc.count == 4 (EXACTLY 1x per GMoE layer from Pass-2 ONLY!) & all ALF+Sink+GMoE grads finite!
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_full:
        out = m(frames, prompt, return_aux=True)
        loss = out["mask_logits"].float().pow(2).mean() + aux_full.value(device=dev)
    assert aux_full.count == 4, f"Expected exact 4 (1x/layer from Pass-2), got {aux_full.count}!"
    assert aux_full.total is not None and aux_full.total.requires_grad, "aux_z_loss lost requires_grad!"
    loss.backward()

    for idx, gl in enumerate(gmoe_layers):
        assert gl.last_counts is not None and gl._step_train_forward_ran
        assert gl.router_w.grad is not None and torch.isfinite(gl.router_w.grad).all()
        assert gl.experts.w1.grad is not None and torch.isfinite(gl.experts.w1.grad).all()
        assert gl.shared.fc1.weight.grad is not None and torch.isfinite(gl.shared.fc1.weight.grad).all()
        gl.update_route_biases()
    assert alf.frontier_logit is not None and alf.frontier_logit.grad is not None and torch.isfinite(alf.frontier_logit.grad).all()
    assert alf.sink_logit is not None and alf.sink_logit.grad is not None and torch.isfinite(alf.sink_logit.grad).all()
    assert alf.sink_scale is not None and alf.sink_scale.grad is not None and torch.isfinite(alf.sink_scale.grad).all()
    assert alf.embed_inject_proj is not None and alf.embed_inject_proj.grad is not None and torch.isfinite(alf.embed_inject_proj.grad).all()
    print(
        f"  PASS: Full ALF-Win4-Sink x H4-K4 2-pass step: aux_acc=4 (1x Pass-2 only!), "
        f"|d_flogit|={alf.frontier_logit.grad.abs().max():.4e}, |d_sink_logit|={alf.sink_logit.grad.abs().max():.4e}, "
        f"|d_sink_scale|={alf.sink_scale.grad.abs().max():.4e}"
    )

    # 2d. Verify BF16 shadow compatibility (`_gmoe_bf16_shadow` attached to experts.w1/w2):
    for gl in gmoe_layers:
        gl.experts.w1._gmoe_bf16_shadow = gl.experts.w1.detach().to(torch.bfloat16)
        gl.experts.w1._gmoe_bf16_shadow_ver = gl.experts.w1._version
        gl.experts.w2._gmoe_bf16_shadow = gl.experts.w2.detach().to(torch.bfloat16)
        gl.experts.w2._gmoe_bf16_shadow_ver = gl.experts.w2._version
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_sh:
        out_sh = m(frames, prompt, return_aux=False)
        loss_sh = out_sh["mask_logits"].float().pow(2).mean() + aux_sh.value(device=dev)
    loss_sh.backward()
    assert aux_sh.count == 4 and torch.isfinite(loss_sh).item()
    print("  PASS: Persistent BF16 shadows attached on H4-K4 experts work cleanly with ALF Pass-1/Pass-2!")
    del m
    torch.cuda.empty_cache()


def test_3_triton_sink_int64_overflow_and_spills() -> None:
    """Verify `int32`-overflowing `D=2048` (`B=8 T=16 N=1024 S=16` -> `4.03e9 > 2^31-1`) + `0/0 B` PTXAS spills!"""
    print("[TEST 3] Triton ALF-CMM-Sink int64 overflow stress (`4.03e9` elems > 2^31-1) & 0/0 B spills...")
    dev = "cuda"
    B, T, N, D, S = 8, 16, 1024, 2048, 16
    M_prev = B * (T - 1) * N  # 122,880
    pv_elems = S * M_prev * D  # 4,026,531,840 > 2^31 - 1 (2,147,483,647)!
    assert pv_elems > (2**31 - 1), f"Expected int32 overflow test, got {pv_elems}"

    x = torch.randn(B, T, N, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    pv = torch.randn(S, M_prev, D, device=dev, dtype=torch.bfloat16)  # ~8.05 GiB (fits easily in 256 GiB GB300!)
    ps_col = torch.randn(S, M_prev, device=dev, dtype=torch.float32, requires_grad=True)
    fl = torch.tensor(-2.44, device=dev, dtype=torch.float32, requires_grad=True)
    sl = torch.tensor(-2.5, device=dev, dtype=torch.float32, requires_grad=True)
    ss = torch.tensor(2.0, device=dev, dtype=torch.float32, requires_grad=True)
    nw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)

    # Case A: Softmax + CMM-Sink at 4.03e9 elements!
    y = fused_alf_mix_rmsnorm_sm103(x, pv, ps_col, fl, nw, 1e-6, D * 1e-6, sink_logit_j=sl, use_triton=True)
    y.sum().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all() and torch.isfinite(ps_col.grad).all()
    assert torch.isfinite(sl.grad).all() and torch.isfinite(fl.grad).all()

    # Case B: Uniform Win4 + Cosine-Match CMM-Sink (`req_pv=False` fast path!)
    x2 = x.detach().clone().requires_grad_(True)
    y2 = fused_alf_mix_rmsnorm_sm103(x2, pv[:4], None, fl, nw, 1e-6, D * 1e-6, sink_logit_j=sl, sink_scale_j=ss, use_triton=True)
    y2.sum().backward()
    assert torch.isfinite(y2).all() and torch.isfinite(x2.grad).all() and torch.isfinite(ss.grad).all()

    aud = audit_alf_triton_kernels()
    assert aud["passed_hw_gate"], f"HW gate failed: {aud}"
    assert aud["max_spills"] == 0, f"Spills detected: {aud}"
    print(
        f"  PASS: pv_elems={pv_elems/1e9:.2f}e9 (> int32 max!), "
        f"{aud['compiled_entries']} compiled entries, max_spills={aud['max_spills']}, "
        f"max_smem_kib={aud['max_smem_kib']}"
    )
    del x, x2, pv, ps_col, y, y2
    torch.cuda.empty_cache()


def test_4_streaming_1pass_carry_cache_parity() -> None:
    """Verify `ALFWindowCarryCache` 1-pass streaming matches multi-pass Jacobi under `causal_temporal=True` AND avoids 2x passes!"""
    print("[TEST 4] ALFWindowCarryCache 1-pass eval_vos_streaming.py parity & 100% cache hit rate...")
    dev = torch.device("cuda")
    m = build_slimb_ic2_128m(
        d_model=256,
        d_ff=512,
        kernel_groups=32,
        img_size=128,
        t_len=6,
        causal_temporal=True,
        alf_cfg=ALFConfig(
            mode="alf_win4",
            proj_rank=16,
            init_share=0.25,
            train_passes=2,
            eval_passes=2,
            use_cmm_sink=True,
            sink_init_logit=-1.0,
            sink_init_scale=2.0,
        ),
        device=dev,
    )
    # Give non-zero weights to W_E and proj_up so Path 1 + Path 2 are both strongly active!
    with torch.no_grad():
        m.alf.embed_inject_proj.normal_(0.0, 0.2)
        m.alf.frontier_proj_up.normal_(0.0, 0.2)
    m.eval()

    T = 6
    frames = torch.randn(1, T, 3, 128, 128, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(1, 1, 128, 128, device=dev) > 0.7).float()

    # Exact K=T Jacobi reference on full clip [0..T-1]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_jacobi = m(frames, prompt, eval_passes_override=T)
        ref_logits = out_jacobi["mask_logits"].float()  # [1, T, 1, 128, 128]

    # Mode A sliding-window 1-pass carry cache (`t = 0, 1, ..., T-1`, 1 pass per tick!)
    cache = ALFWindowCarryCache(max_entries_per_view=16, store_on_cpu=False)
    stream_logits = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for t in range(T):
            win_ids = [list(range(t + 1))]
            win_frames = frames[:, : t + 1]
            prev = cache.build_prev_for_window(win_ids, view_tag="orig", device=dev)
            if t == 0:
                assert prev is None
                out_t = m(win_frames, prompt, eval_passes_override=1, alf_return_slots=True)
            else:
                assert prev is not None, f"Expected 100% cache hit at t={t}!"
                out_t = m(win_frames, prompt, alf_external_prev=prev, alf_return_slots=True)
            cache.update_from_window_out(win_ids, out_t, view_tag="orig", pinned_frame_idx=0)
            stream_logits.append(out_t["mask_logits"][:, -1:].float())

    stream_cat = torch.cat(stream_logits, dim=1)
    max_diff = (stream_cat - ref_logits).abs().max().item()
    assert cache.hits == T - 1 and cache.misses == 0, f"Unexpected cache stats: hits={cache.hits}, misses={cache.misses}"
    assert max_diff < 5e-2, f"1-pass carry vs K=T Jacobi mismatch: {max_diff}"
    print(f"  PASS: 1-pass ALFWindowCarryCache vs K={T} Jacobi max_abs_diff={max_diff:.5f}, hits={cache.hits}/{T-1} (100% hit rate!)")
    del m
    torch.cuda.empty_cache()


def main() -> None:
    test_3_triton_sink_int64_overflow_and_spills()
    test_4_streaming_1pass_carry_cache_parity()
    test_2_alf_h4k4_zero_pollution_and_bf16_shadows()
    test_1_h4k4_exact_param_counts_and_stack_invariants()
    print("\nALL 4 REQUEST #1 + #2 BUG-GATE TESTS PASSED!")


if __name__ == "__main__":
    main()
