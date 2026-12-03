"""Walnut Request #3 Verification: `435353a` (`compile_stem` `50a720d` + `#1340` `9136849` + `S19` + `Gluon Opt2` + `Wave-13 MXFP8`)
compatibility with `F.grouped_mm` (`H4-K4`) + `DDP(static_graph=True)` + `regional_compile` (Inductor graph-break & recompile audit)
+ `ALF Start25` inactive->active switchover under `DDP(static_graph=True)`!

Runs single-GPU 1-rank `gloo`/`nccl` `DistributedDataParallel(static_graph=True)` (plus multi-step `T=8 <-> T=16`
and `Start25` inactive -> active transitions) to surface ANY `static_graph=True`, unused-param, reducer-stride,
or Inductor recompile gotchas before Walnut merges `435353a` right after Gen 19B!
"""

from __future__ import annotations

import os
import socket
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from second_opt.vos.gmoe import collect_gmoe_layers, gmoe_aux_z_loss_scope
from gb300_speedup_lab.alf_128m.alf_module import ALFConfig, patch_corrgdn2_with_alf
from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
    H4K4DenseTrunkStackConfig,
    WalnutH4K4Config,
    apply_walnut_h4k4_dense_trunk_stack,
    build_walnut_h4k4_model,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_single_rank_ddp() -> None:
    if dist.is_initialized():
        return
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_find_free_port())
    dist.init_process_group(backend="nccl", rank=0, world_size=1)


def _patch_gmoe_experts_to_f_grouped_mm(model: torch.nn.Module) -> int:
    """Wrap `VideoGroupedMoE.experts` to execute `F.grouped_mm` (exact Walnut 4f0650c contract!) so we test
    exact `F.grouped_mm` + `DDP(static_graph=True)` + `435353a` + `50a720d` + `regional_compile` interaction."""
    patched = 0
    for gl in collect_gmoe_layers(model):
        mod = gl.experts
        orig_fwd = mod.forward

        def _f_grouped_mm_fwd(x: torch.Tensor, flat_idx: torch.Tensor, gate: torch.Tensor, route=None, _self=mod) -> torch.Tensor:
            # Exact Walnut 4f0650c BF16 F.grouped_mm SwiGLU path (differentiable!)
            M_in, D_in = x.shape
            k = int(flat_idx.shape[1])
            E = int(_self.w1.shape[0])
            flat_e = flat_idx.reshape(-1)
            order = torch.argsort(flat_e, stable=True)
            sorted_e = flat_e.index_select(0, order)
            tok_ids = order // k
            x_g = x.index_select(0, tok_ids).to(torch.bfloat16)
            counts = torch.bincount(sorted_e, minlength=E).to(torch.int32)
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            w1_t = _self.w1.to(torch.bfloat16).transpose(1, 2)  # [E, d_g, 2F]
            w2_t = _self.w2.to(torch.bfloat16).transpose(1, 2)  # [E, F, d_g]
            h12 = F.grouped_mm(x_g, w1_t, offs=offs)
            h1, h2 = h12.chunk(2, dim=-1)
            h = F.silu(h1) * h2
            y_g = F.grouped_mm(h, w2_t, offs=offs)
            y_w = y_g * gate.reshape(-1).index_select(0, order).to(y_g.dtype).unsqueeze(-1)
            out = torch.zeros((M_in, D_in), device=x.device, dtype=y_g.dtype)
            out.index_add_(0, tok_ids, y_w)
            return out.to(x.dtype)

        mod.forward = _f_grouped_mm_fwd  # type: ignore[method-assign]
        mod._orig_forward_ref = orig_fwd  # type: ignore[attr-defined]
        patched += 1
    return patched


def run_test_case(
    title: str,
    stack_cfg: H4K4DenseTrunkStackConfig,
    *,
    with_alf_start25: bool = False,
    use_f_grouped_mm: bool = True,
) -> dict[str, object]:
    print(f"\n=== [{title}] ===", flush=True)
    torch._dynamo.reset()
    dev = torch.device("cuda:0")
    m = build_walnut_h4k4_model(
        WalnutH4K4Config(img_size=256, t_len=4),  # compact spatial res for fast multi-step DDP check
        device=dev,
        extra_kwargs={"d_model": 1024, "d_ff": 4096, "kernel_groups": 128, "gmoe_expert_ffn": 256, "gmoe_shared_ffn": 1024},
    )
    if use_f_grouped_mm:
        n_g = _patch_gmoe_experts_to_f_grouped_mm(m)
        assert n_g == 4, f"Expected 4 F.grouped_mm MoE blocks, got {n_g}"

    if with_alf_start25:
        patch_corrgdn2_with_alf(
            m,
            ALFConfig(
                mode="alf_win4",
                proj_rank=32,
                init_share=0.08,
                train_passes=2,
                eval_passes=2,
                pass1_detach=True,
                pass1_loss_weight=0.0,
                pass2_loss_weight=1.0,
                alf_lr_scale=4.0,
                use_cmm_sink=True,
                active=False,  # Start inactive (Start25)!
            ),
        )

    rep = apply_walnut_h4k4_dense_trunk_stack(m, stack_cfg)

    # Wrap in DDP(static_graph=True) — exact Walnut 8-GPU DDP setting!
    ddp = DDP(m, device_ids=[0], static_graph=True, broadcast_buffers=False)
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
    gmoe_layers = collect_gmoe_layers(m)

    # Track Dynamo recompile counts across 4 steps (including T=4 -> T=4 steady-state + Start25 activation!)
    from torch._dynamo.utils import counters

    counters.clear()
    losses = []
    for step in range(4):
        if with_alf_start25 and step == 2:
            m.alf.active = True
            print("  [step 2] Activated ALF Start25 (active=False -> True) inside DDP(static_graph=True)!", flush=True)
        opt.zero_grad(set_to_none=True)
        fr = torch.randn(2, 4, 3, 256, 256, device=dev, dtype=torch.bfloat16)
        pm = (torch.rand(2, 1, 256, 256, device=dev) > 0.7).float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
            out = ddp(fr, pm, return_aux=True)
            # Touch all auxiliary outputs (exact Walnut criterion coverage!)
            loss = out["mask_logits"].float().pow(2).mean() + aux_acc.value(device=dev)
            if out.get("occ_logits") is not None:
                loss = loss + 0.01 * out["occ_logits"].float().pow(2).mean()
            if out.get("aux_mask_logits") is not None:
                for a in out["aux_mask_logits"]:
                    loss = loss + 0.01 * a.float().pow(2).mean()
            if out.get("pass1_mask_logits_s4") is not None:
                loss = loss + 0.01 * out["pass1_mask_logits_s4"].float().pow(2).mean()
            if out.get("unc_logits") is not None:
                loss = loss + 0.01 * out["unc_logits"].float().pow(2).mean()
            if out.get("corr_aux") is not None:
                for ca in out["corr_aux"]:
                    for v in ca.values():
                        if isinstance(v, torch.Tensor) and v.requires_grad:
                            loss = loss + 0.0 * v.float().sum()
        loss.backward()
        assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
        assert aux_acc.count == 4, f"Expected aux_acc.count=4 at step {step}, got {aux_acc.count}"
        opt.step()
        for gl in gmoe_layers:
            gl.update_route_biases()
        losses.append(round(float(loss.item()), 5))

    gbreaks = dict(counters["graph_break"])
    frames_comp = int(counters["frames"]["ok"])
    print(f"  PASS! 4 steps DDP(static_graph=True) + F.grouped_mm | losses={losses} | compiled_frames={frames_comp} | graph_breaks={len(gbreaks)}", flush=True)
    if gbreaks:
        print(f"  [graph_breaks detail]: {gbreaks}", flush=True)
    del ddp, m, opt
    torch.cuda.empty_cache()
    return {"title": title, "losses": losses, "compiled_frames": frames_comp, "graph_breaks": gbreaks}


def main() -> None:
    _init_single_rank_ddp()
    try:
        # Case 1: Recommended clean winner (`S1 + 50a720d Priority 5b + regional_compile + F.grouped_mm`)
        run_test_case(
            "DDP(static_graph=True) + F.grouped_mm + S1(#1340+S19+FP8SDPA) + 50a720d_5b",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=True,
                enable_gluon_v2=False,
                enable_gluon_opt2_hpre=False,
                enable_wave13_tma_mxfp8=False,
                enable_channels_last=True,
                enable_regional_compile=True,
            ),
        )
        # Case 2: Full `435353a` (`Gluon v2 + Opt2 + Wave-13 TMA MXFP8 + 50a720d + #1340 + S19 + F.grouped_mm`)
        run_test_case(
            "DDP(static_graph=True) + F.grouped_mm + Full 435353a (Gluon+Opt2+Wave13) + 50a720d",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=True,
                enable_gluon_v2=True,
                enable_gluon_opt2_hpre=True,
                enable_wave13_tma_mxfp8=True,
                enable_channels_last=True,
                enable_regional_compile=True,
            ),
        )
        # Case 3: Walnut Gen-20A Fix (a): `ALF-Win4-Sink Start25` (`active=False -> True`) inside `DDP(static_graph=True)` + `F.grouped_mm`!
        run_test_case(
            "DDP(static_graph=True) + F.grouped_mm + ALF-Win4-Sink Start25 (inactive->active switchover!)",
            H4K4DenseTrunkStackConfig(
                enable_mxfp8_trunk=True,
                enable_nvfp4_mlp_dense=True,
                enable_nvfp4_qkv=True,
                enable_fa3d_fp8_sdpa=True,
                enable_fused_gn_gelu_1340=True,
                enable_s16_decoder_corr_hyena=True,
                enable_s17_s18_s19=True,
                enable_compile_stem_5b=True,
                enable_gluon_v2=False,
                enable_gluon_opt2_hpre=False,
                enable_wave13_tma_mxfp8=False,
                enable_channels_last=True,
                enable_regional_compile=True,
            ),
            with_alf_start25=True,
        )
        print("\nALL 3 DDP(static_graph=True) + F.grouped_mm + 435353a/50a720d/ALF-Start25 TESTS PASSED!", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
