"""Gen 10B (#957 item 5): Tier-1 K=3 `corr_aux` in `VOSMultiObjLossQ4` + Muon super-bucket fused `send_buf`."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
import torch.nn as nn

import second_opt.optimizers  # noqa: F401 - register built-in optimizers
from second_opt.distributed import _flat_storage_view, build_sharding_plan
from second_opt.optimizers import enable_optimizer_speedups
from second_opt.optimizers.muon import NorMuonOptimizer
from second_opt.train import create_optimizer
from second_opt.vos.ema_clip import ShardedPowerModelEMA
from second_opt.vos.loss_kernels_q4 import _prepare_mo_corr_aux, make_vos_multi_obj_loss_q4
from second_opt.vos.metrics import VOSLoss
from second_opt.vos.models import (
    DEBUG_VOS_PRESETS,
    BaseVOSModel,
    VOSHybridBlock,
    build_vos_model,
    partition_vos_model,
)
from second_opt.vos.train_vos import _enrich_corr_aux_bwd_warp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CORR_W = 0.20


# =============================================================================
# Helpers
# =============================================================================


def _make_corr_leaves(
    dev: torch.device, B: int, T: int, hp: int, wp: int, C: int, seed: int
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device=dev).manual_seed(seed)
    N = hp * wp
    q = torch.nn.functional.normalize(torch.randn((B, T, N, C), device=dev, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn((B, N, C), device=dev, generator=gen), dim=-1)
    return {
        "q": q.detach().requires_grad_(True),
        "k": k.detach().requires_grad_(True),
        "pf_logit": (torch.randn((B, T, hp, wp), device=dev, generator=gen) * 1.5).requires_grad_(True),
        "ls": torch.tensor(8.0, device=dev, requires_grad=True),
    }


def _stage_from_leaves(leaves: dict[str, torch.Tensor], hp: int, wp: int, *, K: int = 1) -> dict[str, Any]:
    """Build one producer-style stage; `K > 1` mimics `anchor_cv_in(phi_in_bk, ...)` `[B, K]` row order."""
    q, k = leaves["q"], leaves["k"]
    p_fwd = torch.sigmoid(leaves["pf_logit"])
    if K > 1:
        B = int(q.shape[0])
        q = q.unsqueeze(1).expand(B, K, *q.shape[1:]).reshape(B * K, *q.shape[1:])
        k = k.unsqueeze(1).expand(B, K, *k.shape[1:]).reshape(B * K, *k.shape[1:])
        p_fwd = p_fwd.unsqueeze(1).expand(B, K, *p_fwd.shape[1:]).reshape(B * K, *p_fwd.shape[1:])
    return {"p_fwd": p_fwd, "q": q, "k": k, "logit_scale": leaves["ls"], "hw": (hp, wp)}


def _make_crit(dev: torch.device) -> Any:
    base = VOSLoss(loss_version="v2", corr_aux_weight=CORR_W)
    return make_vos_multi_obj_loss_q4(base, device=dev)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item()) / max(float(b.float().abs().max().item()), 1e-12)


# =============================================================================
# 1. Exact K=1 == padded K=3 invariance (loss, corr_aux metric & gradients <= 1e-6)
# =============================================================================


def test_k1_equals_padded_k3_corr_aux_loss_and_gradients() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(95701)
    B, T, H, W = 2, 4, 64, 64
    hp, wp, C = 8, 8, 32
    K = 3

    target_k1 = torch.zeros((B, T, 1, H, W), device=dev)
    target_k1[0, :, :, 10:40, 12:44] = 1.0
    target_k1[1, :, :, 20:52, 8:30] = 1.0
    target_k1[1, 2] = 0.0  # one occluded propagation frame
    logits_k1 = torch.randn((B, T, 1, H, W), device=dev) * 2.0
    vf = torch.ones((B, T), device=dev, dtype=torch.bool)
    sw = torch.tensor([1.0, 0.7], device=dev)

    target_k3 = torch.zeros((B, T, K, H, W), device=dev)
    target_k3[:, :, :1] = target_k1
    logits_k3 = torch.randn((B, T, K, H, W), device=dev) * 2.0
    logits_k3[:, :, :1] = logits_k1
    valid_pad = torch.tensor([[True, False, False]] * B, device=dev)

    results: dict[str, dict[str, Any]] = {}
    for name in ("k1", "k3_bk", "k3_b"):
        leaves = _make_corr_leaves(dev, B, T, hp, wp, C, seed=95702)
        crit = _make_crit(dev)
        if name == "k1":
            # Exact live K=1 path: train_vos enrichment then VOSMultiObjLossQ4 (K == 1 branch)
            corr = _enrich_corr_aux_bwd_warp([_stage_from_leaves(leaves, hp, wp)], target_k1)
            loss, met = crit(
                logits_k1, target_k1, valid_frame_mask=vf, sample_weights=sw,
                corr_aux_dict=corr, corr_aux_weight=CORR_W, return_metrics=True,
            )
            loss0, _ = crit(
                logits_k1, target_k1, valid_frame_mask=vf, sample_weights=sw,
                corr_aux_dict=None, corr_aux_weight=CORR_W, return_metrics=True,
            )
        else:
            stage = _stage_from_leaves(leaves, hp, wp, K=K if name == "k3_bk" else 1)
            loss, met = crit(
                logits_k3, target_k3, valid_objects=valid_pad, valid_frame_mask=vf, sample_weights=sw,
                corr_aux_dict=[stage], corr_aux_weight=CORR_W, return_metrics=True,
            )
            loss0, _ = crit(
                logits_k3, target_k3, valid_objects=valid_pad, valid_frame_mask=vf, sample_weights=sw,
                corr_aux_dict=None, corr_aux_weight=CORR_W, return_metrics=True,
            )
        loss.backward()
        torch.cuda.synchronize(dev)
        results[name] = {
            "loss": float(loss.item()),
            "corr_delta": float(loss.item()) - float(loss0.item()),
            "corr_metric": float(met["loss_corr_aux"]),
            "grads": {kk: v.grad.detach().clone() for kk, v in leaves.items()},
        }

    ref = results["k1"]
    assert ref["corr_metric"] > 0.0 and ref["corr_delta"] > 0.0
    for name in ("k3_bk", "k3_b"):
        res = results[name]
        assert abs(res["corr_metric"] - ref["corr_metric"]) <= 1e-6 * max(1.0, ref["corr_metric"]), (
            f"{name}: corr_aux {res['corr_metric']:.9f} vs K=1 {ref['corr_metric']:.9f}"
        )
        assert abs(res["corr_delta"] - ref["corr_delta"]) <= 1e-6, (
            f"{name}: corr loss delta {res['corr_delta']:.9f} vs K=1 {ref['corr_delta']:.9f}"
        )
        assert abs(res["loss"] - ref["loss"]) <= 1e-6 * max(1.0, abs(ref["loss"])), (
            f"{name}: total {res['loss']:.9f} vs K=1 {ref['loss']:.9f}"
        )
        for kk in ("q", "k", "pf_logit"):
            g_ref, g_new = ref["grads"][kk], res["grads"][kk]
            assert torch.isfinite(g_new).all()
            assert float(g_ref.abs().max().item()) > 0.0, f"K=1 grad {kk} is zero"
            assert _rel(g_new, g_ref) <= 1e-6, f"{name}: grad {kk} rel diff {_rel(g_new, g_ref):.3e}"


# =============================================================================
# 2. Active K=3 corr_aux, all-occluded clips, shape guards & proto isolation
# =============================================================================


def test_k3_active_corr_aux_occluded_shape_guards_and_proto_isolation() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(95711)
    B, T, H, W = 2, 4, 64, 64
    hp, wp, C = 8, 8, 32
    K = 3
    vf = torch.ones((B, T), device=dev, dtype=torch.bool)
    valid = torch.tensor([[True, True, True], [True, True, False]], device=dev)
    target = torch.zeros((B, T, K, H, W), device=dev)
    for k_i in range(K):
        y0 = 4 + 18 * k_i
        target[:, :, k_i, y0 : y0 + 14, 10:50] = 1.0
    target[1, :, 2] = 0.0
    logits = torch.randn((B, T, K, H, W), device=dev)

    # (a) Active K=3: corr_aux contributes a positive term and finite non-zero gradients
    leaves = _make_corr_leaves(dev, B, T, hp, wp, C, seed=95712)
    crit = _make_crit(dev)
    stage = _stage_from_leaves(leaves, hp, wp, K=K)
    loss, met = crit(
        logits, target, valid_objects=valid, valid_frame_mask=vf,
        corr_aux_dict=[stage], corr_aux_weight=CORR_W, return_metrics=True,
    )
    loss0, _ = crit(logits, target, valid_objects=valid, valid_frame_mask=vf, return_metrics=True)
    assert float(met["loss_corr_aux"]) > 0.0
    assert float(loss.item()) - float(loss0.item()) > 0.0
    loss.backward()
    for kk in ("q", "k", "pf_logit"):
        g = leaves[kk].grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max().item()) > 0.0, kk

    # Explicit corr_aux_weight=0.0 keeps the term off (exact legacy K=3 behaviour)
    loss_w0, met_w0 = crit(
        logits, target, valid_objects=valid, valid_frame_mask=vf,
        corr_aux_dict=[_stage_from_leaves(leaves, hp, wp, K=K)], corr_aux_weight=0.0, return_metrics=True,
    )
    assert float(met_w0["loss_corr_aux"]) == 0.0
    assert abs(float(loss_w0.item()) - float(loss0.item())) <= 1e-6

    # (b) All propagation frames occluded: finite loss, zero corr term, finite grads (static-graph safe)
    tgt_occ = target.clone()
    tgt_occ[:, 1:] = 0.0
    leaves_o = _make_corr_leaves(dev, B, T, hp, wp, C, seed=95713)
    loss_o, met_o = crit(
        logits, tgt_occ, valid_objects=valid, valid_frame_mask=vf,
        corr_aux_dict=[_stage_from_leaves(leaves_o, hp, wp, K=K)], corr_aux_weight=CORR_W, return_metrics=True,
    )
    assert torch.isfinite(loss_o)
    assert float(met_o["loss_corr_aux"]) == 0.0
    loss_o.backward()
    for kk in ("q", "k", "pf_logit"):
        g = leaves_o[kk].grad
        assert g is not None and torch.isfinite(g).all(), kk

    # (c) #926 zero-OOB shape guards: wrong batch / time raise ValueError before any kernel launch
    with torch.no_grad():
        good = _stage_from_leaves(_make_corr_leaves(dev, B, T, hp, wp, C, seed=95714), hp, wp, K=K)
    bad_b = dict(good)
    bad_b["q"] = good["q"][: B * K - 1]
    with pytest.raises(ValueError, match="batch mismatch"):
        crit(logits, target, valid_objects=valid, corr_aux_dict=[bad_b], corr_aux_weight=CORR_W, return_metrics=False)
    bad_t = dict(good)
    bad_t["q"] = good["q"][:, : T - 1]
    with pytest.raises(ValueError, match="time mismatch"):
        crit(logits, target, valid_objects=valid, corr_aux_dict=[bad_t], corr_aux_weight=CORR_W, return_metrics=False)
    targets_bk = target.permute(0, 2, 1, 3, 4).reshape(B * K, T, 1, H, W)
    with pytest.raises(ValueError, match="valid_bk shape mismatch"):
        _prepare_mo_corr_aux([good], targets_bk, valid[:, :2], B, K)
    torch.cuda.synchronize(dev)

    # (d) Proto isolation: q/k/lse_col dropped by default, kept only with keep_proto_feats=True
    with torch.no_grad():
        stages = _prepare_mo_corr_aux([good], targets_bk, valid, B, K)
        stages_kp = _prepare_mo_corr_aux([good], targets_bk, valid, B, K, keep_proto_feats=True)
    assert len(stages) == 1 and "p_bwd" in stages[0] and "p_fwd" in stages[0]
    assert "q" not in stages[0] and "k" not in stages[0]
    assert stages[0]["p_bwd"].shape == (B * K, T, hp * wp)
    assert "q" in stages_kp[0] and "k" in stages_kp[0]
    # Padded slot (b=1, k=2) receives an all-zero backward-warp target -> p_bwd == 0
    assert float(stages[0]["p_bwd"].view(B, K, T, -1)[1, 2].abs().max().item()) == 0.0


# =============================================================================
# 3. E2E: real K=3 debug model corr_aux payload -> VOSMultiObjLossQ4 (0 unused params)
# =============================================================================


def _mo_debug_preset() -> str:
    preferred = [
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_mo_idbank_k3",
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_ic2_mo_idbank_k3",
    ]
    for p in preferred:
        if p in DEBUG_VOS_PRESETS:
            return p
    found = sorted(p for p in DEBUG_VOS_PRESETS if "mo_idbank" in p)
    if not found:
        pytest.skip("No multi-object debug preset available")
    return found[0]


def test_k3_corr_aux_e2e_debug_model_zero_unused_params() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(95721)
    preset = _mo_debug_preset()
    B, T, H, W, K = 2, 4, 128, 128, 3
    model = build_vos_model(preset, t_len=T, img_size=H, hyena_backend="triton", grad_checkpoint=False).to(dev)
    model.train()
    crit = make_vos_multi_obj_loss_q4(
        VOSLoss(loss_version="v2", corr_aux_weight=CORR_W, distractor_loss_weight=0.15), device=dev
    )

    frames = torch.randn((B, T, 3, H, W), device=dev, dtype=torch.bfloat16)
    valid_f = torch.ones((B, T), device=dev, dtype=torch.bool)
    prompt = torch.zeros((B, K, H, W), device=dev, dtype=torch.bfloat16)
    target = torch.zeros((B, T, K, H, W), device=dev)
    for k_i in range(K):
        y0 = 16 + k_i * 32
        prompt[:, k_i, y0 : y0 + 24, 24:72] = 1.0
        target[:, :, k_i, y0 : y0 + 24, 24:72] = 1.0
    valid_objects = torch.tensor([[True, True, True], [True, True, False]], device=dev)
    prompt[1, 2].zero_()
    target[1, :, 2].zero_()
    present_k = (target.sum(dim=(-2, -1)) > 0.5) & valid_f.unsqueeze(-1) & valid_objects.unsqueeze(1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(frames, prompt, return_aux=True, valid_objects=valid_objects)
        corr = out.get("corr_aux")
        assert corr is not None and len(corr) > 0
        extra: dict[str, Any] = {}
        if out.get("unc_logits") is not None:
            extra["unc_logits"] = out["unc_logits"]
            extra["unc_weight"] = 0.15
        if out.get("pass1_mask_logits_s4") is not None:
            extra["pass1_mask_logits_s4"] = out["pass1_mask_logits_s4"]
            extra["pass1_aux_weight"] = 0.25
        loss, met = crit(
            out["mask_logits"],
            target,
            occ_logits=out.get("occ_logits"),
            valid_frame_mask=valid_f,
            aux_mask_logits=out.get("aux_mask_logits"),
            valid_objects=valid_objects,
            present_masks_k=present_k,
            pred_iou=out.get("pred_iou"),
            pred_occ=out.get("pred_occ"),
            corr_aux_dict=corr,
            corr_aux_weight=CORR_W,
            return_metrics=True,
            **extra,
        )
    assert torch.isfinite(loss)
    assert float(met["loss_corr_aux"]) > 0.0, "K=3 corr_aux must be active end-to-end"
    loss.backward()
    torch.cuda.synchronize(dev)
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"[{preset}] unused params with K=3 corr_aux: {unused}"
    nonfinite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not nonfinite, f"[{preset}] non-finite grads with K=3 corr_aux: {nonfinite}"


# =============================================================================
# 4. Muon super-bucket fused BF16 send_buf writeback (bit-exact, CUDAGraph, multi-group)
# =============================================================================


class _FakeSendBufSharding:
    """Minimal `get_send_buf_and_offsets` provider with contiguous per-param BF16 offsets."""

    def __init__(self, params: list[nn.Parameter], *, cover: bool = True) -> None:
        self.offsets: dict[int, int] = {}
        off = 0
        for p in params:
            self.offsets[id(p)] = off
            off += p.numel()
        dev = params[0].device
        self.send_buf = torch.zeros(off, device=dev, dtype=torch.bfloat16)
        self.cover = bool(cover)
        self.calls = 0

    def get_send_buf_and_offsets(
        self, phase: str, params: list[nn.Parameter], *, comm_dtype: torch.dtype = torch.bfloat16
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        self.calls += 1
        offs = torch.tensor([self.offsets[id(p)] for p in params], device=self.send_buf.device, dtype=torch.int64)
        return self.send_buf, offs, self.cover


def _sb_inits(dev: torch.device) -> list[torch.Tensor]:
    return [
        torch.randn((64, 128), device=dev) * 0.05,
        torch.randn((128, 64), device=dev) * 0.05,
        torch.randn((128, 64, 3, 3), device=dev).contiguous(memory_format=torch.channels_last) * 0.05,
        torch.randn((64, 192, 3, 3), device=dev).contiguous(memory_format=torch.channels_last) * 0.05,
        torch.randn((256, 441), device=dev) * 0.05,
        torch.randn((384, 192), device=dev) * 0.05,
        torch.randn((1792, 454), device=dev) * 0.05,
        torch.randn((16, 8, 3, 3, 3), device=dev).contiguous(memory_format=torch.channels_last_3d) * 0.05,
    ]


def _grad_like(t: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    g = torch.randn(t.shape, device=t.device, generator=gen) * 0.03
    if t.ndim == 4 and t.is_contiguous(memory_format=torch.channels_last):
        g = g.contiguous(memory_format=torch.channels_last)
    elif t.ndim == 5 and t.is_contiguous(memory_format=torch.channels_last_3d):
        g = g.contiguous(memory_format=torch.channels_last_3d)
    return g


@pytest.mark.parametrize("multi_group", [False, True])
@pytest.mark.parametrize("profile", [False, True])
def test_muon_superbucket_fused_sendbuf_bit_exact(multi_group: bool, profile: bool) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(95731)
    inits = _sb_inits(dev)
    # FP32 NS + cautious_wd=False: Muon NS is only deterministic to ~1e-7 across optimizer instances,
    # and CWD's discontinuous I[u*p>0] boundary would amplify that noise to ~1e-5. The writeback itself
    # is checked bit-exactly against bf16(param) below.
    kw: dict[str, Any] = dict(
        lr=1e-2, momentum=0.95, beta2=0.95, nesterov=True, weight_decay=0.06, ns_steps=5,
        ns_mode="polar_express", scale_mode="mup_okls", mup_gamma=0.5, cautious_wd=False,
        adamc_wd=True, max_padded_buckets=4, use_cudagraph=True, profile_timings=profile, use_bf16_ns=False,
    )

    def _groups(ps: list[nn.Parameter]) -> list[dict[str, Any]] | list[nn.Parameter]:
        if not multi_group:
            return ps
        return [{"params": ps[:4], "lr": 1e-2}, {"params": ps[4:], "lr": 1.5e-2, "weight_decay": 0.03}]

    p_ref = [nn.Parameter(t.clone()) for t in inits]
    p_sb = [nn.Parameter(t.clone()) for t in inits]
    p_part = [nn.Parameter(t.clone()) for t in inits]
    o_ref = NorMuonOptimizer(_groups(p_ref), **kw)
    o_sb = NorMuonOptimizer(_groups(p_sb), **kw)
    o_part = NorMuonOptimizer(_groups(p_part), **kw)
    fake = _FakeSendBufSharding(p_sb, cover=True)
    fake_part = _FakeSendBufSharding(p_part, cover=False)
    o_sb.set_fused_sendbuf(fake, phase="aux_conv")
    o_part.set_fused_sendbuf(fake_part, phase="aux_conv")

    # Static grad buffers (DDP gradient_as_bucket_view=True) so CUDAGraph replay is exercised
    g_ref = [torch.zeros_like(p) for p in p_ref]
    g_sb = [torch.zeros_like(p) for p in p_sb]
    g_part = [torch.zeros_like(p) for p in p_part]
    for ps, gs in ((p_ref, g_ref), (p_sb, g_sb), (p_part, g_part)):
        for p, g in zip(ps, gs):
            p.grad = g

    gen = torch.Generator(device=dev).manual_seed(95732)
    for step in range(8):
        lr_scale = 1.0 - 0.05 * step
        for o in (o_ref, o_sb, o_part):
            for gi, grp in enumerate(o.param_groups):
                grp["lr"] = (1e-2 if gi == 0 else 1.5e-2) * lr_scale
        for i, t in enumerate(inits):
            g = _grad_like(t, gen)
            g_ref[i].copy_(g)
            g_sb[i].copy_(g)
            g_part[i].copy_(g)
        o_ref.step()
        o_sb.step()
        o_part.step()
        torch.cuda.synchronize(dev)
        assert o_sb._sendbuf_packed_this_step is True, f"step={step}: super-bucket send_buf not packed"
        assert o_part._sendbuf_packed_this_step is False
        assert o_ref._sendbuf_packed_this_step is False
        for p_r, p_s, p_p in zip(p_ref, p_sb, p_part):
            d_s = float((p_s.detach() - p_r.detach()).abs().max().item())
            d_p = float((p_p.detach() - p_r.detach()).abs().max().item())
            assert d_s <= 5e-7, f"step={step}: fused writeback changed the update by {d_s:.3e}"
            assert d_p <= 5e-7, f"step={step}: partial-cover path changed the update by {d_p:.3e}"
        for p in p_sb:
            off = fake.offsets[id(p)]
            sb_slice = fake.send_buf[off : off + p.numel()]
            assert torch.equal(sb_slice, _flat_storage_view(p.detach()).to(torch.bfloat16)), (
                f"step={step}: send_buf mismatch for shape {tuple(p.shape)}"
            )
    assert float(fake_part.send_buf.abs().max().item()) == 0.0

    plan_key = -1 if multi_group else 0
    plan = o_sb._group_plans[plan_key]
    assert plan.super_buckets and plan.sb_cg_packed_sendbuf is True
    assert plan.cg_capture_count == 1, f"expected exactly 1 CUDAGraph capture, got {plan.cg_capture_count}"


class _TinyVOS(BaseVOSModel):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
        )
        self.blocks = nn.ModuleList(
            [
                VOSHybridBlock(d_model=128, d_ff=256, kind="A", l_cache=(4, 8, 8), mlp_type="relu2", head_dim=32)
                for _ in range(2)
            ]
        )
        self.mid_corr_block = nn.Module()
        self.mid_corr_block.proj = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)
        self.decoder = nn.Module()
        self.decoder.fuse_s4 = nn.Conv2d(128, 96, kernel_size=3, padding=1, bias=False)
        self.decoder.fuse_s2 = nn.Conv2d(96, 64, kernel_size=1, bias=False)

    def iter_matrix_blocks(self):
        for i, blk in enumerate(self.blocks):
            yield i, f"blocks.{i}", blk


def test_hybrid_post_aux_conv_superbucket_sendbuf_packed_end_to_end() -> None:
    """Default `aux_conv_max_padded_buckets=4` post_aux_conv_opt now register-fuses its ZeRO-1 BF16 send_buf."""
    dev = torch.device("cuda")
    torch.manual_seed(95741)
    model = _TinyVOS().to(dev)
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            mod.weight.data = mod.weight.data.contiguous(memory_format=torch.channels_last)
    m_ref = copy.deepcopy(model)

    def _build(m: nn.Module) -> tuple[Any, Any]:
        part = partition_vos_model(m)
        sh = build_sharding_plan(part.matrix_params, rank=0, world_size=2)
        opt = create_optimizer(
            "hyb_norokls_normuon_v3", part, sharding=sh, lr=2e-2, aux_lr=1e-3, weight_decay=0.02,
            embed_weight_decay=0.01, betas=(0.9, 0.9482), eps=1e-8, shard_optimizer=True,
            kwargs={
                "split_aux_conv_pre_post": True, "aux_conv_use_cudagraph": True, "use_cudagraph": True,
                "mlp_use_cudagraph": True, "aux_use_cudagraph": False, "profile_timings": False,
                "refresh_freq": 24, "staggered_refresh": True, "bg_staggered_refresh": True,
            },
        )

        def _fake_ag(dst: torch.Tensor, src: torch.Tensor, _grp: Any, _async: bool) -> Any:
            class _Done:
                def wait(self) -> None:
                    return None

            n = src.numel()
            dst.view(-1)[:n].copy_(src.view(-1))
            dst.view(-1)[n : 2 * n].copy_(src.view(-1))
            return _Done()

        sp = enable_optimizer_speedups(
            opt, sh, enable_mlp_cudagraph=True, enable_dual_stream=True, enable_bf16_pipelined_sync=True,
            default_comm_dtype=torch.bfloat16, all_gather_op=_fake_ag,
        )
        opt.sharding = sp
        return opt, sp

    opt, sp = _build(model)
    opt_ref, sp_ref = _build(m_ref)
    pa = opt.aux_opt.post_aux_conv_opt
    assert pa is not None and pa.max_padded_buckets > 0, "test expects the default super-bucket post_aux path"
    pa_ref = opt_ref.aux_opt.post_aux_conv_opt
    pa_ref.set_fused_sendbuf(None)  # reference: unfused (separate Triton pack before AG #3)
    ema = ShardedPowerModelEMA(model, sigmas=[0.015], update_every=1, sharding=sp, shard_ema=True)
    ema_ref = ShardedPowerModelEMA(m_ref, sigmas=[0.015], update_every=1, sharding=sp_ref, shard_ema=True)

    gen = torch.Generator(device=dev).manual_seed(95742)
    for step in range(1, 9):
        grads = [_grad_like(p.detach(), gen) * 0.5 for p in model.parameters()]
        for m, o, e in ((model, opt, ema), (m_ref, opt_ref, ema_ref)):
            o.launch_pending_bg_refresh()
            for p, g in zip(m.parameters(), grads):
                p.grad = g.clone().contiguous(memory_format=torch.channels_last) if p.ndim == 4 else g.clone()
            res = o.step_async(defer_trunk_wait=step >= 3, ema=e, ema_step=step, ema_progress=step / 20.0)
            if step >= 3:
                o.wait_trunk_ready(zero_matrix_grads=True)
                o.zero_grad_aux_only(set_to_none=True)
            res()
        torch.cuda.synchronize(dev)
        assert pa._sendbuf_packed_this_step is True, f"step={step}: post_aux super-bucket send_buf not packed"
        assert pa_ref._sendbuf_packed_this_step is False

    # BF16 NS / OKLS are not bitwise run-to-run deterministic across optimizer instances (~1e-4 drift),
    # so trajectories match only loosely; the send_buf contents are checked bit-exactly below.
    max_w = max(float((a - b).abs().max().item()) for a, b in zip(model.parameters(), m_ref.parameters()))
    assert max_w <= 1e-3, f"fused vs unfused post_aux send_buf weight diff={max_w}"
    plan_aux = sp._get_bf16_phase_plan("aux_conv")
    assert plan_aux is not None
    for p in pa.param_groups[0]["params"]:
        off = plan_aux.local_offsets.get(id(p))
        if off is None:
            continue
        sb_slice = plan_aux.send_buf[off : off + p.numel()]
        assert torch.equal(sb_slice, _flat_storage_view(p.detach()).to(torch.bfloat16))
    opt.close()
    opt_ref.close()
