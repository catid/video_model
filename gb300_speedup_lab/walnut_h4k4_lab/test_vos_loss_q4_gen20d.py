"""Comprehensive verification & sm_103a zero-spill audit for `VOSLossQ4Gen20D` (`L0–L4`)."""

from __future__ import annotations

import argparse
import itertools
import math
import os
import re
import socket
import subprocess
import sys
import time
from typing import Any

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:
    class _MiniApprox:
        def __init__(self, expected: float, rel: float = 1e-6, abs: float = 1e-12) -> None:
            self.expected = float(expected)
            self.rel = rel
            self.abs = abs

        def __eq__(self, other: object) -> bool:
            v = float(other)  # type: ignore[arg-type]
            tol = max(self.abs, self.rel * abs(self.expected))
            return abs(v - self.expected) <= tol

        def __repr__(self) -> str:
            return f"approx({self.expected})"

    class _MiniMark:
        @staticmethod
        def skipif(cond: bool, reason: str = ""):
            def _dec(fn):
                fn._skip = bool(cond)
                fn._skip_reason = reason
                return fn
            return _dec

        @staticmethod
        def parametrize(argnames: str, argvalues: list[Any]):
            names = [n.strip() for n in argnames.split(",") if n.strip()]
            def _dec(fn):
                prev = getattr(fn, "_params", [])
                fn._params = [(names, list(argvalues))] + prev
                return fn
            return _dec

    class _MiniPytest:
        mark = _MiniMark()
        approx = staticmethod(_MiniApprox)

    pytest = _MiniPytest()  # type: ignore[assignment]

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from second_opt.vos.loss_kernels_q4 import VOSLossQ4
from second_opt.vos.metrics import VOSLoss

from gb300_speedup_lab.walnut_h4k4_lab import vos_loss_q4_gen20d as g20d
from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import (
    Gen20DLossConfig,
    VOSLossQ4Gen20D,
    make_vos_loss_q4_gen20d,
    patch_vos_loss_q4_gen20d,
    unpatch_vos_loss_q4_gen20d,
    vos_loss_gen20d_pytorch_ref,
)

NEED_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_base_vos_loss(**overrides: Any) -> VOSLoss:
    kw: dict[str, Any] = dict(
        loss_version="v2",
        ohem_weight=1.0,
        ohem_top_frac=0.25,
        ohem_min_pixels=64,
        ohem_pos_weight=1.5,
        boundary_weight=0.25,
        boundary_radius=2,
        ohem_label_smoothing=0.0,
        lovasz_weight=0.30,
        lovasz_num_points=4096,
        lovasz_error_ordered=True,
        tversky_weight=0.75,
        tversky_alpha=0.40,
        tversky_beta=0.60,
        boundary_tversky_weight=0.10,
        dice_eps=1.0,
        empty_max_logit_weight=0.30,
        empty_max_logit_margin=1.0,
        empty_topk_pixels=64,
        joint_empty_weight=0.15,
        occ_weight=0.50,
        occ_pos_weight=0.75,
        occ_focal_gamma=1.5,
        scale_area_beta=0.35,
        scale_area_ref=0.05,
        scale_area_min=0.002,
        scale_area_max=3.0,
        prompt_recon_weight=0.20,
        pass1_aux_weight=0.20,
        unc_weight=0.15,
        aux_weight=0.25,
        aux_native_res=True,
    )
    kw.update(overrides)
    return VOSLoss(**kw)


def _make_synthetic_batch(
    bsz: int = 2,
    t_len: int = 6,
    h: int = 64,
    w: int = 64,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
    with_ignore: bool = True,
    with_void255_frame: bool = False,
    with_absent: bool = True,
    with_valid_mask: bool = True,
    with_sample_weights: bool = True,
    with_occ: bool = True,
    with_pass1_s4: bool = False,
    with_unc: bool = False,
    with_distractor: bool = False,
    with_aux: bool = False,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = (torch.randn((bsz, t_len, 1, h, w), generator=g) * 1.8).to(device=device, dtype=dtype)
    targets = torch.zeros((bsz, t_len, 1, h, w), dtype=torch.float32)

    yy = torch.arange(h).view(h, 1).float()
    xx = torch.arange(w).view(1, w).float()
    for b in range(bsz):
        for t in range(t_len):
            if with_absent and t >= 1 and ((b + t) % 3 == 0):
                continue
            cy = h * (0.3 + 0.4 * ((b * 7 + t * 3) % 5) / 4.0)
            cx = w * (0.3 + 0.4 * ((b * 5 + t * 11) % 5) / 4.0)
            r = min(h, w) * (0.14 + 0.12 * ((b + t) % 3) / 2.0)
            mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r * r)
            targets[b, t, 0] = mask.float()

    targets = targets.to(device=device)

    ign: torch.Tensor | None = None
    if with_ignore or with_void255_frame:
        ign = torch.zeros((bsz, t_len, 1, h, w), dtype=torch.float32)
        if with_ignore:
            ign[:, :, :, :4, :4] = 1.0
            ign[:, :, :, -3:, -5:] = 1.0
        if with_void255_frame and t_len > 2:
            # Make frame (0, 2) 100% void_255 (all ignored, valid_frame_mask=1, gt_vis=0)
            ign[0, 2, 0].fill_(1.0)
            targets[0, 2, 0].zero_()
        ign = ign.to(device=device)

    vf: torch.Tensor | None = None
    if with_valid_mask:
        vf = torch.ones((bsz, t_len), dtype=torch.float32)
        if bsz > 1 and t_len > 3:
            vf[bsz - 1, t_len - 1] = 0.0
        vf = vf.to(device=device)

    sw: torch.Tensor | None = None
    if with_sample_weights:
        sw = torch.linspace(0.7, 1.4, bsz, dtype=torch.float32).to(device=device)

    occ: torch.Tensor | None = None
    if with_occ:
        occ = (torch.randn((bsz, t_len, 1), generator=g) * 1.5).to(device=device, dtype=dtype)

    pass1_s4: torch.Tensor | None = None
    if with_pass1_s4:
        pass1_s4 = (torch.randn((bsz, t_len, 1, max(4, h // 4), max(4, w // 4)), generator=g) * 1.4).to(
            device=device, dtype=dtype
        )

    unc: torch.Tensor | None = None
    if with_unc:
        unc = (torch.randn((bsz, t_len, 1, max(4, h // 4), max(4, w // 4)), generator=g) * 1.2).to(
            device=device, dtype=dtype
        )

    dist_m: torch.Tensor | None = None
    if with_distractor:
        dist_m = torch.zeros((bsz, t_len, 1, h, w), dtype=torch.bool)
        dist_m[:, 1:, 0, h // 2 : min(h, h // 2 + 12), w // 2 : min(w, w // 2 + 12)] = True
        dist_m = dist_m.to(device=device)

    aux: list[torch.Tensor] | None = None
    if with_aux:
        aux = [
            (torch.randn((bsz, t_len, 1, max(8, h // 2), max(8, w // 2)), generator=g) * 1.3).to(
                device=device, dtype=dtype
            ),
            (torch.randn((bsz, t_len, 1, h, w), generator=g) * 1.3).to(device=device, dtype=dtype),
        ]

    return {
        "mask_logits": logits,
        "target_masks": targets,
        "occ_logits": occ,
        "valid_frame_mask": vf,
        "ignore_pixel_mask": ign,
        "sample_weights": sw,
        "pass1_mask_logits_s4": pass1_s4,
        "unc_logits": unc,
        "distractor_mask": dist_m,
        "aux_mask_logits": aux,
    }


def _assert_close_ohem_ties(g: torch.Tensor, g_ref: torch.Tensor, n_frames: int, tol: float = 5.0e-5) -> None:
    """Grad parity vs hard-topk ref allowing Q4's inherited radix-select cutoff-bin tie interpolation.

    Stock `VOSLossQ4` (and bit-identically Gen 20D) resolves the OHEM top-k cutoff via a 2-level 1024-bin
    histogram + alpha-weighted tie bin, so the few pixels straddling the exact cutoff receive a fractional
    gradient instead of the ref's hard 0/1 selection. Every other pixel must match to `tol`.
    """
    d = (g.float() - g_ref.float()).abs()
    n_bad = int((d > tol).sum().item())
    assert n_bad <= 2 * max(1, n_frames), f"{n_bad} pixels exceed {tol} (allowed {2 * max(1, n_frames)} cutoff ties)"
    assert d.mean().item() < 2.0e-6, f"mean abs grad diff {d.mean().item():.3e} too large"
    assert d.max().item() < 1.0e-3, f"max abs grad diff {d.max().item():.3e} too large"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# 1. CPU Hygiene, Patcher, Sbank Alignment, #1891 FakeTensor, & 2-Rank DDP
# ---------------------------------------------------------------------------
def test_zero_forbidden_imports_and_patcher_roundtrip() -> None:
    src_path = os.path.abspath(g20d.__file__)
    with open(src_path, "r", encoding="utf-8") as f:
        src = f.read()
    for forbidden in ("subquadratic_ops_torch", "apache_tvm_ffi", "tvm_ffi", "warp_lang", "import warp"):
        assert forbidden not in src, f"Forbidden token {forbidden!r} found in {src_path}"

    base = _make_base_vos_loss()
    cfg = Gen20DLossConfig(
        empty_softcap_tau=3.5,
        occ_focal_gamma_neg=0.5,
        asl_focal_weight=8.0,
        occ_mode="ia_bce",
        tversky_gamma=1.33,
        lovasz_error_ordered=False,
    )
    wrapped = patch_vos_loss_q4_gen20d(base, config=cfg, device="cpu")
    assert isinstance(wrapped, VOSLossQ4Gen20D)
    assert wrapped.occ_mode == "ia_bce"
    assert wrapped.lovasz_error_ordered is False
    restored = unpatch_vos_loss_q4_gen20d(wrapped)
    assert restored is base


def test_sbank_alignment_and_coupled_defaults() -> None:
    base = _make_base_vos_loss(occ_focal_gamma=1.5, tversky_alpha=0.4, tversky_beta=0.6)
    crit = VOSLossQ4Gen20D(base, device="cpu", ohem_weight=0.0, asl_focal_weight=12.0)

    assert crit._buf_sbank.shape == (len(g20d._SBANK_FIELDS), 4)
    assert crit._enable_ohem is False
    assert crit._enable_asl is True
    assert crit._py_scalars["ohem_weight"] == 0.0
    assert float(crit._buf_sbank[g20d._SBANK_INDEX["ohem_weight"], 0]) == 0.0

    # Coupled defaults track parent mutations until explicitly decoupled
    assert crit._py_scalars["occ_focal_gamma_neg"] == pytest.approx(1.5)
    assert crit._py_scalars["boundary_tversky_alpha"] == pytest.approx(0.4)
    assert crit._py_scalars["boundary_tversky_beta"] == pytest.approx(0.6)
    assert crit._py_scalars["boundary_tversky_gamma"] == pytest.approx(1.0)

    crit.set_occ_focal_gamma(2.0)
    crit.tversky_alpha = 0.35
    crit.set_tversky_gamma(1.33)
    assert crit._py_scalars["occ_focal_gamma_neg"] == pytest.approx(2.0)
    assert float(crit._buf_sbank[g20d._SBANK_INDEX["occ_focal_gamma_neg"], 0]) == pytest.approx(2.0)
    assert crit._py_scalars["boundary_tversky_alpha"] == pytest.approx(0.35)
    assert float(crit._buf_sbank[g20d._SBANK_INDEX["boundary_tversky_alpha"], 0]) == pytest.approx(0.35)
    assert crit._py_scalars["boundary_tversky_gamma"] == pytest.approx(1.33)
    assert float(crit._buf_sbank[g20d._SBANK_INDEX["boundary_tversky_gamma"], 0]) == pytest.approx(1.33)

    # Explicit override decouples child
    crit.set_occ_focal_gamma_neg(0.5)
    crit.set_occ_focal_gamma(1.25)
    assert crit._py_scalars["occ_focal_gamma_neg"] == pytest.approx(0.5)
    assert float(crit._buf_sbank[g20d._SBANK_INDEX["occ_focal_gamma_neg"], 0]) == pytest.approx(0.5)

    # Non-finite or <= 0 tau normalizes to 0.0
    for bad_tau in (0.0, -2.5, float("inf"), float("-inf"), float("nan")):
        crit.set_empty_softcap_tau(bad_tau)
        assert crit._py_scalars["empty_softcap_tau"] == 0.0
        assert float(crit._buf_sbank[g20d._SBANK_INDEX["empty_softcap_tau"], 0]) == 0.0


def test_fake_tensor_cuda1_zero_sigabrt_1891() -> None:
    """#1891 regression gate: FakeTensor(device='cuda:1', requires_grad=True) must never SIGABRT."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    base = _make_base_vos_loss(lovasz_weight=0.3, distractor_loss_weight=0.1)
    with FakeTensorMode():
        dev = torch.device("cuda:1")
        crit = VOSLossQ4Gen20D(
            base,
            device=dev,
            distractor_topk_pixels=32,
            distractor_topk_blend=0.5,
            empty_softcap_tau=3.5,
            occ_focal_gamma_neg=0.5,
            asl_focal_weight=8.0,
            asl_margin_neg=0.05,
            asl_poly1_eps=0.5,
            occ_mode="ia_bce",
            tversky_gamma=1.33,
            lovasz_error_ordered=False,
        )
        z = torch.randn((2, 4, 1, 32, 32), device=dev, dtype=torch.bfloat16, requires_grad=True)
        y = torch.zeros((2, 4, 1, 32, 32), device=dev, dtype=torch.float32)
        occ = torch.randn((2, 4, 1), device=dev, dtype=torch.bfloat16, requires_grad=True)
        ign = torch.zeros((2, 4, 1, 32, 32), device=dev, dtype=torch.float32)
        p1 = torch.randn((2, 4, 1, 8, 8), device=dev, dtype=torch.bfloat16, requires_grad=True)
        ul = torch.randn((2, 4, 1, 8, 8), device=dev, dtype=torch.bfloat16, requires_grad=True)
        dm = torch.zeros((2, 4, 1, 32, 32), device=dev, dtype=torch.bool)
        loss, _ = crit(
            z, y, occ_logits=occ, ignore_pixel_mask=ign,
            pass1_mask_logits_s4=p1, unc_logits=ul, distractor_mask=dm,
            return_metrics=False,
        )
        assert loss.shape == ()
        if torch.cuda.is_available():
            loss.backward()
            assert z.grad is not None and z.grad.shape == z.shape
            assert occ.grad is not None and occ.grad.shape == occ.shape
            assert p1.grad is not None and p1.grad.shape == p1.shape
            assert ul.grad is not None and ul.grad.shape == ul.shape


def _ddp_2rank_worker(rank: int, world_size: int, port: int, payload: dict[str, Any], out_q: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        base = _make_base_vos_loss(
            lovasz_weight=0.0,
            prompt_recon_weight=0.25,
            pass1_aux_weight=0.20,
            unc_weight=0.0,
            aux_weight=0.0,
            ohem_top_frac=1.0,
            ohem_min_pixels=1,
            boundary_weight=0.25,
            boundary_tversky_weight=0.15,
        )
        crit = VOSLossQ4Gen20D(
            base,
            device="cpu",
            sync_ddp_denoms=True,
            occ_guard_has_vp=True,
            ohem_visible_only=True,
            empty_softcap_tau=3.5,
            occ_focal_gamma_neg=0.5,
            asl_focal_weight=6.0,
            asl_margin_neg=0.05,
            asl_poly1_eps=0.5,
            occ_mode="ia_bce",
            boundary_tversky_alpha=0.5,
            boundary_tversky_beta=0.5,
            tversky_gamma=1.33,
        )
        sl = slice(rank * 2, (rank + 1) * 2)
        z = payload["z"][sl].clone().requires_grad_(True)
        occ = payload["occ"][sl].clone().requires_grad_(True)
        p1 = payload["p1"][sl].clone().requires_grad_(True)
        loss, _ = crit(
            z,
            payload["y"][sl],
            occ_logits=occ,
            valid_frame_mask=payload["vf"][sl],
            ignore_pixel_mask=payload["ign"][sl],
            sample_weights=payload["sw"][sl],
            pass1_mask_logits_s4=p1,
            return_metrics=False,
        )
        loss.backward()
        # Simulate DDP gradient average across ranks (divide by world_size; pass numpy to avoid closed-fd race)
        out_q.put((
            rank,
            float(loss.detach()) / world_size,
            (z.grad.detach() / world_size).numpy(),
            (occ.grad.detach() / world_size).numpy(),
            (p1.grad.detach() / world_size).numpy(),
        ))
    finally:
        dist.destroy_process_group()


def test_l0_ddp_2rank_gloo_exact_parity() -> None:
    """Real 2-rank gloo DDP with heavily imbalanced ranks matches combined 2x batch to <1e-5."""
    B_tot, T, H, W = 4, 5, 32, 32
    g = torch.Generator().manual_seed(123)
    z_all = torch.randn((B_tot, T, 1, H, W), generator=g) * 1.4
    occ_all = torch.randn((B_tot, T, 1), generator=g) * 1.2
    p1_all = torch.randn((B_tot, T, 1, 8, 8), generator=g) * 1.2
    y_all = torch.zeros((B_tot, T, 1, H, W))
    # Rank 0 (b=0,1): ONLY 1 visible frame out of 8 prop frames (heavy imbalance!)
    y_all[0, 0, 0, 8:20, 8:20] = 1.0
    y_all[0, 1, 0, 10:22, 10:22] = 1.0
    # Rank 1 (b=2,3): 7 visible frames out of 8 prop frames
    for b in (2, 3):
        for t in range(T):
            if not (b == 3 and t == 4):
                y_all[b, t, 0, 6:18, 6:18] = 1.0
    ign_all = torch.zeros((B_tot, T, 1, H, W))
    ign_all[1, 2, 0].fill_(1.0)  # 100%-void_255 frame on Rank 0!
    ign_all[2, 3, 0, :4, :4] = 1.0
    vf_all = torch.ones((B_tot, T))
    vf_all[1, 4] = 0.0
    sw_all = torch.tensor([0.8, 1.3, 0.9, 1.5])

    # Combined single-rank exact reference
    base = _make_base_vos_loss(
        lovasz_weight=0.0, prompt_recon_weight=0.25, pass1_aux_weight=0.20,
        unc_weight=0.0, aux_weight=0.0, ohem_top_frac=1.0, ohem_min_pixels=1,
        boundary_weight=0.25, boundary_tversky_weight=0.15,
    )
    crit_comb = VOSLossQ4Gen20D(
        base, device="cpu", sync_ddp_denoms=False, occ_guard_has_vp=True,
        ohem_visible_only=True, empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5,
        asl_focal_weight=6.0, asl_margin_neg=0.05, asl_poly1_eps=0.5,
        occ_mode="ia_bce", boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5, tversky_gamma=1.33,
    )
    z_c = z_all.clone().requires_grad_(True)
    occ_c = occ_all.clone().requires_grad_(True)
    p1_c = p1_all.clone().requires_grad_(True)
    loss_c, _ = crit_comb(
        z_c, y_all, occ_logits=occ_c, valid_frame_mask=vf_all,
        ignore_pixel_mask=ign_all, sample_weights=sw_all, pass1_mask_logits_s4=p1_c,
        return_metrics=False,
    )
    loss_c.backward()

    # Spawn 2 gloo ranks
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    port = _find_free_port()
    payload = {"z": z_all, "y": y_all, "occ": occ_all, "p1": p1_all, "vf": vf_all, "ign": ign_all, "sw": sw_all}
    mp.spawn(_ddp_2rank_worker, args=(2, port, payload, out_q), nprocs=2, join=True)
    res = [out_q.get(), out_q.get()]
    res.sort(key=lambda x: x[0])

    loss_ddp = res[0][1] + res[1][1]
    gz_ddp = torch.cat([torch.from_numpy(res[0][2]), torch.from_numpy(res[1][2])], dim=0)
    gocc_ddp = torch.cat([torch.from_numpy(res[0][3]), torch.from_numpy(res[1][3])], dim=0)
    gp1_ddp = torch.cat([torch.from_numpy(res[0][4]), torch.from_numpy(res[1][4])], dim=0)

    assert abs(loss_ddp - float(loss_c.detach())) < 1.0e-5
    assert (gz_ddp - z_c.grad).abs().max().item() < 1.0e-5
    assert (gocc_ddp - occ_c.grad).abs().max().item() < 1.0e-5
    assert (gp1_ddp - p1_c.grad).abs().max().item() < 1.0e-5
    # Verify 100%-void frame on Rank 0 got EXACT 0 occ grad!
    assert float(gocc_ddp[1, 2, 0].abs()) == 0.0


# ---------------------------------------------------------------------------
# 2. GPU Exact Parity vs Stock `VOSLossQ4` & Independent `vos_loss_gen20d_pytorch_ref`
# ---------------------------------------------------------------------------
@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_baseline_parity_vs_stock_vos_loss_q4(dtype: torch.dtype) -> None:
    """Gen 20D with defaults + `occ_guard_has_vp=False` matches stock `VOSLossQ4` tightly."""
    base = _make_base_vos_loss(
        distractor_loss_weight=0.15,
        ohem_label_smoothing=0.02,
    )
    q4 = VOSLossQ4(
        base, device="cuda", fixed_lovasz_seed=True, lovasz_seed=777,
        distractor_topk_pixels=32, distractor_topk_blend=0.5,
    )
    g20 = VOSLossQ4Gen20D(
        base, device="cuda", fixed_lovasz_seed=True, lovasz_seed=777,
        distractor_topk_pixels=32, distractor_topk_blend=0.5,
        occ_guard_has_vp=False, sync_ddp_denoms=False,
    )

    batch = _make_synthetic_batch(
        2, 6, 64, 64, device="cuda", dtype=dtype, seed=11,
        with_ignore=True, with_absent=True, with_valid_mask=True, with_sample_weights=True,
        with_occ=True, with_pass1_s4=True, with_unc=True, with_distractor=True, with_aux=True,
    )

    def _run(crit: nn.Module):
        z = batch["mask_logits"].clone().requires_grad_(True)
        occ = batch["occ_logits"].clone().requires_grad_(True)
        p1 = batch["pass1_mask_logits_s4"].clone().requires_grad_(True)
        ul = batch["unc_logits"].clone().requires_grad_(True)
        aux = [a.clone().requires_grad_(True) for a in batch["aux_mask_logits"]]
        loss, metrics = crit(
            z, batch["target_masks"], occ_logits=occ,
            valid_frame_mask=batch["valid_frame_mask"],
            ignore_pixel_mask=batch["ignore_pixel_mask"],
            sample_weights=batch["sample_weights"],
            pass1_mask_logits_s4=p1, unc_logits=ul,
            distractor_mask=batch["distractor_mask"],
            aux_mask_logits=aux, return_metrics=True,
        )
        loss.backward()
        return loss.detach(), metrics, z.grad.float(), occ.grad.float(), p1.grad.float(), ul.grad.float(), [a.grad.float() for a in aux]

    l_q4, m_q4, gz_q4, go_q4, gp1_q4, gul_q4, gaux_q4 = _run(q4)
    l_g20, m_g20, gz_g20, go_g20, gp1_g20, gul_g20, gaux_g20 = _run(g20)

    tol_l = 1.0e-5 if dtype == torch.float32 else 2.0e-4
    tol_g = 1.0e-5 if dtype == torch.float32 else 5.0e-4
    assert abs(float(l_q4) - float(l_g20)) < tol_l
    for k in ("loss_ohem_bce", "loss_lovasz", "loss_tversky", "loss_bd_tversky", "loss_empty", "loss_joint_empty", "loss_occ", "loss_distractor", "loss_pass1_s4", "loss_unc", "loss_recon", "loss_aux"):
        assert abs(m_q4[k] - m_g20[k]) < tol_l, f"Metric {k} mismatch: {m_q4[k]} vs {m_g20[k]}"
    assert (gz_q4 - gz_g20).abs().max().item() < tol_g
    assert (go_q4 - go_g20).abs().max().item() < tol_g
    assert (gp1_q4 - gp1_g20).abs().max().item() < tol_g
    assert (gul_q4 - gul_g20).abs().max().item() < tol_g
    for a1, a2 in zip(gaux_q4, gaux_g20):
        assert (a1 - a2).abs().max().item() < tol_g


@NEED_CUDA
@pytest.mark.parametrize("occ_mode", ["focal_bce", "ia_bce", "vfl"])
def test_l0_occ_has_vp_guard_eliminates_void255_leak(occ_mode: str) -> None:
    """100%-void_255 frame gets EXACT 0 occ gradient when `occ_guard_has_vp=True`."""
    base = _make_base_vos_loss(
        lovasz_weight=0.0, joint_empty_weight=0.0, prompt_recon_weight=0.0,
        pass1_aux_weight=0.0, unc_weight=0.0, aux_weight=0.0,
    )
    batch = _make_synthetic_batch(
        2, 5, 48, 48, device="cuda", dtype=torch.float32, seed=21,
        with_ignore=True, with_void255_frame=True, with_absent=True, with_occ=True,
    )
    # Leak present when guard is disabled
    c_off = VOSLossQ4Gen20D(base, device="cuda", occ_mode=occ_mode, occ_guard_has_vp=False)
    o_off = batch["occ_logits"].clone().requires_grad_(True)
    l_off, _ = c_off(
        batch["mask_logits"].clone().requires_grad_(True), batch["target_masks"],
        occ_logits=o_off, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
    )
    l_off.backward()
    assert abs(float(o_off.grad[0, 2, 0])) > 1.0e-5, "Expected void_255 occ leak when occ_guard_has_vp=False"

    # Leak eliminated when guard is enabled, and matches independent PyTorch ref
    c_on = VOSLossQ4Gen20D(base, device="cuda", occ_mode=occ_mode, occ_guard_has_vp=True)
    z_on = batch["mask_logits"].clone().requires_grad_(True)
    o_on = batch["occ_logits"].clone().requires_grad_(True)
    l_on, m_on = c_on(
        z_on, batch["target_masks"], occ_logits=o_on,
        valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
    )
    l_on.backward()
    assert float(o_on.grad[0, 2, 0].abs()) == 0.0, f"100%-void_255 frame leaked occ grad {o_on.grad[0, 2, 0]}"

    z_ref = batch["mask_logits"].clone().requires_grad_(True)
    o_ref = batch["occ_logits"].clone().requires_grad_(True)
    l_ref, m_ref = vos_loss_gen20d_pytorch_ref(
        z_ref, batch["target_masks"], occ_logits=o_ref,
        valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        ohem_min_pixels=64, lovasz_weight=0.0, joint_empty_weight=0.0,
        empty_topk_pixels=64, occ_mode=occ_mode, occ_guard_has_vp=True,
    )
    l_ref.backward()
    assert abs(m_on["loss_occ"] - float(m_ref["loss_occ"])) < 2.0e-5
    assert (o_on.grad - o_ref.grad).abs().max().item() < 2.0e-5


@NEED_CUDA
def test_l0_gpu_ddp_denom_sync_exact_parity() -> None:
    """GPU Triton path with global DDP synced denominators matches ref including 0-vis-local edge case."""
    base = _make_base_vos_loss(lovasz_weight=0.0, prompt_recon_weight=0.0, pass1_aux_weight=0.0, unc_weight=0.0, aux_weight=0.0)
    for all_absent_local in (False, True):
        batch = _make_synthetic_batch(2, 5, 48, 48, device="cuda", dtype=torch.float32, seed=33)
        if all_absent_local:
            batch["target_masks"].zero_()
        ddp_d = torch.tensor([11.5, 29.0, 27.5], dtype=torch.float32, device="cuda")
        crit = VOSLossQ4Gen20D(
            base, device="cuda", sync_ddp_denoms=True, ohem_visible_only=True,
            empty_softcap_tau=3.5, asl_focal_weight=6.0, occ_mode="vfl", tversky_gamma=1.33,
        )
        crit._ddp_denoms_override = ddp_d
        crit._ddp_world_size_override = 4

        z = batch["mask_logits"].clone().requires_grad_(True)
        o = batch["occ_logits"].clone().requires_grad_(True)
        l, _ = crit(
            z, batch["target_masks"], occ_logits=o,
            valid_frame_mask=batch["valid_frame_mask"],
            ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        )
        l.backward()

        z_r = batch["mask_logits"].clone().requires_grad_(True)
        o_r = batch["occ_logits"].clone().requires_grad_(True)
        l_r, _ = vos_loss_gen20d_pytorch_ref(
            z_r, batch["target_masks"], occ_logits=o_r,
            valid_frame_mask=batch["valid_frame_mask"],
            ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
            ohem_min_pixels=64, lovasz_weight=0.0, empty_topk_pixels=64,
            ohem_visible_only=True, empty_softcap_tau=3.5, asl_focal_weight=6.0,
            occ_mode="vfl", tversky_gamma=1.33,
            ddp_denoms_override=ddp_d, ddp_world_size_override=4,
        )
        l_r.backward()

        assert abs(float(l.detach()) - float(l_r.detach())) < 2.0e-4
        _assert_close_ohem_ties(z.grad, z_r.grad, n_frames=2 * 4)
        assert (o.grad - o_r.grad).abs().max().item() < 2.0e-5


@NEED_CUDA
def test_l1_ohem_visible_only() -> None:
    """L1a: `ohem_visible_only=True` zeroes absent-frame OHEM grads and matches FP32 ref."""
    base = _make_base_vos_loss(
        lovasz_weight=0.0, tversky_weight=0.0, boundary_tversky_weight=0.0,
        empty_max_logit_weight=0.0, joint_empty_weight=0.0, occ_weight=0.0,
        prompt_recon_weight=0.0, pass1_aux_weight=0.0, unc_weight=0.0, aux_weight=0.0,
    )
    batch = _make_synthetic_batch(2, 6, 48, 48, device="cuda", dtype=torch.float32, seed=44, with_absent=True)
    crit = VOSLossQ4Gen20D(base, device="cuda", ohem_visible_only=True)
    z = batch["mask_logits"].clone().requires_grad_(True)
    l, _ = crit(
        z, batch["target_masks"], valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
    )
    l.backward()

    # Check absent frames have EXACT 0 grad
    fg_sum = (batch["target_masks"][:, 1:] * (1.0 - batch["ignore_pixel_mask"][:, 1:])).sum(dim=(2, 3, 4))
    absent_mask = fg_sum <= 0.5
    assert absent_mask.any()
    assert z.grad[:, 1:][absent_mask].abs().max().item() == 0.0

    # Full multi-head parity with ref (including pass1_s4 & prompt_recon)
    base_full = _make_base_vos_loss(lovasz_weight=0.0, unc_weight=0.0, aux_weight=0.0)
    b2 = _make_synthetic_batch(2, 6, 48, 48, device="cuda", dtype=torch.float32, seed=45, with_pass1_s4=True)
    c2 = VOSLossQ4Gen20D(base_full, device="cuda", ohem_visible_only=True)
    z2 = b2["mask_logits"].clone().requires_grad_(True)
    o2 = b2["occ_logits"].clone().requires_grad_(True)
    p2 = b2["pass1_mask_logits_s4"].clone().requires_grad_(True)
    l2, _ = c2(
        z2, b2["target_masks"], occ_logits=o2, valid_frame_mask=b2["valid_frame_mask"],
        ignore_pixel_mask=b2["ignore_pixel_mask"], sample_weights=b2["sample_weights"],
        pass1_mask_logits_s4=p2,
    )
    l2.backward()

    zr = b2["mask_logits"].clone().requires_grad_(True)
    or_ = b2["occ_logits"].clone().requires_grad_(True)
    pr = b2["pass1_mask_logits_s4"].clone().requires_grad_(True)
    lr, _ = vos_loss_gen20d_pytorch_ref(
        zr, b2["target_masks"], occ_logits=or_, valid_frame_mask=b2["valid_frame_mask"],
        ignore_pixel_mask=b2["ignore_pixel_mask"], sample_weights=b2["sample_weights"],
        pass1_mask_logits_s4=pr, ohem_min_pixels=64, lovasz_weight=0.0, empty_topk_pixels=64,
        prompt_recon_weight=0.20, pass1_aux_weight=0.20, ohem_visible_only=True,
    )
    lr.backward()
    # OHEM top-k cutoff uses Q4's inherited histogram tie-interpolation (bit-identical to stock VOSLossQ4)
    assert abs(float(l2.detach()) - float(lr.detach())) < 2.0e-4
    _assert_close_ohem_ties(z2.grad, zr.grad, n_frames=2 * 5)
    assert (o2.grad - or_.grad).abs().max().item() < 5.0e-5
    assert (p2.grad - pr.grad).abs().max().item() < 5.0e-5


@NEED_CUDA
@pytest.mark.parametrize("tau", [0.0, -1.0, float("inf"), 3.5, 2.5, 0.5])
def test_l1_empty_softcap_tau_identity_and_exact_grad(tau: float) -> None:
    """L1b: Soft-capped empty & joint-empty matches exact identity (tau<=0/inf) & analytical ref (tau>0)."""
    base = _make_base_vos_loss(lovasz_weight=0.0, unc_weight=0.0, aux_weight=0.0)
    batch = _make_synthetic_batch(2, 6, 48, 48, device="cuda", dtype=torch.float32, seed=55, with_pass1_s4=True)
    # Inject some high false-positive logits on absent frames to exercise the soft-cap regime strongly
    batch["mask_logits"][:, 1:] += 3.0
    batch["pass1_mask_logits_s4"][:, 1:] += 3.0

    crit = VOSLossQ4Gen20D(base, device="cuda", empty_softcap_tau=tau)
    z = batch["mask_logits"].clone().requires_grad_(True)
    o = batch["occ_logits"].clone().requires_grad_(True)
    p1 = batch["pass1_mask_logits_s4"].clone().requires_grad_(True)
    l, m = crit(
        z, batch["target_masks"], occ_logits=o, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        pass1_mask_logits_s4=p1,
    )
    l.backward()

    zr = batch["mask_logits"].clone().requires_grad_(True)
    or_ = batch["occ_logits"].clone().requires_grad_(True)
    pr = batch["pass1_mask_logits_s4"].clone().requires_grad_(True)
    lr, mr = vos_loss_gen20d_pytorch_ref(
        zr, batch["target_masks"], occ_logits=or_, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        pass1_mask_logits_s4=pr, ohem_min_pixels=64, lovasz_weight=0.0, empty_topk_pixels=64,
        prompt_recon_weight=0.20, pass1_aux_weight=0.20, empty_softcap_tau=tau,
    )
    lr.backward()

    assert abs(float(l.detach()) - float(lr.detach())) < 5.0e-5
    assert abs(m["loss_empty"] - float(mr["loss_empty"])) < 3.0e-5
    assert abs(m["loss_joint_empty"] - float(mr["loss_joint_empty"])) < 3.0e-5
    assert (z.grad - zr.grad).abs().max().item() < 5.0e-5
    assert (o.grad - or_.grad).abs().max().item() < 5.0e-5
    assert (p1.grad - pr.grad).abs().max().item() < 5.0e-5


@NEED_CUDA
@pytest.mark.parametrize("gp,gn", [(1.5, 0.5), (2.0, 0.0), (0.0, 1.5), (1.5, None)])
def test_l1_decoupled_occ_focal_gamma_neg(gp: float, gn: float | None) -> None:
    """L1c: Decoupled `occ_focal_gamma_neg` matches exact FP32 autograd ref."""
    base = _make_base_vos_loss(
        occ_focal_gamma=gp, lovasz_weight=0.0, prompt_recon_weight=0.0,
        pass1_aux_weight=0.0, unc_weight=0.0, aux_weight=0.0,
    )
    batch = _make_synthetic_batch(2, 6, 48, 48, device="cuda", dtype=torch.float32, seed=66)
    crit = VOSLossQ4Gen20D(base, device="cuda", occ_focal_gamma_neg=gn)
    z = batch["mask_logits"].clone().requires_grad_(True)
    o = batch["occ_logits"].clone().requires_grad_(True)
    l, m = crit(
        z, batch["target_masks"], occ_logits=o, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
    )
    l.backward()

    zr = batch["mask_logits"].clone().requires_grad_(True)
    or_ = batch["occ_logits"].clone().requires_grad_(True)
    lr, mr = vos_loss_gen20d_pytorch_ref(
        zr, batch["target_masks"], occ_logits=or_, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        ohem_min_pixels=64, lovasz_weight=0.0, empty_topk_pixels=64,
        occ_focal_gamma=gp, occ_focal_gamma_neg=gn,
    )
    lr.backward()
    assert abs(m["loss_occ"] - float(mr["loss_occ"])) < 2.0e-5
    assert (o.grad - or_.grad).abs().max().item() < 2.0e-5


@NEED_CUDA
@pytest.mark.parametrize(
    "ohem_w,asl_w,alpha,gp,gn,m_neg,eps1,vis_only,use_bd",
    [
        (0.0, 12.0, 0.25, 2.0, 2.0, 0.0, 0.0, False, False),
        (0.0, 12.0, 0.35, 1.0, 3.0, 0.03, 0.5, False, True),
        (0.4, 6.0, 0.25, 1.0, 2.0, 0.25, 1.0, True, False),
        (0.0, 10.0, 0.25, 0.0, 0.0, 0.05, 0.5, True, True),
        (0.0, 10.0, 0.30, 0.5, 0.5, 0.10, 0.25, False, False),
    ],
)
def test_l2_asl_poly_focal_and_ohem_skip(
    ohem_w: float,
    asl_w: float,
    alpha: float,
    gp: float,
    gn: float,
    m_neg: float,
    eps1: float,
    vis_only: bool,
    use_bd: bool,
) -> None:
    """L2: Pure ASL (`ohem_w=0`) & Hybrid ASL+OHEM exact loss & grad parity across main, pass1_s4 & recon."""
    base = _make_base_vos_loss(lovasz_weight=0.0, unc_weight=0.0, aux_weight=0.0)
    batch = _make_synthetic_batch(2, 6, 48, 48, device="cuda", dtype=torch.float32, seed=77, with_pass1_s4=True)
    crit = VOSLossQ4Gen20D(
        base, device="cuda", ohem_weight=ohem_w, asl_focal_weight=asl_w,
        asl_alpha=alpha, asl_gamma_pos=gp, asl_gamma_neg=gn,
        asl_margin_neg=m_neg, asl_poly1_eps=eps1,
        asl_visible_only=vis_only, asl_use_boundary_weight=use_bd,
    )
    if ohem_w == 0.0:
        assert crit._enable_ohem is False

    z = batch["mask_logits"].clone().requires_grad_(True)
    o = batch["occ_logits"].clone().requires_grad_(True)
    p1 = batch["pass1_mask_logits_s4"].clone().requires_grad_(True)
    l, m = crit(
        z, batch["target_masks"], occ_logits=o, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        pass1_mask_logits_s4=p1,
    )
    l.backward()

    zr = batch["mask_logits"].clone().requires_grad_(True)
    or_ = batch["occ_logits"].clone().requires_grad_(True)
    pr = batch["pass1_mask_logits_s4"].clone().requires_grad_(True)
    lr, mr = vos_loss_gen20d_pytorch_ref(
        zr, batch["target_masks"], occ_logits=or_, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        pass1_mask_logits_s4=pr, ohem_weight=ohem_w, ohem_min_pixels=64,
        lovasz_weight=0.0, empty_topk_pixels=64, prompt_recon_weight=0.20, pass1_aux_weight=0.20,
        asl_focal_weight=asl_w, asl_alpha=alpha, asl_gamma_pos=gp, asl_gamma_neg=gn,
        asl_margin_neg=m_neg, asl_poly1_eps=eps1, asl_visible_only=vis_only, asl_use_boundary_weight=use_bd,
    )
    lr.backward()

    if ohem_w == 0.0:
        assert m["loss_ohem_bce"] == 0.0
    assert abs(float(l.detach()) - float(lr.detach())) < 1.0e-4
    assert abs(m["loss_asl_focal"] - float(mr["loss_asl_focal"])) < 5.0e-5
    assert (z.grad - zr.grad).abs().max().item() < 1.0e-4
    assert (o.grad - or_.grad).abs().max().item() < 5.0e-5
    assert (p1.grad - pr.grad).abs().max().item() < 1.0e-4


@NEED_CUDA
@pytest.mark.parametrize("m_neg", [0.03, 0.05, 0.25])
@pytest.mark.parametrize("gn", [0.0, 0.5, 1.0, 2.0, 3.0])
def test_l2_asl_exact_kink_p_eq_m_neg(m_neg: float, gn: float) -> None:
    """L2 kink gate: exact `p == m_neg` and `±1e-6/±1e-4` neighborhood have 0 NaN/Inf and match ref."""
    z_kink = math.log(m_neg / (1.0 - m_neg))
    base = _make_base_vos_loss(
        tversky_weight=0.0, boundary_tversky_weight=0.0, lovasz_weight=0.0,
        empty_max_logit_weight=0.0, joint_empty_weight=0.0, occ_weight=0.0,
        prompt_recon_weight=0.0, pass1_aux_weight=0.0, unc_weight=0.0, aux_weight=0.0,
    )
    crit = VOSLossQ4Gen20D(
        base, device="cuda", ohem_weight=0.0, asl_focal_weight=10.0,
        asl_alpha=0.25, asl_gamma_pos=1.0, asl_gamma_neg=gn, asl_margin_neg=m_neg, asl_poly1_eps=0.5,
    )
    offsets = torch.tensor([0.0, -1e-6, 1e-6, -1e-4, 1e-4, -1e-2, 1e-2, -30.0, 30.0], dtype=torch.float32)
    z_grid = (z_kink + offsets.repeat(120)[: 32 * 32]).view(1, 1, 1, 32, 32).repeat(1, 2, 1, 1, 1).cuda()
    y_grid = torch.zeros_like(z_grid)
    y_grid[:, :, :, :16, :16] = 1.0

    z = z_grid.clone().requires_grad_(True)
    l, _ = crit(z, y_grid)
    l.backward()
    assert torch.isfinite(l).all() and torch.isfinite(z.grad).all()

    zr = z_grid.clone().requires_grad_(True)
    lr, _ = vos_loss_gen20d_pytorch_ref(
        zr, y_grid, ohem_weight=0.0, tversky_weight=0.0, boundary_tversky_weight=0.0,
        lovasz_weight=0.0, empty_max_logit_weight=0.0, joint_empty_weight=0.0, occ_weight=0.0,
        asl_focal_weight=10.0, asl_alpha=0.25, asl_gamma_pos=1.0, asl_gamma_neg=gn,
        asl_margin_neg=m_neg, asl_poly1_eps=0.5,
    )
    lr.backward()
    assert abs(float(l.detach()) - float(lr.detach())) < 5.0e-5
    if gn > 0.0:
        assert (z.grad - zr.grad).abs().max().item() < 5.0e-5
    else:
        # At gn == 0.0, d/dz has a jump discontinuity at exact p == m_neg (0 vs (1-a)*m*(1-m)/HW);
        # every non-kink pixel (offset != 0) matches < 5e-5 and kink pixel is a valid finite subgradient!
        is_exact_kink = (z_grid - z_kink).abs() < 1e-9
        assert ((z.grad - zr.grad).abs()[~is_exact_kink]).max().item() < 5.0e-5
        max_jump = 10.0 * (1.0 - 0.25) * m_neg * (1.0 - m_neg) / (32 * 32) + 1.0e-5
        assert ((z.grad - zr.grad).abs()[is_exact_kink]).max().item() <= max_jump


@NEED_CUDA
@pytest.mark.parametrize(
    "occ_mode,occ_pw,ia_alpha,ia_min,vfl_floor,vfl_alpha,gn",
    [
        ("ia_bce", 0.75, 0.25, 0.25, 0.3, 1.0, 0.5),
        ("ia_bce", 1.0, 0.0, 0.0, 0.3, 1.0, 0.0),
        ("ia_bce", 1.0, 1.0, 0.1, 0.3, 1.0, 2.0),
        ("vfl", 0.75, 0.25, 0.25, 0.3, 1.0, 0.5),
        ("vfl", 1.0, 0.25, 0.25, 0.0, 0.75, 2.0),
    ],
)
def test_l3_occ_ia_bce_and_vfl_parity_and_detached_iou(
    occ_mode: str,
    occ_pw: float,
    ia_alpha: float,
    ia_min: float,
    vfl_floor: float,
    vfl_alpha: float,
    gn: float,
) -> None:
    """L3: RF-DETR IA-BCE & VFL exact parity vs ref + proves `iou_f` is strictly detached."""
    base = _make_base_vos_loss(
        occ_pos_weight=occ_pw, lovasz_weight=0.0, joint_empty_weight=0.0,
        prompt_recon_weight=0.0, pass1_aux_weight=0.0, unc_weight=0.0, aux_weight=0.0,
    )
    batch = _make_synthetic_batch(
        2, 6, 48, 48, device="cuda", dtype=torch.float32, seed=88,
        with_ignore=True, with_void255_frame=True, with_absent=True,
    )
    crit = VOSLossQ4Gen20D(
        base, device="cuda", occ_mode=occ_mode, occ_ia_alpha=ia_alpha, occ_ia_min=ia_min,
        occ_vfl_floor=vfl_floor, occ_vfl_alpha=vfl_alpha, occ_focal_gamma_neg=gn,
    )
    z = batch["mask_logits"].clone().requires_grad_(True)
    o = batch["occ_logits"].clone().requires_grad_(True)
    l, m = crit(
        z, batch["target_masks"], occ_logits=o, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
    )
    l.backward()

    zr = batch["mask_logits"].clone().requires_grad_(True)
    or_ = batch["occ_logits"].clone().requires_grad_(True)
    lr, mr = vos_loss_gen20d_pytorch_ref(
        zr, batch["target_masks"], occ_logits=or_, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        ohem_min_pixels=64, lovasz_weight=0.0, joint_empty_weight=0.0, empty_topk_pixels=64,
        occ_pos_weight=occ_pw, occ_mode=occ_mode, occ_ia_alpha=ia_alpha, occ_ia_min=ia_min,
        occ_vfl_floor=vfl_floor, occ_vfl_alpha=vfl_alpha, occ_focal_gamma_neg=gn,
    )
    lr.backward()
    assert abs(m["loss_occ"] - float(mr["loss_occ"])) < 2.0e-5
    assert (o.grad - or_.grad).abs().max().item() < 2.0e-5
    assert (z.grad - zr.grad).abs().max().item() < 5.0e-5

    # Strictly detached IoU: changing occ_weight from 0.5 -> 5.0 must NOT change d_mask_logits!
    z_det = batch["mask_logits"].clone().requires_grad_(True)
    o_det = batch["occ_logits"].clone().requires_grad_(True)
    crit.occ_weight = 5.0
    l_det, _ = crit(
        z_det, batch["target_masks"], occ_logits=o_det, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
    )
    l_det.backward()
    assert torch.equal(z.grad, z_det.grad), "iou_f leaked gradient into d_mask_logits!"


@NEED_CUDA
@pytest.mark.parametrize("tv_g,btv_g", [(1.0, 1.0), (1.33, 1.33), (1.33, 1.0), (0.75, 1.25)])
def test_l4_decoupled_boundary_tversky_and_focal_tversky(tv_g: float, btv_g: float) -> None:
    """L4a/b: Decoupled Region vs Boundary Tversky + Focal-Tversky exact parity across main, pass1_s4 & recon."""
    base = _make_base_vos_loss(
        tversky_alpha=0.35, tversky_beta=0.65, lovasz_weight=0.0, unc_weight=0.0, aux_weight=0.0,
    )
    batch = _make_synthetic_batch(2, 6, 48, 48, device="cuda", dtype=torch.float32, seed=99, with_pass1_s4=True)
    crit = VOSLossQ4Gen20D(
        base, device="cuda", boundary_tversky_alpha=0.50, boundary_tversky_beta=0.50,
        tversky_gamma=tv_g, boundary_tversky_gamma=btv_g,
    )
    z = batch["mask_logits"].clone().requires_grad_(True)
    o = batch["occ_logits"].clone().requires_grad_(True)
    p1 = batch["pass1_mask_logits_s4"].clone().requires_grad_(True)
    l, m = crit(
        z, batch["target_masks"], occ_logits=o, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        pass1_mask_logits_s4=p1,
    )
    l.backward()

    zr = batch["mask_logits"].clone().requires_grad_(True)
    or_ = batch["occ_logits"].clone().requires_grad_(True)
    pr = batch["pass1_mask_logits_s4"].clone().requires_grad_(True)
    lr, mr = vos_loss_gen20d_pytorch_ref(
        zr, batch["target_masks"], occ_logits=or_, valid_frame_mask=batch["valid_frame_mask"],
        ignore_pixel_mask=batch["ignore_pixel_mask"], sample_weights=batch["sample_weights"],
        pass1_mask_logits_s4=pr, ohem_min_pixels=64, lovasz_weight=0.0, empty_topk_pixels=64,
        tversky_alpha=0.35, tversky_beta=0.65, tversky_gamma=tv_g,
        boundary_tversky_alpha=0.50, boundary_tversky_beta=0.50, boundary_tversky_gamma=btv_g,
        prompt_recon_weight=0.20, pass1_aux_weight=0.20,
    )
    lr.backward()
    assert abs(m["loss_tversky"] - float(mr["loss_tversky"])) < 3.0e-5
    assert abs(m["loss_bd_tversky"] - float(mr["loss_bd_tversky"])) < 3.0e-5
    assert abs(float(l.detach()) - float(lr.detach())) < 2.0e-4
    _assert_close_ohem_ties(z.grad, zr.grad, n_frames=2 * 5)
    assert (p1.grad - pr.grad).abs().max().item() < 5.0e-5


@NEED_CUDA
def test_l4_uncertainty_ordered_lovasz() -> None:
    """L4c: `lovasz_error_ordered=False` exact full-coverage parity + selects `|z| ~ 0` contour pixels."""
    # Part 1: full coverage (HW = 32*32 = 1024 <= lovasz_num_points=2048) exact parity vs ref
    base = _make_base_vos_loss(
        ohem_weight=0.0, tversky_weight=0.0, boundary_tversky_weight=0.0,
        empty_max_logit_weight=0.0, joint_empty_weight=0.0, occ_weight=0.0,
        lovasz_weight=1.0, lovasz_num_points=2048, lovasz_error_ordered=False,
        prompt_recon_weight=0.0, pass1_aux_weight=0.0, unc_weight=0.0, aux_weight=0.0,
    )
    batch = _make_synthetic_batch(2, 4, 32, 32, device="cuda", dtype=torch.float32, seed=101)
    crit = VOSLossQ4Gen20D(base, device="cuda", fixed_lovasz_seed=True, lovasz_seed=42, lovasz_error_ordered=False)
    z = batch["mask_logits"].clone().requires_grad_(True)
    l, _ = crit(z, batch["target_masks"], ignore_pixel_mask=batch["ignore_pixel_mask"])
    l.backward()

    zr = batch["mask_logits"].clone().requires_grad_(True)
    lr, _ = vos_loss_gen20d_pytorch_ref(
        zr, batch["target_masks"], ignore_pixel_mask=batch["ignore_pixel_mask"],
        ohem_weight=0.0, tversky_weight=0.0, boundary_tversky_weight=0.0,
        empty_max_logit_weight=0.0, joint_empty_weight=0.0, occ_weight=0.0,
        lovasz_weight=1.0, lovasz_num_points=2048, lovasz_error_ordered=False,
    )
    lr.backward()
    assert abs(float(l.detach()) - float(lr.detach())) < 5.0e-5
    assert (z.grad - zr.grad).abs().max().item() < 5.0e-5

    # Part 2: subsampled selection diagnostic (HW = 128*128 = 16384, n_pts = 512)
    # Build frame with:
    # - 256 FG pixels & 256 BG pixels near |z| ~ 0.05 (uncertain contour)
    # - 1024 FG pixels at z = -10.0 & 1024 BG pixels at z = +10.0 (extreme confident errors!)
    # - remaining pixels well-classified (FG z=+8, BG z=-8)
    H, W = 128, 128
    y = torch.zeros((1, 2, 1, H, W), device="cuda", dtype=torch.float32)
    z_in = torch.full((1, 2, 1, H, W), -8.0, device="cuda", dtype=torch.float32)
    y[:, :, 0, :64, :] = 1.0
    z_in[:, :, 0, :64, :] = 8.0
    # Extreme errors
    z_in[:, 1, 0, :8, :128] = -10.0  # 1024 FG confident errors
    z_in[:, 1, 0, 64:72, :128] = 10.0  # 1024 BG confident errors
    # Uncertain contour pixels
    z_in[:, 1, 0, 32:34, :128] = 0.05  # 256 FG uncertain
    z_in[:, 1, 0, 96:98, :128] = -0.05  # 256 BG uncertain

    base_sub = _make_base_vos_loss(
        ohem_weight=0.0, tversky_weight=0.0, boundary_tversky_weight=0.0,
        empty_max_logit_weight=0.0, joint_empty_weight=0.0, occ_weight=0.0,
        lovasz_weight=1.0, lovasz_num_points=512,
        prompt_recon_weight=0.0, pass1_aux_weight=0.0, unc_weight=0.0, aux_weight=0.0,
    )
    c_unc = VOSLossQ4Gen20D(base_sub, device="cuda", fixed_lovasz_seed=True, lovasz_error_ordered=False)
    c_err = VOSLossQ4Gen20D(base_sub, device="cuda", fixed_lovasz_seed=True, lovasz_error_ordered=True)

    zu = z_in.clone().requires_grad_(True)
    c_unc(zu, y)[0].backward()
    ze = z_in.clone().requires_grad_(True)
    c_err(ze, y)[0].backward()

    unc_contour_hits = (zu.grad[0, 1, 0, 32:34, :].abs() > 0).sum().item() + (zu.grad[0, 1, 0, 96:98, :].abs() > 0).sum().item()
    unc_extreme_hits = (zu.grad[0, 1, 0, :8, :].abs() > 0).sum().item() + (zu.grad[0, 1, 0, 64:72, :].abs() > 0).sum().item()
    err_extreme_hits = (ze.grad[0, 1, 0, :8, :].abs() > 0).sum().item() + (ze.grad[0, 1, 0, 64:72, :].abs() > 0).sum().item()
    # Note: Lovasz sampler uses 90% priority (~460 pts) + 10% uniform exploration (~52 pts across frame),
    # so ~12.5% of uniform exploration pts (~6-20 pts) can land in extreme regions while >350 hit the contour!
    assert unc_contour_hits > 350 and unc_extreme_hits < 30, (
        f"Expected uncertainty-ordered Lovasz to pick contour ({unc_contour_hits}) and avoid extreme ({unc_extreme_hits})"
    )
    assert err_extreme_hits > 350, f"Expected error-ordered Lovasz to pick extreme errors ({err_extreme_hits})"


@NEED_CUDA
def test_extreme_adversarial_stability_fp32_and_bf16() -> None:
    """Extreme ±30 logits, all-void_255, all-absent, all-visible, T=1, odd non-square shapes, BF16/FP32 -> 0 NaN/Inf."""
    base = _make_base_vos_loss(
        distractor_loss_weight=0.1,
        lovasz_weight=0.3, lovasz_num_points=512,
    )
    for dt in (torch.float32, torch.bfloat16):
        for occ_mode in ("focal_bce", "ia_bce", "vfl"):
            crit = make_vos_loss_q4_gen20d(
                base, device="cuda", distractor_topk_pixels=16, distractor_topk_blend=0.5,
                ohem_weight=0.4, ohem_visible_only=True,
                empty_softcap_tau=2.5, occ_focal_gamma_neg=0.5,
                asl_focal_weight=8.0, asl_alpha=0.25, asl_gamma_pos=1.0, asl_gamma_neg=2.0,
                asl_margin_neg=0.05, asl_poly1_eps=0.5, asl_use_boundary_weight=True,
                occ_mode=occ_mode, boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5,
                tversky_gamma=1.33, boundary_tversky_gamma=1.33, lovasz_error_ordered=False,
            )
            scenarios = [
                ("extreme_pm30", 2, 4, 37, 53),
                ("all_void255", 2, 3, 32, 48),
                ("all_absent", 2, 3, 32, 32),
                ("all_visible", 2, 3, 32, 32),
                ("t1_prompt_only", 2, 1, 32, 32),
            ]
            for name, B, T, H, W in scenarios:
                b = _make_synthetic_batch(
                    B, T, H, W, device="cuda", dtype=dt, seed=111,
                    with_ignore=True, with_occ=True, with_pass1_s4=True,
                    with_unc=True, with_distractor=True, with_aux=True,
                )
                if name == "extreme_pm30":
                    b["mask_logits"].mul_(20.0).clamp_(-30.0, 30.0)
                    b["occ_logits"].mul_(20.0).clamp_(-30.0, 30.0)
                    b["pass1_mask_logits_s4"].mul_(20.0).clamp_(-30.0, 30.0)
                elif name == "all_void255":
                    b["ignore_pixel_mask"].fill_(1.0)
                elif name == "all_absent":
                    b["target_masks"].zero_()
                elif name == "all_visible":
                    b["target_masks"].fill_(1.0)

                z = b["mask_logits"].clone().requires_grad_(True)
                o = b["occ_logits"].clone().requires_grad_(True)
                p1 = b["pass1_mask_logits_s4"].clone().requires_grad_(True)
                ul = b["unc_logits"].clone().requires_grad_(True)
                aux = [a.clone().requires_grad_(True) for a in b["aux_mask_logits"]]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dt == torch.bfloat16)):
                    loss, metrics = crit(
                        z, b["target_masks"], occ_logits=o,
                        valid_frame_mask=b["valid_frame_mask"],
                        ignore_pixel_mask=b["ignore_pixel_mask"],
                        sample_weights=b["sample_weights"],
                        pass1_mask_logits_s4=p1, unc_logits=ul,
                        distractor_mask=b["distractor_mask"],
                        aux_mask_logits=aux, return_metrics=True,
                    )
                loss.backward()
                assert torch.isfinite(loss).all(), f"{name}/{dt}/{occ_mode}: non-finite loss {loss}"
                for k, v in metrics.items():
                    assert math.isfinite(v), f"{name}/{dt}/{occ_mode}: non-finite metric {k}={v}"
                for tname, t in (("z", z), ("o", o), ("p1", p1), ("ul", ul)):
                    if t.grad is not None:
                        assert torch.isfinite(t.grad).all(), f"{name}/{dt}/{occ_mode}: non-finite grad {tname}"
                for a in aux:
                    if a.grad is not None:
                        assert torch.isfinite(a.grad).all(), f"{name}/{dt}/{occ_mode}: non-finite aux grad"


# ---------------------------------------------------------------------------
# 3. `torch.compile(fullgraph=True)` (0 Recompiles!) + `DDP(static_graph=True)`
# ---------------------------------------------------------------------------
@NEED_CUDA
def test_torch_compile_fullgraph_zero_recompiles_and_parity() -> None:
    """`compile_core=True, fullgraph=True`: 0 graph breaks, 0 recompiles across scalar schedules, exact eager parity."""
    torch._dynamo.reset()
    base = _make_base_vos_loss(lovasz_weight=0.3, lovasz_num_points=1024, unc_weight=0.15, pass1_aux_weight=0.2)
    cfg = Gen20DLossConfig(
        ohem_visible_only=True,
        empty_softcap_tau=3.5,
        occ_focal_gamma_neg=0.5,
        asl_focal_weight=8.0,
        asl_alpha=0.25,
        asl_gamma_pos=1.0,
        asl_gamma_neg=2.0,
        asl_margin_neg=0.05,
        asl_poly1_eps=0.5,
        occ_mode="ia_bce",
        boundary_tversky_alpha=0.5,
        boundary_tversky_beta=0.5,
        tversky_gamma=1.33,
        lovasz_error_ordered=False,
    )
    c_eager = VOSLossQ4Gen20D(base, config=cfg, device="cuda", compile_core=False, fixed_lovasz_seed=True, lovasz_seed=99)
    c_comp = VOSLossQ4Gen20D(base, config=cfg, device="cuda", compile_core=True, fullgraph=True, fixed_lovasz_seed=True, lovasz_seed=99)

    batch = _make_synthetic_batch(
        2, 6, 64, 64, device="cuda", dtype=torch.bfloat16, seed=123,
        with_ignore=True, with_occ=True, with_pass1_s4=True, with_unc=True, with_aux=True,
    )

    def _step(crit: VOSLossQ4Gen20D):
        z = batch["mask_logits"].clone().requires_grad_(True)
        o = batch["occ_logits"].clone().requires_grad_(True)
        p1 = batch["pass1_mask_logits_s4"].clone().requires_grad_(True)
        ul = batch["unc_logits"].clone().requires_grad_(True)
        aux = [a.clone().requires_grad_(True) for a in batch["aux_mask_logits"]]
        loss, _ = crit(
            z, batch["target_masks"], occ_logits=o,
            valid_frame_mask=batch["valid_frame_mask"],
            ignore_pixel_mask=batch["ignore_pixel_mask"],
            sample_weights=batch["sample_weights"],
            pass1_mask_logits_s4=p1, unc_logits=ul, aux_mask_logits=aux,
            return_metrics=False,
        )
        loss.backward()
        return loss.detach(), z.grad.float(), o.grad.float(), p1.grad.float(), ul.grad.float()

    # Warmup compiled step & check eager parity
    le, gze, goe, gp1e, gule = _step(c_eager)
    lc, gzc, goc, gp1c, gulc = _step(c_comp)
    assert abs(float(le) - float(lc)) < 5.0e-4
    assert (gze - gzc).abs().max().item() < 5.0e-4
    assert (goe - goc).abs().max().item() < 5.0e-4
    assert (gp1e - gp1c).abs().max().item() < 5.0e-4
    assert (gule - gulc).abs().max().item() < 5.0e-4

    frames_after_warmup = int(torch._dynamo.utils.counters["frames"]["total"])
    breaks_after_warmup = int(torch._dynamo.utils.counters["graph_break"].total())

    # Anneal ALL L1-L4 scalars dynamically -> MUST trigger 0 Dynamo recompiles & 0 graph breaks!
    schedule = [
        (0.0, 2.5, 12.0, 1.0, 1.5),
        (0.5, 0.0, 6.0, 1.33, 0.5),
        (0.0, 3.5, 0.0, 1.25, 0.0),
    ]
    for ow, tau, aslw, tvg, occ_gn in schedule:
        for crit in (c_eager, c_comp):
            crit.set_ohem_weight(ow)
            crit.set_empty_softcap_tau(tau)
            crit.set_asl_focal_weight(aslw)
            crit.set_tversky_gamma(tvg)
            crit.set_occ_focal_gamma_neg(occ_gn)
        le, gze, goe, gp1e, gule = _step(c_eager)
        lc, gzc, goc, gp1c, gulc = _step(c_comp)
        assert abs(float(le) - float(lc)) < 5.0e-4
        assert (gze - gzc).abs().max().item() < 5.0e-4
        assert (goe - goc).abs().max().item() < 5.0e-4
        assert (gp1e - gp1c).abs().max().item() < 5.0e-4

    assert int(torch._dynamo.utils.counters["frames"]["total"]) == frames_after_warmup, (
        "Dynamo recompiled during scalar buffer annealing!"
    )
    assert int(torch._dynamo.utils.counters["graph_break"].total()) == breaks_after_warmup


@NEED_CUDA
def test_ddp_static_graph_compiled_and_eager() -> None:
    """Single-rank NCCL `DDP(static_graph=True)` multi-step train loop passes both eager & compiled."""
    port = _find_free_port()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    was_init = dist.is_initialized()
    if not was_init:
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
    try:
        class _TinyHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv_m = nn.Conv2d(4, 1, 1)
                self.conv_p1 = nn.Conv2d(4, 1, 1)
                self.conv_u = nn.Conv2d(4, 1, 1)
                self.occ_fc = nn.Linear(4, 1)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                B, T, C, H, W = x.shape
                xf = x.reshape(B * T, C, H, W)
                m = self.conv_m(xf).reshape(B, T, 1, H, W)
                xf4 = torch.nn.functional.avg_pool2d(xf, 4)
                p1 = self.conv_p1(xf4).reshape(B, T, 1, H // 4, W // 4)
                u = self.conv_u(xf4).reshape(B, T, 1, H // 4, W // 4)
                o = self.occ_fc(xf.mean(dim=(2, 3))).reshape(B, T, 1)
                return m, o, p1, u

        base = _make_base_vos_loss(lovasz_weight=0.3, lovasz_num_points=512, aux_weight=0.0)
        cfg = Gen20DLossConfig(
            sync_ddp_denoms=True, ohem_visible_only=True, empty_softcap_tau=3.5,
            occ_focal_gamma_neg=0.5, asl_focal_weight=8.0, asl_margin_neg=0.05,
            occ_mode="vfl", tversky_gamma=1.33, lovasz_error_ordered=False,
        )
        for comp in (False, True):
            model = DDP(_TinyHead().cuda(), static_graph=True)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            crit = VOSLossQ4Gen20D(base, config=cfg, device="cuda", compile_core=comp, fullgraph=True, ohem_weight=0.0)
            batch = _make_synthetic_batch(2, 4, 32, 32, device="cuda", dtype=torch.bfloat16, seed=131)
            for step in range(3):
                opt.zero_grad(set_to_none=True)
                x = torch.randn((2, 4, 4, 32, 32), device="cuda", dtype=torch.bfloat16)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    m, o, p1, u = model(x)
                    loss, _ = crit(
                        m, batch["target_masks"], occ_logits=o,
                        valid_frame_mask=batch["valid_frame_mask"],
                        ignore_pixel_mask=batch["ignore_pixel_mask"],
                        pass1_mask_logits_s4=p1, unc_logits=u, return_metrics=False,
                    )
                loss.backward()
                assert torch.isfinite(loss).all()
                for p in model.parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                opt.step()
    finally:
        if not was_init and dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 4. Mandatory `sm_103a` `ptxas-blackwell` ZERO-SPILL & SMEM <= 99 KiB Audit!
# ---------------------------------------------------------------------------
def _audit_ptx_with_ptxas_blackwell(ptx_str: str, label: str, ptxas_bin: str, work_dir: str) -> tuple[int, int, int, int, int]:
    """Run ptxas-blackwell -arch=sm_103a under BOTH `-O3 -v` AND `-lineinfo --regAllocOptLevel=2 -v`."""
    ptx_path = os.path.join(work_dir, f"{re.sub(r'[^a-zA-Z0-9_.-]', '_', label)}.ptx")
    with open(ptx_path, "w", encoding="utf-8") as f:
        f.write(ptx_str)

    max_regs = 0
    max_smem = 0
    max_stack = 0
    max_sp_st = 0
    max_sp_ld = 0
    for flags in (["-O3", "-v"], ["-lineinfo", "-v"], ["-lineinfo", "--regAllocOptLevel=2", "-v"]):
        cubin_path = ptx_path + ".cubin"
        proc = subprocess.run(
            [ptxas_bin, "-arch=sm_103a", *flags, "-o", cubin_path, ptx_path],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"ptxas failed for {label} ({flags}):\n{proc.stderr}"
        out = proc.stderr + "\n" + proc.stdout
        m_stack = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", out)
        if m_stack:
            st, sp_st, sp_ld = int(m_stack.group(1)), int(m_stack.group(2)), int(m_stack.group(3))
            max_stack = max(max_stack, st)
            max_sp_st = max(max_sp_st, sp_st)
            max_sp_ld = max(max_sp_ld, sp_ld)
        m_regs = re.search(r"Used\s+(\d+)\s+registers", out)
        if m_regs:
            max_regs = max(max_regs, int(m_regs.group(1)))
        m_smem = re.search(r"(\d+)\s+bytes smem", out)
        if m_smem:
            max_smem = max(max_smem, int(m_smem.group(1)))
        if os.path.exists(cubin_path):
            os.remove(cubin_path)
    if os.path.exists(ptx_path):
        os.remove(ptx_path)
    return max_regs, max_smem, max_stack, max_sp_st, max_sp_ld


@NEED_CUDA
def test_all_gen20d_triton_kernels_zero_spills_sm103a() -> None:
    """Audit EVERY compiled specialization of ALL 21 Gen 20D Triton entry kernels on sm_103a: 0/0 B spills & <=99 KiB SMEM!"""
    import triton

    ptxas_bin = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas-blackwell")
    assert os.path.isfile(ptxas_bin), f"Missing ptxas-blackwell at {ptxas_bin}"
    work_dir = os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp")
    if work_dir.startswith("/tmp") or work_dir.startswith("/dev/shm"):
        work_dir = "/home/catid/gb300_runs/alf_128m/cache/tmp"
    os.makedirs(work_dir, exist_ok=True)

    # Trigger compilation across ALL 21 kernels and all worst-case / common paths
    g20d.clear_vos_q4_gen20d_caches()
    base = _make_base_vos_loss(
        lovasz_weight=0.3, lovasz_num_points=512, distractor_loss_weight=0.15,
        ohem_label_smoothing=0.02,
    )
    configs = [
        # Worst-case full hybrid (all L0-L4 + OHEM + ASL+margin+band + dist_topk + lovasz unc + ia_bce + DDP sync)
        dict(distractor_topk_pixels=32, distractor_topk_blend=0.5,
             ohem_weight=0.4, ohem_visible_only=True, empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5,
             asl_focal_weight=8.0, asl_margin_neg=0.05, asl_poly1_eps=0.5, asl_use_boundary_weight=True,
             occ_mode="ia_bce", boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5,
             tversky_gamma=1.33, lovasz_error_ordered=False, sync_ddp_denoms=True),
        # Pure ASL (`ohem_weight=0.0`) + VFL + softcap + lovasz error-ordered
        dict(distractor_topk_pixels=32, distractor_topk_blend=0.5,
             ohem_weight=0.0, empty_softcap_tau=2.5, occ_focal_gamma_neg=0.5,
             asl_focal_weight=12.0, asl_margin_neg=0.0, asl_poly1_eps=0.5,
             occ_mode="vfl", tversky_gamma=1.0, lovasz_error_ordered=True, sync_ddp_denoms=False),
        # Focal BCE baseline-like (no softcap, no ASL)
        dict(distractor_topk_pixels=32, distractor_topk_blend=0.5,
             ohem_weight=1.0, empty_softcap_tau=0.0, occ_focal_gamma_neg=1.5,
             asl_focal_weight=0.0, occ_mode="focal_bce", tversky_gamma=1.0, sync_ddp_denoms=False),
    ]
    for dt in (torch.bfloat16, torch.float32):
        for has_ign in (False, True):
            for c_kw in configs:
                crit = VOSLossQ4Gen20D(base, device="cuda", fixed_lovasz_seed=True, **c_kw)
                if c_kw.get("sync_ddp_denoms"):
                    crit._ddp_denoms_override = torch.tensor([8.0, 12.0, 12.0], device="cuda")
                    crit._ddp_world_size_override = 2
                # Include H=W=64 (small) AND H=W=128 (triggers pass2 refine & nonatomic lovasz)
                b = _make_synthetic_batch(
                    2, 5, 128, 128, device="cuda", dtype=dt, seed=201,
                    with_ignore=has_ign, with_occ=True, with_pass1_s4=True,
                    with_unc=True, with_distractor=True, with_aux=True,
                )
                z = b["mask_logits"].clone().requires_grad_(True)
                o = b["occ_logits"].clone().requires_grad_(True)
                p1 = b["pass1_mask_logits_s4"].clone().requires_grad_(True)
                ul = b["unc_logits"].clone().requires_grad_(True)
                aux = [a.clone().requires_grad_(True) for a in b["aux_mask_logits"]]
                l, _ = crit(
                    z, b["target_masks"], occ_logits=o,
                    valid_frame_mask=b["valid_frame_mask"],
                    ignore_pixel_mask=b["ignore_pixel_mask"],
                    sample_weights=b["sample_weights"],
                    pass1_mask_logits_s4=p1, unc_logits=ul,
                    distractor_mask=b["distractor_mask"],
                    aux_mask_logits=aux, return_metrics=False,
                )
                l.backward()

    # Production / benchmark variants (Walnut base, no distractor) so the gate covers the specs we actually ship
    full_l14 = dict(
        empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5, occ_mode="ia_bce",
        boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5, tversky_gamma=1.33, lovasz_error_ordered=False,
    )
    prod_variants = [
        dict(),
        dict(full_l14),
        dict(ohem_weight=0.0, asl_focal_weight=12.0, asl_margin_neg=0.05, asl_poly1_eps=0.5, **full_l14),
        dict(ohem_weight=0.4, asl_focal_weight=6.0, asl_margin_neg=0.05, asl_poly1_eps=0.5, **full_l14),
    ]
    for dt in (torch.bfloat16, torch.float32):
        bi = _bench_inputs(1, 3, 512)  # 512^2 -> exercises NEED_LOV_HIST / OHEM+z histograms like production
        if dt == torch.float32:
            bi = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else
                      ([a.float() for a in v] if isinstance(v, list) else v)) for k, v in bi.items()}
        for kw in prod_variants:
            crit = VOSLossQ4Gen20D(_bench_walnut_base(), device="cuda", **kw)
            lv = {k: bi[k].detach().clone().requires_grad_(True) for k in ("mask_logits", "occ_logits", "pass1_mask_logits_s4", "unc_logits")}
            ax = [a.detach().clone().requires_grad_(True) for a in bi["aux_mask_logits"]]
            l, _ = crit(
                lv["mask_logits"], bi["target_masks"], occ_logits=lv["occ_logits"],
                valid_frame_mask=bi["valid_frame_mask"], ignore_pixel_mask=bi["ignore_pixel_mask"],
                sample_weights=bi["sample_weights"], pass1_mask_logits_s4=lv["pass1_mask_logits_s4"],
                unc_logits=lv["unc_logits"], aux_mask_logits=ax, return_metrics=False,
            )
            l.backward()

    # `_g20d_sum_denoms3_kernel` only launches under a real multi-rank DDP group (ws > 1). Launch it directly
    # with all 3 production configs (main / lw_v2 / s4 meta layouts) and verify exact sums vs torch.
    for n_f, row, cv, cf, co in ((10, int(g20d._META_F32_COLS), 16, 15, 23), (37, 16, 7, 6, -1), (1500, 20, 6, 5, 14)):
        meta_t = torch.rand((n_f, row), device="cuda", dtype=torch.float32)
        out3 = torch.empty((3,), device="cuda", dtype=torch.float32)
        blk = min(1024, g20d._pad_pow2(n_f, 16))
        g20d._g20d_sum_denoms3_kernel[(1, 1, 1)](
            meta_t, out3, n_f, ROW_STRIDE=row, COL_VIS=cv, COL_FW=cf, COL_OCC=co, BLOCK_F=blk, num_warps=4,
        )
        exp = torch.stack([
            meta_t[:, cv].sum(), meta_t[:, cf].sum(),
            meta_t[:, co].sum() if co >= 0 else torch.zeros((), device="cuda"),
        ])
        assert torch.allclose(out3, exp, rtol=1e-5, atol=1e-4), f"sum_denoms3 mismatch {out3} vs {exp}"

    entry_kernels = (
        g20d._g20d_pass1_stats_hist_kernel,
        g20d._g20d_resolve_l1_kernel,
        g20d._g20d_sum_denoms3_kernel,
        g20d._g20d_pass2_refine_extract_kernel,
        g20d._g20d_resolve_l2_kernel,
        g20d._g20d_reduce_losses9_kernel,
        g20d._g20d_bwd_prep_scalars_kernel,
        g20d._g20d_pixel_bwd_fused_kernel,
        g20d._g20d_lovasz_nonatomic_scatter_kernel,
        g20d._g20d_lw_fwd_tile_kernel,
        g20d._g20d_lw_reduce_l1_kernel,
        g20d._g20d_lw_emp_pass2_kernel,
        g20d._g20d_lw_emp_resolve_l2_kernel,
        g20d._g20d_lw_final_reduce_kernel,
        g20d._g20d_lw_bwd_kernel,
        g20d._g20d_s4_unc_pass1_fwd_kernel,
        g20d._g20d_s4_reduce_l1_kernel,
        g20d._g20d_s4_emp_pass2_kernel,
        g20d._g20d_s4_emp_resolve_l2_kernel,
        g20d._g20d_s4_final_reduce_kernel,
        g20d._g20d_s4_unc_pass1_bwd_kernel,
    )

    total_checked = 0
    violations: list[str] = []
    summary_rows: list[str] = []
    missing: list[str] = []
    for kfn in entry_kernels:
        kname = kfn.__name__
        dev_cache = getattr(kfn, "device_caches", {})
        specs: list[Any] = []
        for entry in dev_cache.values():
            cache_dict = entry[0] if isinstance(entry, tuple) else entry
            if isinstance(cache_dict, dict):
                specs.extend(cache_dict.values())
        if not specs:
            missing.append(kname)
            continue
        k_max_regs = 0
        k_max_smem = 0
        k_max_stack = 0
        k_max_st = 0
        k_max_ld = 0
        for si, ck in enumerate(specs):
            ptx = ck.asm.get("ptx")
            assert ptx, f"Missing PTX for {kname}[{si}]"
            regs, smem, stack, sp_st, sp_ld = _audit_ptx_with_ptxas_blackwell(
                ptx, f"{kname}_{si}", ptxas_bin, work_dir
            )
            total_checked += 1
            k_max_regs = max(k_max_regs, regs)
            k_max_smem = max(k_max_smem, smem)
            k_max_stack = max(k_max_stack, stack)
            k_max_st = max(k_max_st, sp_st)
            k_max_ld = max(k_max_ld, sp_ld)
            if stack > 0 or sp_st > 0 or sp_ld > 0 or smem > 99 * 1024:
                violations.append(
                    f"{kname}[{si}]: regs={regs}, smem={smem}B, stack={stack}B, spill_st={sp_st}B, spill_ld={sp_ld}B"
                )
        summary_rows.append(
            f"  {kname:40s} specs={len(specs):2d} max_regs={k_max_regs:3d} "
            f"max_smem={k_max_smem:6d}B stack={k_max_stack}B spills={k_max_st}/{k_max_ld}B"
        )

    print(f"\n[sm_103a PTXAS Audit] Checked {total_checked} specs across {len(entry_kernels)} Gen 20D kernels:")
    for row in summary_rows:
        print(row)
    assert not missing, f"Kernels with 0 compiled specializations (audit coverage gap): {missing}"
    assert not violations, "sm_103a PTXAS spill/SMEM violations:\n" + "\n".join(violations)


def _bench_walnut_base() -> VOSLoss:
    """Walnut locked R6* `VOSLoss(v2)` scalar config (from `bench_alf_power_sm103.build_walnut_vos_criterion`)."""
    base = VOSLoss(
        loss_version="v2", bce_weight=1.0, focal_weight=2.0, dice_weight=1.0, occ_weight=0.5,
        prompt_recon_weight=0.05, aux_weight=0.35, lovasz_weight=0.45, boundary_tversky_weight=0.10,
        occ_focal_gamma=1.5, occ_pos_weight=0.50, joint_empty_weight=0.15, empty_max_logit_weight=0.30,
        pass1_aux_weight=0.20, unc_weight=0.15,
    )
    base.set_ohem_top_frac(0.35)
    return base


def _bench_inputs(bsz: int, t_len: int, hw: int, seed: int = 7) -> dict[str, Any]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = torch.device("cuda")
    h = w = hw
    logits = (torch.randn((bsz, t_len, 1, h, w), generator=g, device=dev) * 2.0).to(torch.bfloat16)
    yy = torch.arange(h, device=dev).view(1, 1, 1, h, 1).float()
    xx = torch.arange(w, device=dev).view(1, 1, 1, 1, w).float()
    cy = torch.rand((bsz, t_len, 1, 1, 1), generator=g, device=dev) * h
    cx = torch.rand((bsz, t_len, 1, 1, 1), generator=g, device=dev) * w
    r = (0.05 + 0.2 * torch.rand((bsz, t_len, 1, 1, 1), generator=g, device=dev)) * h
    targets = (((yy - cy) ** 2 + (xx - cx) ** 2) <= r * r).float()
    absent = torch.rand((bsz, t_len), generator=g, device=dev) < 0.3
    absent[:, 0] = False
    targets[absent] = 0.0
    ign = torch.zeros((bsz, t_len, 1, h, w), device=dev)
    ign[:, :, :, :8, :] = 1.0
    ign[0, min(2, t_len - 1)] = 1.0  # one 100%-void_255 frame
    vf = torch.ones((bsz, t_len), device=dev)
    vf[-1, -1] = 0.0
    return {
        "mask_logits": logits,
        "target_masks": targets,
        "occ_logits": (torch.randn((bsz, t_len, 1), generator=g, device=dev) * 1.5).to(torch.bfloat16),
        "valid_frame_mask": vf,
        "ignore_pixel_mask": ign,
        "sample_weights": torch.linspace(0.8, 1.2, bsz, device=dev),
        "pass1_mask_logits_s4": (torch.randn((bsz, t_len, 1, h // 4, w // 4), generator=g, device=dev) * 1.5).to(torch.bfloat16),
        "unc_logits": (torch.randn((bsz, t_len, 1, h // 4, w // 4), generator=g, device=dev)).to(torch.bfloat16),
        "aux_mask_logits": [(torch.randn((bsz, t_len, 1, h // 4, w // 4), generator=g, device=dev) * 1.5).to(torch.bfloat16)],
    }


@NEED_CUDA
def test_proto_corr_aux_eager_and_compiled_parity() -> None:
    """Regression for #2092 [P1]: `corr_aux_dict` + `proto_loss_weight > 0` matches stock `VOSLossQ4` (eager & compiled)."""
    from second_opt.vos.metrics import VOSLoss

    dev = torch.device("cuda")
    torch.manual_seed(2092)
    B, T, H, W, Hp, Wp, C = 2, 4, 32, 32, 8, 8, 64
    logits = torch.randn((B, T, 1, H, W), device=dev, dtype=torch.bfloat16)
    targets = torch.zeros((B, T, 1, H, W), device=dev)
    targets[:, :, :, 8:20, 8:20] = 1.0
    occ = torch.randn((B, T, 1), device=dev, dtype=torch.bfloat16)
    q_s = (torch.ones((B, T, Hp, Wp, C), device=dev) + 0.1 * torch.randn((B, T, Hp, Wp, C), device=dev)).to(torch.bfloat16)
    k_s = (torch.ones((B, T, Hp, Wp, C), device=dev) + 0.1 * torch.randn((B, T, Hp, Wp, C), device=dev)).to(torch.bfloat16)

    for compile_core in (False, True):
        base_ref = _bench_walnut_base()
        base_g20 = _bench_walnut_base()
        c_ref = VOSLossQ4(base_ref, device=dev, compile_core=compile_core, proto_loss_weight=0.25)
        c_g20 = VOSLossQ4Gen20D(base_g20, device=dev, compile_core=compile_core, proto_loss_weight=0.25)

        def _run(crit: nn.Module) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            ml = logits.detach().clone().requires_grad_(True)
            ol = occ.detach().clone().requires_grad_(True)
            q_ = q_s.detach().clone().requires_grad_(True)
            k_ = k_s.detach().clone().requires_grad_(True)
            ca = {"q": q_, "k": k_, "hw": (Hp, Wp)}
            loss, m = crit(ml, targets, occ_logits=ol, corr_aux_dict=ca, return_metrics=True)
            loss.backward()
            assert torch.isfinite(loss) and m.get("loss_proto", 0.0) > 0.0, m
            return loss.detach(), ml.grad.detach(), q_.grad.detach(), k_.grad.detach()

        l_ref, gm_ref, gq_ref, gk_ref = _run(c_ref)
        l_g20, gm_g20, gq_g20, gk_g20 = _run(c_g20)
        torch.testing.assert_close(l_g20, l_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(gm_g20.float(), gm_ref.float(), atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(gq_g20.float(), gq_ref.float(), atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(gk_g20.float(), gk_ref.float(), atol=5e-3, rtol=5e-3)


def _bench_one(crit: nn.Module, inp: dict[str, Any], warmup: int = 6, iters: int = 30) -> tuple[float, float, float]:
    """Return `(wall_median_ms, gpu_kernel_ms_per_iter, peak_extra_gb)`.

    `wall` is CUDA-event time per fwd+bwd step (includes host enqueue when CPU-bound); `gpu` is the summed
    device time of every CUDA kernel/memset per step from `torch.profiler` (the critical-path cost inside a
    GPU-bound training step where the host runs ahead of the trunk).
    """
    from torch.profiler import ProfilerActivity, profile

    leaves = {k: inp[k].detach().clone().requires_grad_(True) for k in ("mask_logits", "occ_logits", "pass1_mask_logits_s4", "unc_logits")}
    aux = [a.detach().clone().requires_grad_(True) for a in inp["aux_mask_logits"]]

    def _step() -> None:
        for t_ in list(leaves.values()) + aux:
            t_.grad = None
        loss, _ = crit(
            leaves["mask_logits"], inp["target_masks"], occ_logits=leaves["occ_logits"],
            valid_frame_mask=inp["valid_frame_mask"], ignore_pixel_mask=inp["ignore_pixel_mask"],
            sample_weights=inp["sample_weights"], pass1_mask_logits_s4=leaves["pass1_mask_logits_s4"],
            unc_logits=leaves["unc_logits"], aux_mask_logits=aux, return_metrics=False,
        )
        loss.backward()

    for _ in range(warmup):
        _step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    times: list[float] = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        _step()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    times.sort()
    peak_gb = (torch.cuda.max_memory_allocated() - base_mem) / 1e9
    n_prof = 10
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n_prof):
            _step()
        torch.cuda.synchronize()
    gpu_us = 0.0
    for ev in prof.key_averages():
        if ev.device_type.name == "CUDA":
            gpu_us += float(getattr(ev, "device_time_total", 0.0) or 0.0)
    return times[len(times) // 2], gpu_us / n_prof / 1e3, peak_gb


def run_benchmark() -> int:
    from second_opt.vos.regional_compile import CompilableVOSLoss

    torch.backends.cuda.matmul.allow_tf32 = True
    full_l14 = dict(
        empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5, occ_mode="ia_bce",
        boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5, tversky_gamma=1.33, lovasz_error_ordered=False,
    )
    variants: list[tuple[str, Any]] = [
        ("CompilableVOSLoss (compiled)", lambda b: CompilableVOSLoss(b, device="cuda", compile_core=True)),
        ("VOSLossQ4 baseline (eager)", lambda b: VOSLossQ4(b, device="cuda")),
        ("VOSLossQ4 baseline (compiled)", lambda b: VOSLossQ4(b, device="cuda", compile_core=True)),
        ("G20D L0-only defaults (eager)", lambda b: VOSLossQ4Gen20D(b, device="cuda")),
        ("G20D L0-L4 full, OHEM (eager)", lambda b: VOSLossQ4Gen20D(b, device="cuda", **full_l14)),
        ("G20D pure ASL ohem=0 (eager)", lambda b: VOSLossQ4Gen20D(b, device="cuda", ohem_weight=0.0, asl_focal_weight=12.0, asl_margin_neg=0.05, asl_poly1_eps=0.5, **full_l14)),
        ("G20D hybrid ohem.4+ASL6 (eager)", lambda b: VOSLossQ4Gen20D(b, device="cuda", ohem_weight=0.4, asl_focal_weight=6.0, asl_margin_neg=0.05, asl_poly1_eps=0.5, **full_l14)),
        ("G20D L0-L4 full, OHEM (compiled)", lambda b: VOSLossQ4Gen20D(b, device="cuda", compile_core=True, **full_l14)),
        ("G20D pure ASL ohem=0 (compiled)", lambda b: VOSLossQ4Gen20D(b, device="cuda", compile_core=True, ohem_weight=0.0, asl_focal_weight=12.0, asl_margin_neg=0.05, asl_poly1_eps=0.5, **full_l14)),
    ]
    shapes = [(8, 8, 512), (4, 16, 512)]
    n_rounds = 3
    print(f"device={torch.cuda.get_device_name(0)} torch={torch.__version__}")
    for bsz, t_len, hw in shapes:
        inp = _bench_inputs(bsz, t_len, hw)
        crits: dict[str, Any] = {}
        for name, mk in variants:
            try:
                crits[name] = mk(_bench_walnut_base())
            except Exception as exc:  # pragma: no cover - diagnostic
                print(f"  {name:36s} BUILD ERROR {type(exc).__name__}: {exc}")
        best: dict[str, tuple[float, float, float]] = {}
        for _r in range(n_rounds):  # interleaved rounds -> robust to shared-node CPU noise
            for name, crit in crits.items():
                try:
                    wall, gpu, peak = _bench_one(crit, inp)
                except Exception as exc:  # pragma: no cover - diagnostic
                    print(f"  {name:36s} ERROR {type(exc).__name__}: {exc}")
                    continue
                prev = best.get(name)
                best[name] = (min(wall, prev[0]) if prev else wall, min(gpu, prev[1]) if prev else gpu, peak)
        print(f"\n=== B={bsz} T={t_len} {hw}^2 fwd+bwd: wall = best-of-{n_rounds} median CUDA-event ms; gpu = profiler kernel ms/step ===")
        ref = best.get("VOSLossQ4 baseline (eager)")
        for name in crits:
            if name not in best:
                continue
            wall, gpu, peak = best[name]
            delta = "" if ref is None else f"  d_wall={wall - ref[0]:+.3f}  d_gpu={gpu - ref[1]:+.3f}"
            print(f"  {name:36s} wall {wall:7.3f}  gpu {gpu:7.3f}  peak {peak:5.2f} GB{delta}")
        del crits
        torch.cuda.empty_cache()
    return 0


def _run_standalone(mode: str = "all") -> int:
    cpu_tests = [
        test_zero_forbidden_imports_and_patcher_roundtrip,
        test_sbank_alignment_and_coupled_defaults,
        test_fake_tensor_cuda1_zero_sigabrt_1891,
        test_l0_ddp_2rank_gloo_exact_parity,
    ]
    gpu_tests = [
        test_baseline_parity_vs_stock_vos_loss_q4,
        test_proto_corr_aux_eager_and_compiled_parity,
        test_l0_occ_has_vp_guard_eliminates_void255_leak,
        test_l0_gpu_ddp_denom_sync_exact_parity,
        test_l1_ohem_visible_only,
        test_l1_empty_softcap_tau_identity_and_exact_grad,
        test_l1_decoupled_occ_focal_gamma_neg,
        test_l2_asl_poly_focal_and_ohem_skip,
        test_l2_asl_exact_kink_p_eq_m_neg,
        test_l3_occ_ia_bce_and_vfl_parity_and_detached_iou,
        test_l4_decoupled_boundary_tversky_and_focal_tversky,
        test_l4_uncertainty_ordered_lovasz,
        test_extreme_adversarial_stability_fp32_and_bf16,
        test_torch_compile_fullgraph_zero_recompiles_and_parity,
        test_ddp_static_graph_compiled_and_eager,
    ]
    spill_tests = [test_all_gen20d_triton_kernels_zero_spills_sm103a]

    if mode == "cpu":
        selected = cpu_tests
    elif mode == "gpu":
        selected = gpu_tests
    elif mode == "spills":
        selected = spill_tests
    else:
        selected = cpu_tests + gpu_tests + spill_tests

    passed = 0
    failed = 0
    skipped = 0
    for fn in selected:
        if getattr(fn, "_skip", False):
            print(f"[SKIP] {fn.__name__}: {getattr(fn, '_skip_reason', '')}")
            skipped += 1
            continue
        param_groups = getattr(fn, "_params", [])
        if not param_groups:
            cases: list[dict[str, Any]] = [{}]
        else:
            all_dicts: list[list[dict[str, Any]]] = []
            for names, values in param_groups:
                group_dicts: list[dict[str, Any]] = []
                for val in values:
                    if len(names) == 1:
                        group_dicts.append({names[0]: val})
                    else:
                        group_dicts.append(dict(zip(names, val)))
                all_dicts.append(group_dicts)
            cases = []
            for combo in itertools.product(*all_dicts):
                merged: dict[str, Any] = {}
                for d in combo:
                    merged.update(d)
                cases.append(merged)
        for kw in cases:
            label = fn.__name__ if not kw else f"{fn.__name__}({', '.join(f'{k}={v}' for k, v in kw.items())})"
            t0 = time.perf_counter()
            try:
                fn(**kw)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[PASS] {label} ({dt_ms:.1f} ms)")
                passed += 1
            except Exception as exc:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                print(f"[FAIL] {label} ({dt_ms:.1f} ms): {type(exc).__name__}: {exc}")
                import traceback
                traceback.print_exc()
                failed += 1
    print(f"\n=== Summary ({mode}): {passed} passed, {failed} failed, {skipped} skipped ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "gpu", "spills", "all", "bench"), default="all")
    args = parser.parse_args()
    if args.mode == "bench":
        sys.exit(run_benchmark())
    sys.exit(_run_standalone(args.mode))

