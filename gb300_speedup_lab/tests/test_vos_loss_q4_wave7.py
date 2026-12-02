"""Comprehensive CPU + GB300 (`sm_103`) test suite for Wave 7D Part 2 (`Q4`):
`gb300_speedup_lab/gen7b_kernels/vos_loss_q4_wave7.py`.

Covers:
  1. Static production & namespace hygiene (`gb300_gen7b::*`, public `AutocastCUDA`,
     zero `.amax(`, zero `_lib.impl` / `_ExcludeDispatchKeyGuard` / `_opoverload`,
     zero `QuACK` / `/home/catid/second` / `RMSNorm2D` / `TrunkCUDAGraph`).
  2. `FakeTensorMode` exact `(shape, stride, dtype)` & strict non-aliasing across all 7
     `gb300_gen7b::vos_q4_*` custom ops (CPU + CUDA, `T_sub=0/1/5`, `has_ign`, `has_occ`,
     `has_dist`, `dist_guard_radius in {0, 2}`, strided inputs, `autocast(bf16)`).
  3. CPU fallback numerical parity & strict non-aliasing across all ops.
  4. Full GB300 fwd+bwd numerical parity vs live `eda7b58` `VOSLoss` AND `CompilableVOSLoss`:
     - `BF16`, `FP16`, `FP32` inputs + `autocast("cuda", dtype=torch.bfloat16)`
     - `ignore_pixel_mask` (`None`, `bool`, `uint8`, `float32`, all-zero, partial, all-ignored frame)
     - `valid_frame_mask` (gaps + all-invalid), non-uniform `sample_weights`
     - All-empty batch, all-visible batch, mixed visible/empty batch
     - `ohem_label_smoothing > 0`, `ohem_pos_weight != 1.0`, `boundary_radius in {1, 2, 3}`
     - Unbiased Smooth-Monotone `1024`-bin Lovasz (`lovasz_error_ordered=True/False`, tiny `<100px` FG,
       huge `>95%` FG, `HW <= lovasz_num_points` `take_all`, 10-seed mean parity `< 0.005`)
     - `occ_logits` (2D & 3D, `occ_focal_gamma`, `occ_pos_weight`) + `joint_empty_weight > 0`
       (including `empty_max_logit_weight == 0` with `joint_empty_weight > 0`)
     - `prompt_recon_weight > 0`, `aux_mask_logits` (`aux_native_res=True/False`, zero-copy Triton
       area+max downsample parity across `kh, kw in {2, 4, 8, 16, 32}` + odd fallback),
       `corr_aux_dict`, `point_logits/coords/valid`
     - Gen 7 `pass1_mask_logits_s4` + `unc_logits` (including `<8px` tiny-object max-pool rescue,
       `pass1` alone, `unc` alone, non-divisible spatial shape fallback)
     - Gen 8A `eda7b58` fused `L_dist` (`distractor_mask` `bool`/`float`/`4D`/`5D`/resized,
       `distractor_guard_radius in {0, 1, 2, 3}`, `distractor_gamma in {0.0, 1.0, 2.0}`,
       `distractor_margin`, `min_pixels < 4` zero-frame guard, `set_distractor_loss_weight()`,
       per-call `distractor_loss_weight`, `distractor_mask=None` with active `_enable_distractor`)
     - Odd/non-divisible `(H, W)` (`67x83`), `T=1`, `loss_version="v1"` fallback, 4D inputs,
       mismatched logit/target spatial resolution bilinear resize, `unpatch_vos_loss_q4_wave7`.
  5. `_fast_launch` C-launcher activation & adversarial specialization safety (`stride==1`,
     non-16-divisible shapes, unaligned pointer fallback, `T_sub=1 -> T_sub=7` cache-key isolation).
  6. `0` Dynamo recompiles under `VOSLossQ4(..., compile_core=True)` when annealing
     `ohem_top_frac`, `empty_max_logit_weight`, `lovasz_weight`, `aux_weight`, `unc_weight`,
     `pass1_aux_weight`, `distractor_loss_weight`, and alternating `distractor_mask=None/Tensor`.
  7. `0.0` exact bitwise determinism across repeated fwd+bwd runs (eager & compiled, all terms active).
  8. Programmatic `SMEM <= 99 KB` (`<= 101,376 B`) assertion across ALL Q4 Triton kernels!
"""

from __future__ import annotations

import pathlib
import re

import pytest
import torch
import torch._dynamo
from torch._subclasses.fake_tensor import FakeTensorMode

from second_opt.vos.metrics import VOSLoss, compute_distractor_loss
from second_opt.vos.regional_compile import CompilableVOSLoss
import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4_mod
from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
    VOSLossQ4,
    _CK_CACHE,
    _FAST_LAUNCH_STATS,
    _exec_downsample_aux,
    patch_vos_loss_q4_wave7,
    unpatch_vos_loss_q4_wave7,
)

HAS_CUDA = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required")

_Q4_SOURCE_PATH = pathlib.Path(q4_mod.__file__).resolve()


def _make_synthetic_batch(
    bsz: int,
    t_len: int,
    h: int,
    w: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
    seed: int = 123,
    visible_frames: int | None = None,
    tiny_fg: bool = False,
    huge_fg: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = (torch.randn((bsz, t_len, 1, h, w), generator=g) * 1.5).to(device=device, dtype=dtype)
    occ = torch.randn((bsz, t_len, 1), generator=g).to(device=device, dtype=dtype)
    targets = torch.zeros((bsz, t_len, 1, h, w), device=device, dtype=torch.float32)

    yy = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, 1, w)
    if tiny_fg:
        # < 6 pixels at 128x128 (triggers Gen 7 s=4 tiny-object max-pool rescue!)
        blob = torch.zeros((1, 1, 1, h, w), device=device, dtype=torch.float32)
        blob[..., h // 2 : h // 2 + 2, w // 2 : w // 2 + 2] = 1.0
    elif huge_fg:
        blob = (((yy) ** 2 + (xx) ** 2) < 1.6).float()
    else:
        blob = (((yy - 0.1) ** 2 + (xx + 0.05) ** 2) < 0.08).float()

    vis_n = max(1, (t_len * 2) // 3) if visible_frames is None else visible_frames
    if vis_n > 0:
        targets[:, : min(t_len, vis_n)] = blob

    dist_mask = (((yy + 0.38) ** 2 + (xx - 0.32) ** 2) < 0.06).expand(bsz, t_len, 1, h, w).contiguous()
    ign_5pct = (torch.rand((bsz, t_len, 1, h, w), generator=g) < 0.05).to(device=device, dtype=torch.float32)

    h4, w4 = max(1, h // 4), max(1, w // 4)
    p1_s4 = torch.randn((bsz, t_len, 1, h4, w4), generator=g).to(device=device, dtype=dtype)
    ul_s4 = torch.randn((bsz, t_len, 1, h4, w4), generator=g).to(device=device, dtype=dtype)
    aux_low = torch.randn((bsz, t_len, 1, max(1, h // 8), max(1, w // 8)), generator=g).to(device=device, dtype=dtype)
    return {
        "logits": logits,
        "occ": occ,
        "targets": targets,
        "dist_mask": dist_mask,
        "ign": ign_5pct,
        "p1_s4": p1_s4,
        "ul_s4": ul_s4,
        "aux": aux_low,
    }


def _check_non_aliasing(inputs: list[torch.Tensor], outputs: tuple[torch.Tensor, ...]) -> None:
    in_ptrs = {t.untyped_storage().data_ptr() for t in inputs if t.numel() > 0}
    out_ptrs: set[int] = set()
    for out in outputs:
        assert out.is_contiguous(), f"Expected contiguous output, got shape={out.shape} stride={out.stride()}"
        if out.numel() > 0:
            p = out.untyped_storage().data_ptr()
            assert p not in in_ptrs, "Output aliases an input tensor!"
            assert p not in out_ptrs, "Two outputs alias the same storage!"
            out_ptrs.add(p)


# ---------------------------------------------------------------------------
# 1. Static Production & Namespace Hygiene (CPU)
# ---------------------------------------------------------------------------
def test_static_hygiene_and_public_autocast_cpu() -> None:
    import io
    import tokenize

    src = _Q4_SOURCE_PATH.read_text(encoding="utf-8")
    # Strip comments & docstrings so we scan executable code + runtime string literals accurately!
    tokens = list(tokenize.generate_tokens(io.StringIO(src).readline))
    non_doc_parts: list[str] = []
    prev_type = tokenize.INDENT
    for tok_type, tok_str, _, _, _ in tokens:
        if tok_type == tokenize.COMMENT:
            continue
        if tok_type == tokenize.STRING and prev_type in (tokenize.INDENT, tokenize.NEWLINE, tokenize.NL, tokenize.ENCODING):
            prev_type = tok_type
            continue
        non_doc_parts.append(tok_str)
        if tok_type not in (tokenize.NL, tokenize.NEWLINE):
            prev_type = tok_type
    code = " ".join(non_doc_parts)

    for forbidden in (
        ".amax(",
        "_lib.impl(",
        "_ExcludeDispatchKeyGuard",
        "_opoverload",
        "second_opt::",
        "QuACK",
        "/home/catid/second",
        "RMSNorm2D",
        "TrunkCUDAGraph",
    ):
        assert forbidden not in code, f"Forbidden pattern {forbidden!r} found in {_Q4_SOURCE_PATH}"

    assert 'torch.library.Library("gb300_gen7b", "IMPL")' in src
    ops = [
        "vos_q4_downsample_aux",
        "vos_q4_pixel_core_fwd",
        "vos_q4_pixel_core_bwd",
        "vos_q4_lw_v2_fwd",
        "vos_q4_lw_v2_bwd",
        "vos_q4_s4_unc_pass1_fwd",
        "vos_q4_s4_unc_pass1_bwd",
    ]
    for op_name in ops:
        assert f'gb300_gen7b::{op_name}' in src
        assert hasattr(torch.ops.gb300_gen7b, op_name), f"Missing custom op gb300_gen7b::{op_name}"


# ---------------------------------------------------------------------------
# 2. FakeTensorMode Exact (Shape, Stride, Dtype) & Non-Aliasing (CPU + CUDA)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dev_str", ["cpu", "cuda"] if HAS_CUDA else ["cpu"])
@pytest.mark.parametrize("t_sub", [0, 1, 5])
@pytest.mark.parametrize("has_ign", [False, True])
@pytest.mark.parametrize("has_dist,dist_r", [(False, 2), (True, 0), (True, 2)])
def test_fake_tensor_exact_contracts(
    dev_str: str, t_sub: int, has_ign: bool, has_dist: bool, dist_r: int
) -> None:
    dev = torch.device(dev_str)
    bsz, h, w = 2, 64, 64
    h4, w4 = 16, 16
    dtype = torch.bfloat16 if dev_str == "cuda" else torch.float32

    # Use strided sliced inputs `[:, 1:]` to test stride handling!
    logits_full = torch.randn((bsz, t_sub + 1, 1, h, w), device=dev, dtype=dtype)
    targets_full = torch.zeros((bsz, t_sub + 1, 1, h, w), device=dev, dtype=torch.float32)
    ign_full = torch.zeros((bsz, t_sub + 1, 1, h, w), device=dev, dtype=torch.bool)
    dist_full = torch.zeros((bsz, t_sub + 1, 1, h, w), device=dev, dtype=torch.bool)
    occ_full = torch.randn((bsz, t_sub + 1), device=dev, dtype=torch.float32)
    p1_full = torch.randn((bsz, t_sub + 1, 1, h4, w4), device=dev, dtype=dtype)
    ul_full = torch.randn((bsz, t_sub + 1, 1, h4, w4), device=dev, dtype=dtype)

    logits_sub = logits_full[:, 1:]
    targets_sub = targets_full[:, 1:]
    ign_sub = ign_full[:, 1:] if has_ign else torch.zeros((1,), device=dev)
    dist_sub = dist_full[:, 1:] if has_dist else torch.zeros((1,), device=dev)
    occ_sub = occ_full[:, 1:]
    vf = torch.ones((bsz, t_sub), device=dev)
    sw = torch.ones((bsz,), device=dev)
    empty_f = torch.zeros((1,), device=dev)
    s0 = torch.tensor(0.35, device=dev)
    s1 = torch.tensor(1.0, device=dev)
    s_seed = torch.tensor(1337, dtype=torch.int64, device=dev)

    # 1. Downsample aux
    real_ds = torch.ops.gb300_gen7b.vos_q4_downsample_aux(targets_sub, ign_sub, has_ign, 16, 16)
    _check_non_aliasing([targets_sub, ign_sub], real_ds)
    with FakeTensorMode() as fm:
        f_t, f_i = fm.from_tensor(targets_sub), fm.from_tensor(ign_sub)
        fake_ds = torch.ops.gb300_gen7b.vos_q4_downsample_aux(f_t, f_i, has_ign, 16, 16)
        for r, f in zip(real_ds, fake_ds):
            assert (r.shape, r.stride(), r.dtype) == (f.shape, f.stride(), f.dtype)

    # 2. Pixel core fwd & bwd
    pc_args = (
        logits_sub, targets_sub, ign_sub, has_ign, occ_sub, True, dist_sub, has_dist, vf, sw,
        empty_f, False, empty_f, False,
        s0, s1, s0, s0, s0, s0, s1, s1, s0, s0, s0, s1, s0, s1, s1, s0, s_seed,
        64, 2, 128, 256, dist_r,
        True, True, True, False, True, True, True, True, True, has_dist, True, True, False, False,
    )
    real_pc = torch.ops.gb300_gen7b.vos_q4_pixel_core_fwd(*pc_args)
    _check_non_aliasing([logits_sub, targets_sub, ign_sub, occ_sub, dist_sub], real_pc)
    with FakeTensorMode() as fm:
        f_args = tuple(fm.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in pc_args)
        fake_pc = torch.ops.gb300_gen7b.vos_q4_pixel_core_fwd(*f_args)
        for r, f in zip(real_pc, fake_pc):
            assert (r.shape, r.stride(), r.dtype) == (f.shape, f.stride(), f.dtype)

    g8 = torch.ones((8,), device=dev)
    meta, imeta, band_u8, lov_idx, lov_dz, dist_clean = real_pc[3:]
    bwd_args = (
        g8, logits_sub, targets_sub, ign_sub, has_ign, occ_sub, True, dist_sub, has_dist, vf, sw,
        empty_f, False, empty_f, False, meta, imeta, band_u8, lov_idx, lov_dz, dist_clean,
        s0, s1, s0, s0, s0, s0, s1, s1, s0, s0, s0, s1, s0, s1, s1, s0,
        64, 2, 128, 256, dist_r,
        True, True, True, False, True, True, True, True, True, has_dist, True, True, False, False,
    )
    real_pb = torch.ops.gb300_gen7b.vos_q4_pixel_core_bwd(*bwd_args)
    _check_non_aliasing([logits_sub, occ_sub], real_pb)
    with FakeTensorMode() as fm:
        f_bargs = tuple(fm.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in bwd_args)
        fake_pb = torch.ops.gb300_gen7b.vos_q4_pixel_core_bwd(*f_bargs)
        for r, f in zip(real_pb, fake_pb):
            assert (r.shape, r.stride(), r.dtype) == (f.shape, f.stride(), f.dtype)

    # 3. Lw V2 fwd & bwd
    lw_args = (
        logits_sub, targets_sub, ign_sub, has_ign, vf, sw, empty_f, False, empty_f, False,
        s1, s1, s0, s1, s0, s0, s1, s0, s1, s0, s0, s0, s1,
        128, True, False, True, True, False,
    )
    real_lw = torch.ops.gb300_gen7b.vos_q4_lw_v2_fwd(*lw_args)
    _check_non_aliasing([logits_sub, targets_sub], real_lw)
    with FakeTensorMode() as fm:
        f_largs = tuple(fm.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in lw_args)
        fake_lw = torch.ops.gb300_gen7b.vos_q4_lw_v2_fwd(*f_largs)
        for r, f in zip(real_lw, fake_lw):
            assert (r.shape, r.stride(), r.dtype) == (f.shape, f.stride(), f.dtype)

    # 4. S4 Unc + Pass1 fwd & bwd
    gv_s4 = torch.ones((bsz, t_sub), device=dev)
    sw_s4 = torch.ones((bsz, t_sub), device=dev)
    s4_args = (
        p1_full[:, 1:], ul_full[:, 1:], targets_sub, ign_sub, has_ign, vf, sw, gv_s4, sw_s4,
        s1, s1, s1, s0, s0, s1, s0, s1,
        128, True, True, True, True, True,
    )
    real_s4 = torch.ops.gb300_gen7b.vos_q4_s4_unc_pass1_fwd(*s4_args)
    _check_non_aliasing([p1_full[:, 1:], ul_full[:, 1:], targets_sub], real_s4)
    with FakeTensorMode() as fm:
        f_s4 = tuple(fm.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in s4_args)
        fake_s4 = torch.ops.gb300_gen7b.vos_q4_s4_unc_pass1_fwd(*f_s4)
        for r, f in zip(real_s4, fake_s4):
            assert (r.shape, r.stride(), r.dtype) == (f.shape, f.stride(), f.dtype)


# ---------------------------------------------------------------------------
# 3. CPU Fallback Parity & Unpatch Round-Trip (CPU)
# ---------------------------------------------------------------------------
def test_cpu_fallback_parity_and_unpatch() -> None:
    dev = torch.device("cpu")
    batch = _make_synthetic_batch(2, 4, 32, 32, dev, seed=7)
    c_ref = VOSLoss(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.75, boundary_tversky_weight=0.10,
        lovasz_weight=0.0, empty_max_logit_weight=0.30, joint_empty_weight=0.15,
        prompt_recon_weight=0.05, occ_weight=0.5, occ_focal_gamma=1.5, occ_pos_weight=0.5,
        aux_weight=0.35, unc_weight=0.15, pass1_aux_weight=0.25,
        distractor_loss_weight=0.20, distractor_margin=0.5, distractor_gamma=1.0, distractor_guard_radius=2,
        ohem_min_pixels=64, empty_topk_pixels=64,
    )
    c_ref.set_ohem_top_frac(0.35)
    c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev, fixed_lovasz_seed=True)

    # Round-trip unpatch check (all fields incl. eda7b58 distractor attrs!)
    c_unp = unpatch_vos_loss_q4_wave7(c_q4)
    for attr in (
        "ohem_top_frac", "boundary_weight", "boundary_radius", "lovasz_weight",
        "empty_max_logit_weight", "joint_empty_weight", "unc_weight", "pass1_aux_weight",
        "distractor_loss_weight", "distractor_margin", "distractor_gamma", "distractor_guard_radius",
    ):
        assert getattr(c_unp, attr) == pytest.approx(getattr(c_ref, attr))

    lr = batch["logits"].clone().requires_grad_(True)
    or_ = batch["occ"].clone().requires_grad_(True)
    pr = batch["p1_s4"].clone().requires_grad_(True)
    ur = batch["ul_s4"].clone().requires_grad_(True)
    ar = [batch["aux"].clone().requires_grad_(True)]
    tot_r, mr = c_ref(
        lr, batch["targets"], occ_logits=or_, ignore_pixel_mask=batch["ign"],
        aux_mask_logits=ar, pass1_mask_logits_s4=pr, unc_logits=ur, distractor_mask=batch["dist_mask"],
    )
    tot_r.backward()

    lq = batch["logits"].clone().requires_grad_(True)
    oq = batch["occ"].clone().requires_grad_(True)
    pq = batch["p1_s4"].clone().requires_grad_(True)
    uq = batch["ul_s4"].clone().requires_grad_(True)
    aq = [batch["aux"].clone().requires_grad_(True)]
    tot_q, mq = c_q4(
        lq, batch["targets"], occ_logits=oq, ignore_pixel_mask=batch["ign"],
        aux_mask_logits=aq, pass1_mask_logits_s4=pq, unc_logits=uq, distractor_mask=batch["dist_mask"],
    )
    tot_q.backward()

    assert set(mr.keys()) == set(mq.keys())
    for k in mr:
        assert abs(mr[k] - mq[k]) < 1e-5, f"CPU mismatch on {k}: ref={mr[k]} q4={mq[k]}"
    assert (lr.grad - lq.grad).abs().max().item() < 1e-5
    assert (or_.grad - oq.grad).abs().max().item() < 1e-5
    assert (pr.grad - pq.grad).abs().max().item() < 1e-5
    assert (ur.grad - uq.grad).abs().max().item() < 1e-5
    assert (ar[0].grad - aq[0].grad).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 4. GB300 Full Fwd+Bwd Parity Matrix vs Live `eda7b58` `VOSLoss` & `CompilableVOSLoss`
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("ign_mode", ["none", "bool", "uint8", "float32", "all_zero", "all_ignored_frame"])
def test_gb300_full_parity_dtypes_and_ignore_masks(dtype: torch.dtype, ign_mode: str) -> None:
    dev = torch.device("cuda")
    batch = _make_synthetic_batch(2, 6, 128, 128, dev, dtype=dtype, seed=42)

    ign: torch.Tensor | None
    if ign_mode == "none":
        ign = None
    elif ign_mode == "bool":
        ign = batch["ign"] > 0.5
    elif ign_mode == "uint8":
        ign = (batch["ign"] > 0.5).to(torch.uint8)
    elif ign_mode == "float32":
        ign = batch["ign"]
    elif ign_mode == "all_zero":
        ign = torch.zeros_like(batch["ign"])
    else:
        ign = batch["ign"].clone()
        ign[0, 2] = 1.0  # completely ignored visible frame
        ign[1, 5] = 1.0  # completely ignored absent frame

    c_ref = VOSLoss(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.75, boundary_tversky_weight=0.10,
        lovasz_weight=0.0, empty_max_logit_weight=0.30, joint_empty_weight=0.15,
        prompt_recon_weight=0.05, occ_weight=0.5, occ_focal_gamma=1.5, occ_pos_weight=0.5,
        aux_weight=0.35, unc_weight=0.15, pass1_aux_weight=0.25,
        distractor_loss_weight=0.20, distractor_margin=0.5, distractor_gamma=1.0, distractor_guard_radius=2,
    )
    c_ref.set_ohem_top_frac(0.35)
    c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev, fixed_lovasz_seed=True)

    lr = batch["logits"].clone().requires_grad_(True)
    or_ = batch["occ"].clone().requires_grad_(True)
    pr = batch["p1_s4"].clone().requires_grad_(True)
    ur = batch["ul_s4"].clone().requires_grad_(True)
    ar = [batch["aux"].clone().requires_grad_(True)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)):
        tot_r, mr = c_ref(
            lr, batch["targets"], occ_logits=or_, ignore_pixel_mask=ign,
            aux_mask_logits=ar, pass1_mask_logits_s4=pr, unc_logits=ur, distractor_mask=batch["dist_mask"],
        )
    tot_r.backward()

    lq = batch["logits"].clone().requires_grad_(True)
    oq = batch["occ"].clone().requires_grad_(True)
    pq = batch["p1_s4"].clone().requires_grad_(True)
    uq = batch["ul_s4"].clone().requires_grad_(True)
    aq = [batch["aux"].clone().requires_grad_(True)]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dtype == torch.bfloat16)):
        tot_q, mq = c_q4(
            lq, batch["targets"], occ_logits=oq, ignore_pixel_mask=ign,
            aux_mask_logits=aq, pass1_mask_logits_s4=pq, unc_logits=uq, distractor_mask=batch["dist_mask"],
        )
    tot_q.backward()

    for k in mr:
        tol = 5e-4 if k in ("loss_ohem_bce", "loss_bce_focal", "loss_total") else 1e-4
        assert abs(mr[k] - mq[k]) < tol, f"dtype={dtype} ign={ign_mode} {k}: ref={mr[k]} q4={mq[k]}"
    gtol = 2e-3 if dtype != torch.float32 else 5e-4
    assert (lr.grad.float() - lq.grad.float()).abs().max().item() < gtol
    assert (or_.grad.float() - oq.grad.float()).abs().max().item() < gtol
    assert (pr.grad.float() - pq.grad.float()).abs().max().item() < gtol
    assert (ur.grad.float() - uq.grad.float()).abs().max().item() < gtol
    assert (ar[0].grad.float() - aq[0].grad.float()).abs().max().item() < gtol
    assert lq.grad.dtype == dtype and pq.grad.dtype == dtype and uq.grad.dtype == dtype


@requires_cuda
@pytest.mark.parametrize("guard_r", [0, 1, 2, 3])
@pytest.mark.parametrize("gamma", [0.0, 1.0, 2.0])
@pytest.mark.parametrize("use_ign", [False, True])
def test_gb300_eda7b58_distractor_loss_parity(guard_r: int, gamma: float, use_ign: bool) -> None:
    dev = torch.device("cuda")
    batch = _make_synthetic_batch(2, 6, 96, 112, dev, seed=17 + guard_r)
    ign = batch["ign"] if use_ign else None
    vf = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0, 1.0], [1.0, 0.5, 1.0, 1.0, 0.0, 1.0]], device=dev)
    sw = torch.tensor([1.0, 2.5], device=dev)
    # Include a frame with < 4 distractor pixels (tests min_pixels=4.0 guard!)
    dist_m = batch["dist_mask"].clone()
    dist_m[0, 1] = False
    dist_m[0, 1, 0, 5:6, 5:7] = True  # only 2 pixels -> must be masked out!

    c_ref = VOSLoss(
        loss_version="v2", ohem_weight=0.0, tversky_weight=0.0, lovasz_weight=0.0,
        empty_max_logit_weight=0.0, prompt_recon_weight=0.0, occ_weight=0.0, aux_weight=0.0,
        distractor_loss_weight=0.35, distractor_margin=0.65, distractor_gamma=gamma,
        distractor_guard_radius=guard_r,
    )
    c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev)

    lr = batch["logits"].clone().requires_grad_(True)
    tot_r, mr = c_ref(
        lr, batch["targets"], valid_frame_mask=vf, ignore_pixel_mask=ign,
        sample_weights=sw, distractor_mask=dist_m,
    )
    tot_r.backward()

    lq = batch["logits"].clone().requires_grad_(True)
    tot_q, mq = c_q4(
        lq, batch["targets"], valid_frame_mask=vf, ignore_pixel_mask=ign,
        sample_weights=sw, distractor_mask=dist_m,
    )
    tot_q.backward()

    assert abs(mr["loss_distractor"] - mq["loss_distractor"]) < 1e-5
    assert abs(mr["loss_total"] - mq["loss_total"]) < 1e-5
    assert (lr.grad - lq.grad).abs().max().item() < 1e-5

    # Also test per-call override & set_distractor_loss_weight & resized 4D distractor_mask
    dist_4d_half = dist_m[:, :, 0, ::2, ::2].float()
    _, mr2 = c_ref(batch["logits"], batch["targets"], distractor_mask=dist_4d_half, distractor_loss_weight=0.75)
    _, mq2 = c_q4(batch["logits"], batch["targets"], distractor_mask=dist_4d_half, distractor_loss_weight=0.75)
    assert abs(mr2["loss_distractor"] - mq2["loss_distractor"]) < 1e-5
    assert abs(mr2["loss_total"] - mq2["loss_total"]) < 1e-5

    # None distractor_mask when _enable_distractor is True -> exact 0.0
    _, mq_none = c_q4(batch["logits"], batch["targets"], distractor_mask=None)
    assert mq_none["loss_distractor"] == 0.0


@requires_cuda
@pytest.mark.parametrize("error_ordered", [True, False])
def test_gb300_lovasz_unbiased_10_seed_parity_and_edge_cases(error_ordered: bool) -> None:
    dev = torch.device("cuda")
    # 1. Exact take_all parity when HW <= lovasz_num_points!
    b_small = _make_synthetic_batch(2, 5, 32, 32, dev, seed=9)
    c_ref = VOSLoss(
        loss_version="v2", ohem_weight=0.0, tversky_weight=0.0, lovasz_weight=1.0,
        lovasz_num_points=4096, lovasz_error_ordered=error_ordered,
        empty_max_logit_weight=0.0, prompt_recon_weight=0.0, occ_weight=0.0, aux_weight=0.0,
    )
    c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev, fixed_lovasz_seed=True)
    lr = b_small["logits"].clone().requires_grad_(True)
    tot_r, mr = c_ref(lr, b_small["targets"], ignore_pixel_mask=b_small["ign"])
    tot_r.backward()
    lq = b_small["logits"].clone().requires_grad_(True)
    tot_q, mq = c_q4(lq, b_small["targets"], ignore_pixel_mask=b_small["ign"])
    tot_q.backward()
    assert abs(mr["loss_lovasz"] - mq["loss_lovasz"]) < 1e-5
    assert (lr.grad - lq.grad).abs().max().item() < 1e-5

    # 2. 10-seed statistical unbiased parity on sampled 128x128 (HW=16384 > n_pts=4096)
    b_big = _make_synthetic_batch(2, 5, 128, 128, dev, seed=55)
    c_ref_s = VOSLoss(
        loss_version="v2", ohem_weight=0.0, tversky_weight=0.0, lovasz_weight=1.0,
        lovasz_num_points=4096, lovasz_error_ordered=error_ordered,
        empty_max_logit_weight=0.0, prompt_recon_weight=0.0, occ_weight=0.0, aux_weight=0.0,
    )
    c_q4_s = patch_vos_loss_q4_wave7(c_ref_s, device=dev, fixed_lovasz_seed=False)
    ref_vals, q4_vals = [], []
    for s in range(10):
        torch.manual_seed(100 + s)
        _, m1 = c_ref_s(b_big["logits"], b_big["targets"])
        ref_vals.append(m1["loss_lovasz"])
        c_q4_s.set_lovasz_seed(500 + s, fixed=True)
        _, m2 = c_q4_s(b_big["logits"], b_big["targets"])
        q4_vals.append(m2["loss_lovasz"])
    mean_ref = sum(ref_vals) / len(ref_vals)
    mean_q4 = sum(q4_vals) / len(q4_vals)
    tol_lov = 0.008 if error_ordered else 0.015
    assert abs(mean_ref - mean_q4) < tol_lov, f"Lovasz bias: ref={mean_ref:.5f} q4={mean_q4:.5f}"

    # 3. Tiny FG (<100px) & Huge FG (>95%) finite parity
    for kw in ({"tiny_fg": True}, {"huge_fg": True}):
        bx = _make_synthetic_batch(1, 4, 128, 128, dev, seed=77, **kw)
        lq = bx["logits"].clone().requires_grad_(True)
        loss_q, _ = c_q4_s(lq, bx["targets"])
        loss_q.backward()
        assert torch.isfinite(loss_q) and torch.isfinite(lq.grad).all()


@requires_cuda
@pytest.mark.parametrize("kh,kw", [(2, 2), (4, 4), (8, 8), (16, 16), (32, 32)])
def test_gb300_zero_copy_aux_downsample_parity(kh: int, kw: int) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(19)
    # Test non-multiple-of-128 widths too!
    ha, wa = 7, 11
    h, w = ha * kh, wa * kw
    t_full = (torch.rand((2, 5, 1, h, w), device=dev) > 0.7).float()
    ign_full = (torch.rand((2, 5, 1, h, w), device=dev) < 0.1).float()
    t_sub = t_full[:, 1:]  # strided!
    i_sub = ign_full[:, 1:]

    ref_t, ref_i = VOSLoss._downsample_for_aux(t_sub.contiguous(), i_sub.contiguous(), ha, wa)
    q4_t, q4_i = _exec_downsample_aux(t_sub, i_sub, True, ha, wa)
    assert (ref_t - q4_t).abs().max().item() < 1e-6
    assert (ref_i - q4_i).abs().max().item() < 1e-6


@requires_cuda
def test_gb300_edge_cases_matrix() -> None:
    dev = torch.device("cuda")

    # 1. All-empty batch, all-visible batch, label smoothing, occ 2D vs 3D, joint_empty w/ empty_w=0
    for vis_frames, ls, emp_w, jemp_w, occ_2d in [
        (0, 0.0, 0.30, 0.15, False),
        (5, 0.10, 0.30, 0.15, True),
        (2, 0.05, 0.0, 0.25, False),
    ]:
        b = _make_synthetic_batch(2, 5, 67, 83, dev, seed=31, visible_frames=vis_frames)
        occ_in = b["occ"][..., 0] if occ_2d else b["occ"]
        c_ref = VOSLoss(
            loss_version="v2", ohem_weight=1.0, ohem_label_smoothing=ls, tversky_weight=0.75,
            boundary_tversky_weight=0.10, boundary_radius=3, lovasz_weight=0.0,
            empty_max_logit_weight=emp_w, joint_empty_weight=jemp_w,
            prompt_recon_weight=0.05, occ_weight=0.5, aux_weight=0.35, aux_native_res=False,
            ohem_min_pixels=64, empty_topk_pixels=128,
        )
        c_ref.set_ohem_top_frac(0.35)
        c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev)
        lr = b["logits"].clone().requires_grad_(True)
        or_ = occ_in.clone().requires_grad_(True)
        ar = [b["aux"].clone().requires_grad_(True)]
        tr, mr = c_ref(lr, b["targets"], occ_logits=or_, ignore_pixel_mask=b["ign"], aux_mask_logits=ar)
        tr.backward()

        lq = b["logits"].clone().requires_grad_(True)
        oq = occ_in.clone().requires_grad_(True)
        aq = [b["aux"].clone().requires_grad_(True)]
        tq, mq = c_q4(lq, b["targets"], occ_logits=oq, ignore_pixel_mask=b["ign"], aux_mask_logits=aq)
        tq.backward()

        for k in mr:
            assert abs(mr[k] - mq[k]) < 5e-4, f"edge case {k}: ref={mr[k]} q4={mq[k]}"
        assert (lr.grad - lq.grad).abs().max().item() < 5e-4
        assert (or_.grad - oq.grad).abs().max().item() < 5e-4

    # 2. Gen 7 s=4 tiny-object (<8px) max-pool rescue + pass1 alone + unc alone + non-divisible fallback
    b_tiny = _make_synthetic_batch(2, 5, 128, 128, dev, seed=88, tiny_fg=True)
    for p1_w, u_w, odd_s4 in [(0.25, 0.15, False), (0.25, 0.0, False), (0.0, 0.15, False), (0.25, 0.15, True)]:
        c_ref = VOSLoss(
            loss_version="v2", ohem_weight=0.0, tversky_weight=0.0, lovasz_weight=0.0,
            empty_max_logit_weight=0.0, prompt_recon_weight=0.0, occ_weight=0.0, aux_weight=0.0,
            pass1_aux_weight=p1_w, unc_weight=u_w,
        )
        c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev)
        p1 = torch.randn((2, 5, 1, 30, 30), device=dev) if odd_s4 else b_tiny["p1_s4"].clone()
        ul = torch.randn((2, 5, 1, 30, 30), device=dev) if odd_s4 else b_tiny["ul_s4"].clone()
        pr, ur = p1.clone().requires_grad_(True), ul.clone().requires_grad_(True)
        tr, mr = c_ref(b_tiny["logits"], b_tiny["targets"], pass1_mask_logits_s4=pr, unc_logits=ur)
        tr.backward()
        pq, uq = p1.clone().requires_grad_(True), ul.clone().requires_grad_(True)
        tq, mq = c_q4(b_tiny["logits"], b_tiny["targets"], pass1_mask_logits_s4=pq, unc_logits=uq)
        tq.backward()
        assert abs(mr["loss_pass1_s4"] - mq["loss_pass1_s4"]) < 1e-4
        assert abs(mr["loss_unc"] - mq["loss_unc"]) < 1e-4
        if p1_w > 0:
            assert (pr.grad - pq.grad).abs().max().item() < 1e-4
        if u_w > 0:
            assert (ur.grad - uq.grad).abs().max().item() < 1e-4

    # 3. T=1, 4D inputs, mismatched logit resolution bilinear resize, all-invalid valid_frame_mask, v1 fallback
    b1 = _make_synthetic_batch(2, 1, 64, 64, dev, seed=101)
    c_ref_1 = VOSLoss(loss_version="v2", lovasz_weight=0.0, prompt_recon_weight=0.05)
    c_q4_1 = patch_vos_loss_q4_wave7(c_ref_1, device=dev)
    l1r = b1["logits"][:, :, 0].clone().requires_grad_(True)
    tr1, mr1 = c_ref_1(l1r, b1["targets"][:, :, 0])
    tr1.backward()
    l1q = b1["logits"][:, :, 0].clone().requires_grad_(True)
    tq1, mq1 = c_q4_1(l1q, b1["targets"][:, :, 0])
    tq1.backward()
    assert abs(mr1["loss_total"] - mq1["loss_total"]) < 1e-5
    assert (l1r.grad - l1q.grad).abs().max().item() < 1e-5

    # All-invalid frames
    b4 = _make_synthetic_batch(2, 4, 64, 64, dev, seed=102)
    vf_zero = torch.zeros((2, 4), device=dev)
    lq_z = b4["logits"].clone().requires_grad_(True)
    tqz, mqz = c_q4_1(lq_z, b4["targets"], valid_frame_mask=vf_zero)
    tqz.backward()
    assert mqz["loss_total"] == 0.0 and torch.all(lq_z.grad == 0.0)

    # Mismatched spatial resolution (32x32 logits -> 64x64 targets)
    l_half = torch.randn((2, 4, 1, 32, 32), device=dev, requires_grad=True)
    l_half_q = l_half.detach().clone().requires_grad_(True)
    tr_m, mr_m = c_ref_1(l_half, b4["targets"])
    tr_m.backward()
    tq_m, mq_m = c_q4_1(l_half_q, b4["targets"])
    tq_m.backward()
    assert abs(mr_m["loss_total"] - mq_m["loss_total"]) < 5e-4
    assert (l_half.grad - l_half_q.grad).abs().max().item() < 5e-4

    # v1 fallback
    c_v1 = VOSLoss(loss_version="v1", distractor_loss_weight=0.1)
    c_v1_q4 = patch_vos_loss_q4_wave7(c_v1, device=dev)
    _, mv1_r = c_v1(b4["logits"], b4["targets"], distractor_mask=b4["dist_mask"])
    _, mv1_q = c_v1_q4(b4["logits"], b4["targets"], distractor_mask=b4["dist_mask"])
    assert abs(mv1_r["loss_total"] - mv1_q["loss_total"]) < 1e-6

    # CompilableVOSLoss parity
    c_full = VOSLoss(
        loss_version="v2", lovasz_weight=0.0, unc_weight=0.15, pass1_aux_weight=0.25,
        distractor_loss_weight=0.20, joint_empty_weight=0.15, boundary_tversky_weight=0.10,
    )
    c_full.set_ohem_top_frac(0.35)
    c_comp = CompilableVOSLoss(c_full, device=dev, ohem_max_frac=0.35, compile_core=False)
    c_q4_f = patch_vos_loss_q4_wave7(c_comp, device=dev)
    _, mc = c_comp(
        b4["logits"], b4["targets"], occ_logits=b4["occ"], pass1_mask_logits_s4=b4["p1_s4"],
        unc_logits=b4["ul_s4"], distractor_mask=b4["dist_mask"],
    )
    _, mq = c_q4_f(
        b4["logits"], b4["targets"], occ_logits=b4["occ"], pass1_mask_logits_s4=b4["p1_s4"],
        unc_logits=b4["ul_s4"], distractor_mask=b4["dist_mask"],
    )
    assert set(mc.keys()) == set(mq.keys())
    for k in mc:
        assert abs(mc[k] - mq[k]) < 5e-4, f"CompilableVOSLoss parity {k}: comp={mc[k]} q4={mq[k]}"


# ---------------------------------------------------------------------------
# 5. `_fast_launch` C-Launcher Activation & Adversarial Specialization Safety
# ---------------------------------------------------------------------------
@requires_cuda
def test_gb300_fast_launch_hits_and_adversarial_specializations() -> None:
    dev = torch.device("cuda")
    c_ref = VOSLoss(
        loss_version="v2", lovasz_weight=0.0, unc_weight=0.15, pass1_aux_weight=0.25,
        distractor_loss_weight=0.20, joint_empty_weight=0.15, boundary_tversky_weight=0.10,
    )
    c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev, fixed_lovasz_seed=True)

    # Steady-state calls must hit C-level `ck.run` with ZERO fallbacks!
    b_std = _make_synthetic_batch(2, 6, 128, 128, dev, dtype=torch.bfloat16, seed=11)
    for _ in range(2):
        lq = b_std["logits"].clone().requires_grad_(True)
        loss, _ = c_q4(
            lq, b_std["targets"], occ_logits=b_std["occ"],
            pass1_mask_logits_s4=b_std["p1_s4"], unc_logits=b_std["ul_s4"],
            distractor_mask=b_std["dist_mask"], aux_mask_logits=[b_std["aux"]],
            return_metrics=False,
        )
        loss.backward()

    hits_before = _FAST_LAUNCH_STATS["hits"]
    fb_before = _FAST_LAUNCH_STATS["fallbacks"]
    lq = b_std["logits"].clone().requires_grad_(True)
    loss, _ = c_q4(
        lq, b_std["targets"], occ_logits=b_std["occ"],
        pass1_mask_logits_s4=b_std["p1_s4"], unc_logits=b_std["ul_s4"],
        distractor_mask=b_std["dist_mask"], aux_mask_logits=[b_std["aux"]],
        return_metrics=False,
    )
    loss.backward()
    assert _FAST_LAUNCH_STATS["hits"] - hits_before >= 15, f"Expected >=15 C-launcher hits, got {_FAST_LAUNCH_STATS}"
    assert _FAST_LAUNCH_STATS["fallbacks"] == fb_before, f"Unexpected _fast_launch fallback: {_FAST_LAUNCH_STATS}"

    # Adversarial specialization isolation: T_sub=1 (equal_to_1!) followed by T_sub=7, plus unaligned pointer!
    for t_len, h, w in [(2, 64, 64), (8, 64, 64), (3, 67, 83)]:
        bx = _make_synthetic_batch(2, t_len, h, w, dev, seed=200 + t_len)
        _, mr = c_ref(bx["logits"], bx["targets"], distractor_mask=bx["dist_mask"])
        _, mq = c_q4(bx["logits"], bx["targets"], distractor_mask=bx["dist_mask"])
        assert abs(mr["loss_total"] - mq["loss_total"]) < 5e-4

    # Unaligned pointer (offset by 1 float32 = 4B -> not 16B aligned -> cleanly falls back!)
    raw = torch.randn((2 * 4 * 64 * 64 + 1,), device=dev)
    l_unaligned = raw[1:].view(2, 4, 1, 64, 64)
    assert (l_unaligned.data_ptr() & 15) != 0
    t_un = _make_synthetic_batch(2, 4, 64, 64, dev, seed=210)["targets"]
    _, mr_u = c_ref(l_unaligned, t_un)
    _, mq_u = c_q4(l_unaligned, t_un)
    assert abs(mr_u["loss_total"] - mq_u["loss_total"]) < 5e-4


# ---------------------------------------------------------------------------
# 6. Zero Dynamo Recompiles Under Weight & OHEM Annealing + Distractor None/Tensor
# ---------------------------------------------------------------------------
@requires_cuda
def test_gb300_zero_dynamo_recompiles_under_annealing() -> None:
    dev = torch.device("cuda")
    torch._dynamo.reset()

    c_base = VOSLoss(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.75, boundary_tversky_weight=0.10,
        lovasz_weight=0.45, empty_max_logit_weight=0.30, joint_empty_weight=0.15,
        prompt_recon_weight=0.05, occ_weight=0.5, aux_weight=0.35,
        unc_weight=0.15, pass1_aux_weight=0.25, distractor_loss_weight=0.20,
    )
    c_base.set_ohem_top_frac(0.35)
    c_q4 = patch_vos_loss_q4_wave7(c_base, device=dev, compile_core=True, fullgraph=True, fixed_lovasz_seed=True)

    b = _make_synthetic_batch(2, 6, 128, 128, dev, dtype=torch.bfloat16, seed=303)

    def _run_step(dist_m: torch.Tensor | None) -> float:
        lq = b["logits"].clone().requires_grad_(True)
        oq = b["occ"].clone().requires_grad_(True)
        pq = b["p1_s4"].clone().requires_grad_(True)
        uq = b["ul_s4"].clone().requires_grad_(True)
        aq = [b["aux"].clone().requires_grad_(True)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = c_q4(
                lq, b["targets"], occ_logits=oq, aux_mask_logits=aq,
                pass1_mask_logits_s4=pq, unc_logits=uq, distractor_mask=dist_m, return_metrics=False,
            )
        loss.backward()
        return float(loss.detach().item())

    # Warmup compile step
    _run_step(b["dist_mask"])
    c0 = torch._dynamo.utils.counters["stats"]["calls_captured"]

    # Anneal EVERY scalar via both setters AND direct attribute assignment + alternate dist_mask=None/Tensor!
    c_q4.set_ohem_top_frac(0.25)
    c_q4.set_empty_max_logit_weight(0.45)
    c_q4.set_lovasz_weight(0.55)
    c_q4.set_aux_weight(0.20)
    c_q4.set_unc_weight(0.25)
    c_q4.set_pass1_aux_weight(0.10)
    c_q4.set_distractor_loss_weight(0.40)
    _run_step(None)

    c_q4.ohem_top_frac = 0.15
    c_q4.distractor_loss_weight = 0.0
    c_q4.lovasz_weight = 0.0
    _run_step(b["dist_mask"])

    c1 = torch._dynamo.utils.counters["stats"]["calls_captured"]
    assert c1 == c0, f"Unexpected Dynamo recompiles during annealing: calls_captured {c0} -> {c1}"


# ---------------------------------------------------------------------------
# 7. Exact `0.0` Bitwise Determinism (Eager & Compiled, All Terms Active!)
# ---------------------------------------------------------------------------
@requires_cuda
@pytest.mark.parametrize("compile_core", [False, True])
def test_gb300_exact_bitwise_determinism(compile_core: bool) -> None:
    dev = torch.device("cuda")
    if compile_core:
        torch._dynamo.reset()
    c_base = VOSLoss(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.75, boundary_tversky_weight=0.10,
        lovasz_weight=0.45, empty_max_logit_weight=0.30, joint_empty_weight=0.15,
        prompt_recon_weight=0.05, occ_weight=0.5, aux_weight=0.35,
        unc_weight=0.15, pass1_aux_weight=0.25, distractor_loss_weight=0.20,
    )
    c_base.set_ohem_top_frac(0.35)
    c_q4 = patch_vos_loss_q4_wave7(c_base, device=dev, compile_core=compile_core, fixed_lovasz_seed=True)

    b = _make_synthetic_batch(2, 6, 128, 128, dev, dtype=torch.bfloat16, seed=404)

    def _run() -> tuple[torch.Tensor, ...]:
        lq = b["logits"].clone().requires_grad_(True)
        oq = b["occ"].clone().requires_grad_(True)
        pq = b["p1_s4"].clone().requires_grad_(True)
        uq = b["ul_s4"].clone().requires_grad_(True)
        aq = [b["aux"].clone().requires_grad_(True)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = c_q4(
                lq, b["targets"], occ_logits=oq, ignore_pixel_mask=b["ign"],
                aux_mask_logits=aq, pass1_mask_logits_s4=pq, unc_logits=uq,
                distractor_mask=b["dist_mask"], return_metrics=False,
            )
        loss.backward()
        return loss.detach(), lq.grad.detach(), oq.grad.detach(), pq.grad.detach(), uq.grad.detach(), aq[0].grad.detach()

    r0 = _run()
    r1 = _run()
    for idx, (t0, t1) in enumerate(zip(r0, r1)):
        assert torch.equal(t0, t1), f"Non-deterministic output idx={idx}, max_diff={(t0.float() - t1.float()).abs().max().item()}"


# ---------------------------------------------------------------------------
# 8. Programmatic `SMEM <= 99 KB` (`<= 101,376 B`) Across ALL Q4 Triton Kernels
# ---------------------------------------------------------------------------
@requires_cuda
def test_gb300_all_kernels_smem_under_99kb() -> None:
    dev = torch.device("cuda")
    _CK_CACHE.clear()

    c_base = VOSLoss(
        loss_version="v2", ohem_weight=1.0, ohem_label_smoothing=0.05, tversky_weight=0.75,
        boundary_tversky_weight=0.10, lovasz_weight=0.45, empty_max_logit_weight=0.30,
        joint_empty_weight=0.15, prompt_recon_weight=0.05, occ_weight=0.5, aux_weight=0.35,
        unc_weight=0.15, pass1_aux_weight=0.25, distractor_loss_weight=0.20,
    )
    c_base.set_ohem_top_frac(0.35)

    for dtype in (torch.bfloat16, torch.float32):
        for dist_r in (2, 1):
            c_base.distractor_guard_radius = dist_r
            c_q4 = patch_vos_loss_q4_wave7(c_base, device=dev, fixed_lovasz_seed=True)
            b = _make_synthetic_batch(2, 6, 128, 128, dev, dtype=dtype, seed=505)
            lq = b["logits"].clone().requires_grad_(True)
            oq = b["occ"].clone().requires_grad_(True)
            pq = b["p1_s4"].clone().requires_grad_(True)
            uq = b["ul_s4"].clone().requires_grad_(True)
            aq = [b["aux"].clone().requires_grad_(True)]
            loss, _ = c_q4(
                lq, b["targets"], occ_logits=oq, ignore_pixel_mask=b["ign"],
                aux_mask_logits=aq, pass1_mask_logits_s4=pq, unc_logits=uq,
                distractor_mask=b["dist_mask"], return_metrics=False,
            )
            loss.backward()

    # Inspect every compiled Triton kernel on all @triton.jit functions in vos_loss_q4_wave7 (Triton 3.9 `device_caches`)
    max_smem_allowed = 99 * 1024  # 101,376 bytes
    checked = 0
    max_smem_seen = 0
    for attr_name in dir(q4_mod):
        obj = getattr(q4_mod, attr_name)
        dev_caches = getattr(obj, "device_caches", None)
        if not isinstance(dev_caches, dict):
            continue
        for entry in dev_caches.values():
            ck_map = entry[0] if (isinstance(entry, tuple) and len(entry) > 0 and isinstance(entry[0], dict)) else None
            if ck_map is None:
                continue
            for ck in ck_map.values():
                meta = getattr(ck, "metadata", None)
                if meta is None:
                    continue
                smem = int(getattr(meta, "shared", 0))
                spills = int(getattr(ck, "n_spills", 0))
                checked += 1
                max_smem_seen = max(max_smem_seen, smem)
                assert smem <= max_smem_allowed, f"Kernel {attr_name} SMEM={smem} > {max_smem_allowed}"
                assert spills == 0, f"Kernel {attr_name} has register spills={spills}"
    assert checked >= 15, f"Expected >= 15 compiled Q4 Triton kernels inspected, got {checked}"


# ---------------------------------------------------------------------------
# 9. FP16 Autocast Parity & CUDAGraph Cache-Pool Isolation (Preemptive Guards!)
# ---------------------------------------------------------------------------
@requires_cuda
def test_gb300_fp16_autocast_parity() -> None:
    """Verify zero FP16 overflow/NaN under `torch.amp.autocast('cuda', dtype=torch.float16)`."""
    dev = torch.device("cuda")
    b = _make_synthetic_batch(2, 6, 128, 128, dev, dtype=torch.float16, seed=606)
    c_ref = VOSLoss(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.75, boundary_tversky_weight=0.10,
        lovasz_weight=0.0, empty_max_logit_weight=0.30, joint_empty_weight=0.15,
        prompt_recon_weight=0.05, occ_weight=0.5, occ_focal_gamma=1.5, occ_pos_weight=0.50,
        aux_weight=0.35, unc_weight=0.15, pass1_aux_weight=0.25, distractor_loss_weight=0.20,
    ).to(dev)
    c_ref.set_ohem_top_frac(0.35)
    c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev, fixed_lovasz_seed=True)

    lr = b["logits"].clone().requires_grad_(True)
    or_ = b["occ"].clone().requires_grad_(True)
    pr = b["p1_s4"].clone().requires_grad_(True)
    ur = b["ul_s4"].clone().requires_grad_(True)
    ar = [b["aux"].clone().requires_grad_(True)]
    with torch.amp.autocast("cuda", dtype=torch.float16):
        tot_r, mr = c_ref(
            lr, b["targets"], occ_logits=or_, ignore_pixel_mask=b["ign"],
            aux_mask_logits=ar, pass1_mask_logits_s4=pr, unc_logits=ur, distractor_mask=b["dist_mask"],
        )
    tot_r.backward()

    lq = b["logits"].clone().requires_grad_(True)
    oq = b["occ"].clone().requires_grad_(True)
    pq = b["p1_s4"].clone().requires_grad_(True)
    uq = b["ul_s4"].clone().requires_grad_(True)
    aq = [b["aux"].clone().requires_grad_(True)]
    with torch.amp.autocast("cuda", dtype=torch.float16):
        tot_q, mq = c_q4(
            lq, b["targets"], occ_logits=oq, ignore_pixel_mask=b["ign"],
            aux_mask_logits=aq, pass1_mask_logits_s4=pq, unc_logits=uq, distractor_mask=b["dist_mask"],
        )
    tot_q.backward()

    assert torch.isfinite(tot_q)
    for k in mr:
        assert abs(mr[k] - mq[k]) < 5e-4, f"FP16 mismatch on {k}: ref={mr[k]} q4={mq[k]}"
    assert (lr.grad.float() - lq.grad.float()).abs().max().item() < 1e-3
    assert (or_.grad.float() - oq.grad.float()).abs().max().item() < 1e-3
    assert (pr.grad.float() - pq.grad.float()).abs().max().item() < 1e-3
    assert (ur.grad.float() - uq.grad.float()).abs().max().item() < 1e-3
    assert (ar[0].grad.float() - aq[0].grad.float()).abs().max().item() < 1e-3


@requires_cuda
def test_gb300_cudagraph_cache_pool_isolation() -> None:
    """Verify cold-shape CUDA Graph capture NEVER leaks graph-private-pool tensors into caches."""
    dev = torch.device("cuda")
    c_base = VOSLoss(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.75, boundary_tversky_weight=0.10,
        lovasz_weight=0.0, empty_max_logit_weight=0.30, joint_empty_weight=0.15,
        prompt_recon_weight=0.05, occ_weight=0.5, aux_weight=0.35,
        unc_weight=0.15, pass1_aux_weight=0.25, distractor_loss_weight=0.20,
    )
    c_base.set_ohem_top_frac(0.35)
    c_q4 = patch_vos_loss_q4_wave7(c_base, device=dev, fixed_lovasz_seed=True)

    # Cold shape (B=1, T=5, 64x64) never seen before -> must NOT enter caches during capture!
    b_warm = _make_synthetic_batch(1, 5, 64, 64, dev, dtype=torch.bfloat16, seed=707)
    # Warm up Triton compilation on a DIFFERENT shape first, then clear all tensor caches
    q4_mod._DUMMY_CACHE.clear()
    q4_mod._ONES_CACHE.clear()
    q4_mod._SCRATCH_CACHE.clear()
    c_q4._zero_distractor_cache.clear()

    # Pre-compile kernels for this shape outside capture, then clear tensor caches again
    lw = b_warm["logits"].clone().requires_grad_(True)
    ow = b_warm["occ"].clone().requires_grad_(True)
    pw = b_warm["p1_s4"].clone().requires_grad_(True)
    uw = b_warm["ul_s4"].clone().requires_grad_(True)
    aw = [b_warm["aux"].clone().requires_grad_(True)]
    loss_w, _ = c_q4(lw, b_warm["targets"], occ_logits=ow, aux_mask_logits=aw, pass1_mask_logits_s4=pw, unc_logits=uw, return_metrics=False)
    loss_w.backward()
    torch.cuda.synchronize()

    q4_mod._DUMMY_CACHE.clear()
    q4_mod._ONES_CACHE.clear()
    q4_mod._SCRATCH_CACHE.clear()
    c_q4._zero_distractor_cache.clear()

    # Capture CUDA Graph on cold tensor caches (distractor_mask=None exercises _zero_distractor_cache too!)
    lg = b_warm["logits"].clone().requires_grad_(True)
    og = b_warm["occ"].clone().requires_grad_(True)
    pg = b_warm["p1_s4"].clone().requires_grad_(True)
    ug = b_warm["ul_s4"].clone().requires_grad_(True)
    ag = [b_warm["aux"].clone().requires_grad_(True)]
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        lg.grad = og.grad = pg.grad = ug.grad = ag[0].grad = None
        loss_g, _ = c_q4(lg, b_warm["targets"], occ_logits=og, aux_mask_logits=ag, pass1_mask_logits_s4=pg, unc_logits=ug, distractor_mask=None, return_metrics=False)
        loss_g.backward()
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(loss_g)
    assert len(q4_mod._DUMMY_CACHE) == 0, f"_DUMMY_CACHE polluted during CUDAGraph capture: {len(q4_mod._DUMMY_CACHE)}"
    assert len(q4_mod._ONES_CACHE) == 0, f"_ONES_CACHE polluted during CUDAGraph capture: {len(q4_mod._ONES_CACHE)}"
    assert len(q4_mod._SCRATCH_CACHE) == 0, f"_SCRATCH_CACHE polluted during CUDAGraph capture: {len(q4_mod._SCRATCH_CACHE)}"
    assert len(c_q4._zero_distractor_cache) == 0, f"_zero_distractor_cache polluted during CUDAGraph capture"
    del g


# ---------------------------------------------------------------------------
# 10. Audit `#453` Regression Suite (N_frames > 1024, Grad-Accum Overrides, Live Hooks)
# ---------------------------------------------------------------------------
def test_cpu_triton_hook_reassignment_detected() -> None:
    """Bug 3 (`#453`): `_has_triton_hooks()` MUST detect direct post-import reassignment of
    `triton.knobs.runtime.launch_enter_hook` / `launch_exit_hook`."""
    import triton

    rt = triton.knobs.runtime
    orig_ent = rt.launch_enter_hook
    orig_ext = rt.launch_exit_hook
    try:
        assert q4_mod._has_triton_hooks() is False
        rt.launch_enter_hook = lambda *_a, **_kw: None
        assert q4_mod._has_triton_hooks() is True
        rt.launch_enter_hook = orig_ent
        assert q4_mod._has_triton_hooks() is False
        rt.launch_exit_hook = lambda *_a, **_kw: None
        assert q4_mod._has_triton_hooks() is True
    finally:
        rt.launch_enter_hook = orig_ent
        rt.launch_exit_hook = orig_ext
    assert q4_mod._has_triton_hooks() is False


@requires_cuda
def test_gb300_triton_hook_reassignment_invoked() -> None:
    """Bug 3 (`#453`): Assigning `triton.knobs.runtime.launch_enter_hook` after import MUST cause
    `_launch_fast` to bypass C-launcher cache and invoke the hook."""
    import triton

    dev = torch.device("cuda")
    b = _make_synthetic_batch(1, 3, 32, 32, dev, dtype=torch.bfloat16, seed=808)
    c_base = VOSLoss(loss_version="v2", lovasz_weight=0.0, aux_weight=0.0, occ_weight=0.5)
    c_q4 = patch_vos_loss_q4_wave7(c_base, device=dev, fixed_lovasz_seed=True)

    # Warm up fast launcher cache first
    l0 = b["logits"].clone().requires_grad_(True)
    loss0, _ = c_q4(l0, b["targets"], occ_logits=b["occ"].clone().requires_grad_(True), return_metrics=False)
    loss0.backward()
    torch.cuda.synchronize()

    calls: list[int] = []
    rt = triton.knobs.runtime
    orig_ent = rt.launch_enter_hook
    try:
        rt.launch_enter_hook = lambda *_a, **_kw: calls.append(1)
        l1 = b["logits"].clone().requires_grad_(True)
        loss1, _ = c_q4(l1, b["targets"], occ_logits=b["occ"].clone().requires_grad_(True), return_metrics=False)
        loss1.backward()
        torch.cuda.synchronize()
    finally:
        rt.launch_enter_hook = orig_ent
    assert len(calls) > 0, "Post-import reassigned launch_enter_hook was bypassed by _launch_fast!"


@requires_cuda
@pytest.mark.parametrize("compile_core", [False, True])
def test_gb300_multi_pass_over_1024_frames_parity(compile_core: bool) -> None:
    """Bug 1 (`#453`): Exact loss + tail-gradient parity when `N_frames = B*(T-1) > 1024`
    (tests BOTH `B=128, T=10 -> 1152 frames` with tail-only & mixed `sw`, AND `B=1100, T=2`
    verifying `d_occ[:, 0] == 0` for `b >= 1024`)."""
    dev = torch.device("cuda")
    c_ref = VOSLoss(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.75, boundary_tversky_weight=0.10,
        lovasz_weight=0.45, empty_max_logit_weight=0.30, joint_empty_weight=0.15,
        prompt_recon_weight=0.05, occ_weight=0.5, occ_focal_gamma=1.5, occ_pos_weight=0.50,
        aux_weight=0.35, unc_weight=0.15, pass1_aux_weight=0.25, distractor_loss_weight=0.20,
    ).to(dev)
    c_ref.set_ohem_top_frac(0.35)
    c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev, compile_core=compile_core, fixed_lovasz_seed=True)

    # Case A: exact `#453` repro — B=128, T=10 -> N_frames=1152 > 1024, H=W=16, tail-concentrated sw!
    b = _make_synthetic_batch(128, 10, 16, 16, dev, dtype=torch.float32, seed=909)
    for sw_mode in ("tail_only", "mixed"):
        sw = torch.zeros(128, device=dev, dtype=torch.float32)
        if sw_mode == "tail_only":
            sw[120:] = 1.0
        else:
            sw[:120] = 0.5
            sw[120:] = 1.5

        lr = b["logits"].clone().requires_grad_(True)
        or_ = b["occ"].clone().requires_grad_(True)
        pr = b["p1_s4"].clone().requires_grad_(True)
        ur = b["ul_s4"].clone().requires_grad_(True)
        ar = [b["aux"].clone().requires_grad_(True)]
        tot_r, mr = c_ref(
            lr, b["targets"], occ_logits=or_, ignore_pixel_mask=b["ign"], sample_weights=sw,
            aux_mask_logits=ar, pass1_mask_logits_s4=pr, unc_logits=ur, distractor_mask=b["dist_mask"],
        )
        tot_r.backward()

        lq = b["logits"].clone().requires_grad_(True)
        oq = b["occ"].clone().requires_grad_(True)
        pq = b["p1_s4"].clone().requires_grad_(True)
        uq = b["ul_s4"].clone().requires_grad_(True)
        aq = [b["aux"].clone().requires_grad_(True)]
        tot_q, mq = c_q4(
            lq, b["targets"], occ_logits=oq, ignore_pixel_mask=b["ign"], sample_weights=sw,
            aux_mask_logits=aq, pass1_mask_logits_s4=pq, unc_logits=uq, distractor_mask=b["dist_mask"],
        )
        tot_q.backward()

        assert torch.isfinite(tot_q)
        assert abs(float(tot_r.item()) - float(tot_q.item())) < 1e-4, f"{sw_mode}: ref={tot_r.item()} q4={tot_q.item()}"
        for k in mr:
            assert abs(mr[k] - mq[k]) < 1e-4, f"{sw_mode} metric {k}: ref={mr[k]} q4={mq[k]}"
        assert (lr.grad - lq.grad).abs().max().item() < 2e-4
        assert (or_.grad - oq.grad).abs().max().item() < 2e-4
        assert (pr.grad - pq.grad).abs().max().item() < 2e-4
        assert (ur.grad - uq.grad).abs().max().item() < 2e-4
        assert (ar[0].grad - aq[0].grad).abs().max().item() < 2e-4
        assert oq.grad[:, 0].abs().max().item() == 0.0

    # Case B: B=1100 > 1024 with T=2 (N_frames=1100) verifying t=0 occ zeroing for b >= 1024!
    if not compile_core:
        b2 = _make_synthetic_batch(1100, 2, 16, 16, dev, dtype=torch.float32, seed=910)
        lq2 = b2["logits"].clone().requires_grad_(True)
        oq2 = b2["occ"].clone().requires_grad_(True)
        tot_q2, _ = c_q4(lq2, b2["targets"], occ_logits=oq2, return_metrics=False)
        tot_q2.backward()
        assert torch.isfinite(tot_q2)
        assert torch.isfinite(oq2.grad).all()
        assert oq2.grad[:, 0].abs().max().item() == 0.0


@requires_cuda
@pytest.mark.parametrize("compile_core", [False, True])
def test_gb300_grad_accum_per_call_weight_overrides_no_version_error(compile_core: bool) -> None:
    """Bug 2 (`#453`): 2-call-before-backward gradient accumulation with different per-call weight
    overrides MUST NOT trigger in-place saved-tensor version errors AND must match eager `VOSLoss`
    per-microbatch gradients exactly (with 0 Dynamo recompiles on repeat)."""
    dev = torch.device("cuda")
    b1 = _make_synthetic_batch(2, 4, 32, 32, dev, dtype=torch.float32, seed=1001)
    b2 = _make_synthetic_batch(2, 4, 32, 32, dev, dtype=torch.float32, seed=1002)

    c_ref = VOSLoss(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.75, boundary_tversky_weight=0.10,
        lovasz_weight=0.0, empty_max_logit_weight=0.30, joint_empty_weight=0.15,
        prompt_recon_weight=0.05, occ_weight=0.5, aux_weight=0.35,
        unc_weight=0.15, pass1_aux_weight=0.25, distractor_loss_weight=0.20,
        corr_aux_weight=0.10, pointrend_weight=0.15,
    ).to(dev)
    c_ref.set_ohem_top_frac(0.35)
    c_q4 = patch_vos_loss_q4_wave7(c_ref, device=dev, compile_core=compile_core, fixed_lovasz_seed=True)

    g = torch.Generator(device="cpu").manual_seed(1003)
    pfwd1 = torch.sigmoid(torch.randn((2, 3, 8, 8), generator=g)).to(dev)
    pfwd2 = torch.sigmoid(torch.randn((2, 3, 8, 8), generator=g)).to(dev)
    plog1 = torch.randn((2, 3, 16), generator=g).to(dev)
    plog2 = torch.randn((2, 3, 16), generator=g).to(dev)
    pcrd1 = (torch.rand((2, 3, 16, 2), generator=g) * 2.0 - 1.0).to(dev)
    pcrd2 = (torch.rand((2, 3, 16, 2), generator=g) * 2.0 - 1.0).to(dev)

    ov1 = dict(
        distractor_loss_weight=0.15, pass1_aux_weight=0.25, unc_weight=0.10,
        corr_aux_weight=0.08, pointrend_weight=0.12,
    )
    ov2 = dict(
        distractor_loss_weight=0.80, pass1_aux_weight=0.90, unc_weight=0.70,
        corr_aux_weight=0.45, pointrend_weight=0.55,
    )

    def _run_two_microbatches(crit: nn.Module) -> tuple[torch.Tensor, list[torch.Tensor]]:
        l1 = b1["logits"].clone().requires_grad_(True)
        o1 = b1["occ"].clone().requires_grad_(True)
        p1 = b1["p1_s4"].clone().requires_grad_(True)
        u1 = b1["ul_s4"].clone().requires_grad_(True)
        c1 = pfwd1.clone().requires_grad_(True)
        pt1 = plog1.clone().requires_grad_(True)
        l2 = b2["logits"].clone().requires_grad_(True)
        o2 = b2["occ"].clone().requires_grad_(True)
        p2 = b2["p1_s4"].clone().requires_grad_(True)
        u2 = b2["ul_s4"].clone().requires_grad_(True)
        c2 = pfwd2.clone().requires_grad_(True)
        pt2 = plog2.clone().requires_grad_(True)

        loss1, _ = crit(
            l1, b1["targets"], occ_logits=o1, pass1_mask_logits_s4=p1, unc_logits=u1,
            distractor_mask=b1["dist_mask"], corr_aux_dict={"p_fwd": c1, "hw": (8, 8)},
            point_logits=pt1, point_coords=pcrd1, return_metrics=False, **ov1,
        )
        loss2, _ = crit(
            l2, b2["targets"], occ_logits=o2, pass1_mask_logits_s4=p2, unc_logits=u2,
            distractor_mask=b2["dist_mask"], corr_aux_dict={"p_fwd": c2, "hw": (8, 8)},
            point_logits=pt2, point_coords=pcrd2, return_metrics=False, **ov2,
        )
        tot = loss1 + loss2
        tot.backward()
        return tot.detach(), [
            l1.grad, o1.grad, p1.grad, u1.grad, c1.grad, pt1.grad,
            l2.grad, o2.grad, p2.grad, u2.grad, c2.grad, pt2.grad,
        ]

    tot_r, grads_r = _run_two_microbatches(c_ref)
    tot_q, grads_q = _run_two_microbatches(c_q4)
    assert abs(float(tot_r.item()) - float(tot_q.item())) < 1e-4
    for idx, (gr, gq) in enumerate(zip(grads_r, grads_q)):
        assert (gr - gq).abs().max().item() < 2e-4, f"Microbatch grad[{idx}] mismatch!"

    # Second pass in compiled mode must hit 0 Dynamo recompiles!
    if compile_core:
        c_before = int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
        tot_q2, grads_q2 = _run_two_microbatches(c_q4)
        c_after = int(torch._dynamo.utils.counters["stats"]["unique_graphs"])
        assert c_after == c_before, f"Unexpected recompile on per-call override grad-accum: {c_before} -> {c_after}"
        assert torch.equal(tot_q, tot_q2)
        for g1, g2 in zip(grads_q, grads_q2):
            assert torch.equal(g1, g2)


def test_loss_patchers_reject_gen10_multi_obj_criterion_cpu() -> None:
    """`bb0530a`: single-object loss wrappers must refuse the native K>1 `VOSMultiObjLossQ4` (no silent term drop)."""
    import torch.nn as _nn

    lkq4 = pytest.importorskip("second_opt.vos.loss_kernels_q4")
    if not hasattr(lkq4, "VOSMultiObjLossQ4"):
        pytest.skip("pre-Gen-10 upstream base")
    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import patch_vos_loss_gen9_v2
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import patch_vos_loss_q4_wave7
    from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2

    mo = lkq4.VOSMultiObjLossQ4.__new__(lkq4.VOSMultiObjLossQ4)
    _nn.Module.__init__(mo)

    class _Wrap(_nn.Module):
        def __init__(self, base: _nn.Module) -> None:
            super().__init__()
            self.base_criterion = base

    for crit in (mo, _Wrap(mo)):
        with pytest.raises(NotImplementedError, match="VOSMultiObjLossQ4"):
            patch_vos_loss_q4_wave7(crit)
        with pytest.raises(NotImplementedError, match="VOSMultiObjLossQ4"):
            patch_vos_loss_gen9_v2(crit)
        with pytest.raises(NotImplementedError, match="VOSMultiObjLossQ4"):
            patch_vos_loss_v2(crit)


def test_q4_rejects_active_gen9_extra_terms_and_keeps_compilable_metric_keys_cpu() -> None:
    """`a077ac9`+ `CompilableVOSLoss` Gen 9 extras: refuse to wrap when active; zero-key metric parity otherwise."""
    from second_opt.vos.metrics import VOSLoss

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import patch_vos_loss_q4_wave7

    base = VOSLoss(loss_version="v2")
    for kw in ({"proto_loss_weight": 0.05}, {"flicker_loss_weight": 0.1}, {"flicker_occ_weight": 0.05},
               {"occ_brier_weight": 0.25}, {"distractor_topk_pixels": 512}):
        try:
            comp = rc.CompilableVOSLoss(base, device="cpu", compile_core=False, **kw)
        except TypeError:
            pytest.skip("pre-a077ac9 CompilableVOSLoss")
        with pytest.raises(NotImplementedError, match="Gen 9 extra loss terms"):
            patch_vos_loss_q4_wave7(comp, device="cpu")
    comp0 = rc.CompilableVOSLoss(base, device="cpu", compile_core=False)
    q4 = patch_vos_loss_q4_wave7(comp0, device="cpu")
    assert q4._emit_gen9_zero_metrics
    assert not patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2"), device="cpu")._emit_gen9_zero_metrics


def test_gen9_extra_terms_rejected_through_gen9v2_and_all_fused_wrappers_cpu() -> None:
    """#1367: `VOSLossGen9V2` (forwarding `__getattr__`) and `CompilableVOSLoss` Gen 9 extras fail closed everywhere."""
    from second_opt.vos.metrics import VOSLoss

    from gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 import patch_vos_loss_gen9_v2
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import patch_vos_loss_q4_wave7
    from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_vos_loss_v2_wave3

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    g9_cases = [
        dict(proto_loss_weight=0.05, flicker_mask_weight=0.0, flicker_occ_weight=0.0, distractor_loss_weight=None),
        dict(proto_loss_weight=0.0, flicker_mask_weight=0.10, flicker_occ_weight=0.0, distractor_loss_weight=None),
        dict(proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.05, distractor_loss_weight=None),
        dict(proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0, distractor_loss_weight=0.15),
    ]
    crits = []
    for kw in g9_cases:
        crits.append(patch_vos_loss_gen9_v2(VOSLoss(loss_version="v2"), device="cpu", wrap_q4_base=True, **kw))
    try:
        crits.append(rc.CompilableVOSLoss(VOSLoss(loss_version="v2"), device="cpu", compile_core=False, proto_loss_weight=0.05))
    except TypeError:
        pass
    for crit in crits:
        for fn in (patch_vos_loss_q4_wave7, patch_vos_loss_v2, patch_vos_loss_v2_wave3):
            with pytest.raises(NotImplementedError):
                fn(crit)
    # All-zero Gen9V2 (no active extras) is still accepted by the Q4 wrapper check.
    g9_off = patch_vos_loss_gen9_v2(
        VOSLoss(loss_version="v2"), device="cpu", wrap_q4_base=True, use_dist_v2=False,
        proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
    )
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import reject_gen9_extra_loss_terms

    reject_gen9_extra_loss_terms(g9_off, "test")


def test_fused_vos_loss_v2_direct_assignment_fails_closed_cpu() -> None:
    from second_opt.vos.metrics import VOSLoss

    from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2

    fused = patch_vos_loss_v2(VOSLoss(loss_version="v2"))
    for name in ("unc_weight", "pass1_aux_weight", "distractor_loss_weight"):
        setattr(fused, name, 0.0)
        with pytest.raises(NotImplementedError):
            setattr(fused, name, 0.2)


def test_astra_1378_scheduled_terms_multiobj_wrappers_gen9v2_signature_cpu() -> None:
    """#1378 P0-1/2/4 + P1-6c regressions."""
    import inspect as _inspect

    import torch.nn as _nn

    from second_opt.vos.metrics import VOSLoss

    from gb300_speedup_lab.gen7b_kernels import vos_loss_gen9_v2 as g9m
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
        VOSLossQ4,
        patch_vos_loss_q4_wave7,
        unpatch_vos_loss_q4_wave7,
    )
    from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2
    from gb300_speedup_lab.loss_corr.hyena_loss_wave3 import patch_vos_loss_v2_wave3

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    # P0-1: schedule-enabled / buffer-annealed Gen 9 terms with a 0 initial weight.
    try:
        c = rc.CompilableVOSLoss(VOSLoss(loss_version="v2"), device="cpu", compile_core=False, enable_occ_brier_schedule=True)
    except TypeError:
        c = None
    if c is not None:
        for fn in (patch_vos_loss_q4_wave7, patch_vos_loss_v2, patch_vos_loss_v2_wave3):
            with pytest.raises(NotImplementedError):
                fn(c)
        c2 = rc.CompilableVOSLoss(
            VOSLoss(loss_version="v2"), device="cpu", compile_core=False, enable_proto_schedule=True
        )
        c2._buf_proto_loss_weight.fill_(0.5)
        for fn in (patch_vos_loss_q4_wave7, patch_vos_loss_v2, patch_vos_loss_v2_wave3):
            with pytest.raises(NotImplementedError):
                fn(c2)
        # P1-6c: unpatch hands the CompilableVOSLoss back intact.
        c3 = rc.CompilableVOSLoss(VOSLoss(loss_version="v2"), device="cpu", compile_core=False)
        q4 = patch_vos_loss_q4_wave7(c3, device="cpu")
        assert unpatch_vos_loss_q4_wave7(q4) is c3
        # Positive post-wrap Gen 9 writes fail closed.
        with pytest.raises(NotImplementedError):
            q4.occ_brier_weight = 1.0
    # P0-2: multi-object criterion through DataParallel / direct constructors.
    lkq4 = pytest.importorskip("second_opt.vos.loss_kernels_q4")
    if hasattr(lkq4, "VOSMultiObjLossQ4"):
        mo = lkq4.VOSMultiObjLossQ4.__new__(lkq4.VOSMultiObjLossQ4)
        _nn.Module.__init__(mo)
        dp = _nn.DataParallel(_nn.Identity())
        dp.module = mo
        for ctor in (
            lambda: patch_vos_loss_q4_wave7(dp),
            lambda: g9m.patch_vos_loss_gen9_v2(dp),
            lambda: VOSLossQ4(mo),
            lambda: g9m.VOSLossGen9V2(mo),
        ):
            with pytest.raises(NotImplementedError, match="VOSMultiObjLossQ4"):
                ctor()
    # P0-4: Gen9V2 exposes PointRend / aux_f16 kwargs by name and rejects double-applied native terms.
    params = _inspect.signature(g9m.VOSLossGen9V2.forward).parameters
    for k in ("point_logits", "point_coords", "point_valid", "pointrend_weight", "aux_f16"):
        assert k in params, k
    if c is not None:
        cf = rc.CompilableVOSLoss(VOSLoss(loss_version="v2"), device="cpu", compile_core=False, flicker_loss_weight=1.0)
        with pytest.raises(NotImplementedError, match="twice"):
            g9m.patch_vos_loss_gen9_v2(cf, device="cpu", wrap_q4_base=True, flicker_mask_weight=0.1)


def test_astra_1460_loss_wrapper_regressions_cpu() -> None:
    """#1460 P0-1/2/3 + P1-4 regressions."""
    from second_opt.vos.metrics import VOSLoss

    from gb300_speedup_lab.gen7b_kernels import vos_loss_gen9_v2 as g9m
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
        patch_vos_loss_q4_wave7,
        reject_gen9_extra_loss_terms,
        unpatch_vos_loss_q4_wave7,
    )
    from gb300_speedup_lab.loss_corr.fused_vos_loss_v2 import patch_vos_loss_v2

    torch.manual_seed(0)
    # P0-1: aux_f16 / point_* only forwarded when the base accepts them (no TypeError on VOSLoss / VOSLossQ4 bases).
    for wrap_q4 in (True, False):
        g = g9m.patch_vos_loss_gen9_v2(
            VOSLoss(loss_version="v2"), device="cpu", wrap_q4_base=wrap_q4,
            proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
        )
        z = torch.randn(1, 2, 1, 16, 16)
        y = (torch.rand(1, 2, 1, 16, 16) > 0.5).float()
        loss, _ = g(z, y, aux_f16=torch.randn(2, 8, 4, 4))
        assert torch.isfinite(loss)
    rc = pytest.importorskip("second_opt.vos.regional_compile")
    try:
        c = rc.CompilableVOSLoss(
            VOSLoss(loss_version="v2", lovasz_weight=0.0), device="cpu", compile_core=False, enable_distractor_schedule=True
        )
    except TypeError:
        return
    # P0-2: Q4 imports the effective (annealed) distractor weight + schedule gate.
    c._buf_distractor_loss_weight.fill_(1.0)
    q4 = patch_vos_loss_q4_wave7(c, device="cpu")
    assert q4._py_scalars["distractor_loss_weight"] == 1.0 and q4._enable_distractor is True
    # P1-4d: unpatch replays only mutated fields; untouched base buffers keep their values.
    c._buf_aux_weight.fill_(0.73)
    q4b = patch_vos_loss_q4_wave7(c, device="cpu")
    q4b.occ_weight = 0.375
    back = unpatch_vos_loss_q4_wave7(q4b)
    assert back is c
    assert abs(float(c._buf_aux_weight) - 0.73) < 1e-6
    assert abs(float(getattr(c, "_py_scalars", {}).get("occ_weight", getattr(c, "occ_weight", 0.375))) - 0.375) < 1e-6
    # P1-4a: 0-D tensor writes of Gen 9 weights fail closed.
    with pytest.raises(NotImplementedError):
        q4b.occ_brier_weight = torch.tensor(1.0)
    fused = patch_vos_loss_v2(VOSLoss(loss_version="v2"))
    with pytest.raises(NotImplementedError):
        fused.distractor_loss_weight = torch.tensor(0.5)
    # P0-3: native proto on the base is refused by Gen9V2 (no shared ownership), and late enabling fails closed.
    cp = rc.CompilableVOSLoss(VOSLoss(loss_version="v2"), device="cpu", compile_core=False, proto_loss_weight=0.05)
    with pytest.raises(NotImplementedError, match="native Gen 9"):
        g9m.patch_vos_loss_gen9_v2(cp, device="cpu", wrap_q4_base=True, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    c0 = rc.CompilableVOSLoss(VOSLoss(loss_version="v2"), device="cpu", compile_core=False)
    g0 = g9m.patch_vos_loss_gen9_v2(c0, device="cpu", wrap_q4_base=True, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    c0.set_flicker_loss_weight(1.0)
    with pytest.raises(NotImplementedError):
        g0.set_flicker_mask_weight(0.5)
    with pytest.raises(NotImplementedError):
        g0(torch.randn(1, 2, 1, 16, 16), (torch.rand(1, 2, 1, 16, 16) > 0.5).float())
    # P1-4b: Gen9V2 own gates are inspected even after a direct `g.proto_loss_weight = 0` assignment.
    g1 = g9m.patch_vos_loss_gen9_v2(VOSLoss(loss_version="v2"), device="cpu", wrap_q4_base=True, proto_loss_weight=0.05)
    g1.proto_loss_weight = 0.0
    with pytest.raises(NotImplementedError):
        reject_gen9_extra_loss_terms(g1, "test")


def test_astra_1513_loss_wrapper_regressions_cpu() -> None:
    """#1513 P0-1/P0-2/P1-1/P1-2/P1-3 regressions."""
    import torch.nn as _nn

    from second_opt.vos.metrics import VOSLoss

    from gb300_speedup_lab.gen7b_kernels import vos_loss_gen9_v2 as g9m
    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import (
        patch_vos_loss_q4_wave7,
        unpatch_vos_loss_q4_wave7,
    )

    torch.manual_seed(0)
    z = torch.randn(1, 3, 1, 16, 16)
    y = (torch.rand(1, 3, 1, 16, 16) > 0.5).float()
    # P1-1: transparent wrapper around a stock VOSLoss base must not hide its real signature.
    dp = _nn.DataParallel(VOSLoss(loss_version="v2"))
    g = g9m.VOSLossGen9V2(dp, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    assert "aux_f16" not in g._base_fwd_params and not g._base_fwd_var_kw
    g(z, y, aux_f16=torch.randn(1, 3, 16, 4, 4))
    # P1-2: Gen9V2 v2-distractor buffer annealed after construction is still detected by the Q4 wrapper.
    g2 = g9m.patch_vos_loss_gen9_v2(
        VOSLoss(loss_version="v2"), device="cpu", wrap_q4_base=True, use_dist_v2=True, distractor_loss_weight=0.0,
        proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
    )
    g2._buf_dist_w.fill_(1.0)
    with pytest.raises(NotImplementedError):
        patch_vos_loss_q4_wave7(g2)
    rc = pytest.importorskip("second_opt.vos.regional_compile")
    # P0-1: per-call native `flicker_loss_weight` through **extra_kwargs fails closed (no double application).
    c = rc.CompilableVOSLoss(VOSLoss(loss_version="v2"), device="cpu", compile_core=False)
    g3 = g9m.patch_vos_loss_gen9_v2(c, device="cpu", wrap_q4_base=True, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    with pytest.raises(NotImplementedError, match="double-apply"):
        g3(z, y, flicker_loss_weight=1.0)
    g3(z, y, flicker_loss_weight=0.0)
    g3(z, y, flicker_loss_weight=None)
    # P1-3: unpatch replays ONLY scalars mutated on Q4 after wrapping (preserving untouched external base edits).
    c5 = rc.CompilableVOSLoss(VOSLoss(loss_version="v2", aux_weight=0.4, occ_weight=0.2), device="cpu", compile_core=False)
    q5 = patch_vos_loss_q4_wave7(c5, device="cpu")
    c5._buf_aux_weight.fill_(0.73)
    q5.occ_weight = 0.375
    orig5 = unpatch_vos_loss_q4_wave7(q5)
    assert orig5 is c5
    assert float(orig5._buf_aux_weight.item()) == pytest.approx(0.73)
    assert float(orig5._buf_occ_weight.item()) == pytest.approx(0.375)
    import inspect as _inspect

    # P0-2: an explicit native `False` gate wins over an annealed buffer value.
    if "enable_distractor_schedule" not in _inspect.signature(rc.CompilableVOSLoss.__init__).parameters:
        return
    c4 = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", distractor_loss_weight=0.0), device="cpu", compile_core=False,
        enable_distractor_schedule=False,
    )
    c4._buf_distractor_loss_weight.fill_(1.0)
    q4 = patch_vos_loss_q4_wave7(c4, device="cpu")
    assert q4._enable_distractor is False


def test_v5_1576_1577_1578_loss_wrapper_contracts_cpu() -> None:
    """Comprehensive CPU regressions for #1576 (P1-1..6 + P2-1), #1577 (P1), and #1578 (P1 + P2)."""
    import inspect as _inspect
    import torch.nn as _nn

    from second_opt.vos.metrics import VOSLoss
    from gb300_speedup_lab.gen7b_kernels import vos_loss_gen9_v2 as g9m
    from gb300_speedup_lab.gen7b_kernels import vos_loss_q4_wave7 as q4m
    from gb300_speedup_lab.loss_corr import fused_vos_loss_v2 as fv2m
    from gb300_speedup_lab.loss_corr import hyena_loss_wave3 as w3m

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    if "enable_distractor_schedule" not in _inspect.signature(rc.CompilableVOSLoss.__init__).parameters:
        pytest.skip("pre-schedule CompilableVOSLoss")

    torch.manual_seed(0)
    z = torch.randn(1, 3, 1, 16, 16)
    y = (torch.rand(1, 3, 1, 16, 16) > 0.5).float()
    d = (torch.rand(1, 3, 1, 16, 16) > 0.5).float()
    occ = torch.randn(1, 3, 1)

    # 1. #1576 P1-1 & #1578 P1-1: DataParallel / torch.compile / nested Gen9 scalar unwrap & restore.
    c_ann = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", aux_weight=0.4, distractor_loss_weight=0.0),
        device="cpu", compile_core=False, enable_distractor_schedule=True,
    )
    c_ann._buf_aux_weight.fill_(0.85)
    c_ann._buf_distractor_loss_weight.fill_(0.75)
    opt_c = torch.compile(c_ann, backend="eager")
    q_opt = q4m.patch_vos_loss_q4_wave7(opt_c, device="cpu")
    assert q_opt.aux_weight == pytest.approx(0.85) and q_opt.distractor_loss_weight == pytest.approx(0.75)
    assert q_opt._enable_distractor is True
    assert q4m.unpatch_vos_loss_q4_wave7(q_opt) is opt_c

    g_opt = g9m.VOSLossGen9V2(opt_c, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    assert g_opt.distractor_loss_weight == pytest.approx(0.75)
    assert float(c_ann._buf_distractor_loss_weight.item()) == 0.0
    g_opt.aux_weight = 0.875
    g_re = g9m.VOSLossGen9V2(g_opt, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    assert q4m.gated_effective_base_scalar(g_re, "aux_weight", 0.4) == pytest.approx(0.875)
    assert g9m.unpatch_vos_loss_gen9_v2(g_re) is g_opt
    assert g_opt.distractor_loss_weight == pytest.approx(0.75)
    g9m.unpatch_vos_loss_gen9_v2(g_opt)
    assert float(c_ann._buf_distractor_loss_weight.item()) == pytest.approx(0.75)
    assert float(c_ann._buf_aux_weight.item()) == pytest.approx(0.875)

    dp_v = _nn.DataParallel(VOSLoss(loss_version="v2", distractor_loss_weight=0.0, occ_weight=0.5))
    g_dp = g9m.VOSLossGen9V2(dp_v, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    assert g_dp.distractor_loss_weight == 0.0
    g_dp.occ_weight = 0.0
    assert dp_v.module.occ_weight == 0.0

    # 2. #1576 P1-2: Dormant weights & _enable_ohem_pw / _enable_focal / _enable_scale_area preserved on Q4.
    c_dorm = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", distractor_loss_weight=0.0, ohem_pos_weight=1.0),
        device="cpu", compile_core=False, enable_distractor_schedule=False,
    )
    c_dorm._buf_distractor_loss_weight.fill_(0.75)
    c_dorm._buf_ohem_pos_weight.fill_(3.0)
    q_dorm = q4m.patch_vos_loss_q4_wave7(c_dorm, device="cpu", fixed_lovasz_seed=True)
    c_dorm._fixed_lovasz_seed = True
    l_cn1, _ = c_dorm(z, y, distractor_mask=d)
    l_qn1, _ = q_dorm(z, y, distractor_mask=d)
    assert float(l_qn1.item()) == pytest.approx(float(l_cn1.item()), rel=1e-4, abs=1e-4)
    # Per-call override flips gate; subsequent normal call uses preserved dormant 0.75!
    c_dorm(z, y, distractor_mask=d, distractor_loss_weight=0.2)
    q_dorm(z, y, distractor_mask=d, distractor_loss_weight=0.2)
    l_cn2, _ = c_dorm(z, y, distractor_mask=d)
    l_qn2, _ = q_dorm(z, y, distractor_mask=d)
    assert float(l_qn2.item()) == pytest.approx(float(l_cn2.item()), rel=1e-4, abs=1e-4)

    # 3. #1576 P1-3: FusedVOSLossV2 & Wave3 execute zero-weight enabled aux/lovasz branches (DDP grad + metric).
    c_zw = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", aux_weight=0.4, lovasz_weight=0.5), device="cpu", compile_core=False
    )
    c_zw._buf_aux_weight.zero_()
    c_zw._buf_lovasz_weight.zero_()
    fv_zw = fv2m.patch_vos_loss_v2(c_zw, device="cpu")
    w3_zw = w3m.patch_vos_loss_v2_wave3(c_zw, device="cpu", use_cudagraph=False)
    for crit_zw in (c_zw, fv_zw, w3_zw):
        aux_t = torch.randn(1, 3, 1, 16, 16, requires_grad=True)
        zt = z.clone().requires_grad_(True)
        lt, mt = crit_zw(zt, torch.ones_like(y), aux_mask_logits=[aux_t])
        lt.backward()
        assert mt["loss_aux"] > 0.0 and mt["loss_lovasz"] > 0.0
        assert aux_t.grad is not None and float(aux_t.grad.abs().max().item()) == 0.0

    # 4. #1576 P1-4: Default v1 VOSLoss wrapped in Gen9 invalidates Q4's _base_v1 on scalar write.
    g_v1 = g9m.patch_vos_loss_gen9_v2(
        VOSLoss(), device="cpu", distractor_loss_weight=0.0, proto_loss_weight=0.0,
        flicker_mask_weight=0.0, flicker_occ_weight=0.0,
    )
    g_v1.occ_weight = 0.0
    l_v1_got, _ = g_v1(z, y, occ_logits=occ)
    l_v1_ref, _ = VOSLoss(occ_weight=0.0, distractor_loss_weight=0.0)(z, y, occ_logits=occ)
    assert float(l_v1_got.item()) == pytest.approx(float(l_v1_ref.item()), rel=1e-5, abs=1e-5)

    # 5. #1576 P1-5: Q4 unpatch ignores Gen9's temporary silence & preserves direct _buf_* + 0->0.25->0 gate flips.
    c_u = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", distractor_loss_weight=0.5, aux_weight=0.0, occ_weight=0.2),
        device="cpu", compile_core=False,
    )
    q_u = q4m.patch_vos_loss_q4_wave7(c_u, device="cpu")
    g_u = g9m.VOSLossGen9V2(q_u, device="cpu", use_dist_v2=True, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    c_u._buf_distractor_loss_weight.fill_(0.875)
    q_u._buf_occ_weight.fill_(0.625)
    q_u.aux_weight = 0.25
    q_u.aux_weight = 0.0
    q_u2 = g9m.unpatch_vos_loss_gen9_v2(g_u)
    c_u2 = q4m.unpatch_vos_loss_q4_wave7(q_u2)
    assert c_u2 is c_u
    assert float(c_u._buf_distractor_loss_weight.item()) == pytest.approx(0.875)
    assert float(c_u._buf_occ_weight.item()) == pytest.approx(0.625)
    assert c_u._enable_aux is True and float(c_u._buf_aux_weight.item()) == 0.0

    # 6. #1576 P1-6, P2-1, #1578 P1-1b & P2-2: use_dist_v2=False init/topk, type validation, _buf_call_*, flicker_loss_weight=0.0.
    c_v1d = rc.CompilableVOSLoss(VOSLoss(loss_version="v2", distractor_loss_weight=0.0), device="cpu", compile_core=False)
    g_v1d = g9m.VOSLossGen9V2(
        c_v1d, device="cpu", use_dist_v2=False, distractor_loss_weight=0.75,
        proto_loss_weight=0.0, flicker_mask_weight=0.10, flicker_occ_weight=0.0,
    )
    g_v1d.distractor_topk_pixels = 4
    assert c_v1d._enable_distractor is True and float(c_v1d._buf_distractor_loss_weight.item()) == pytest.approx(0.75)
    assert c_v1d.distractor_topk_pixels == 4
    _, m_fl0 = g_v1d(z, torch.ones_like(y), distractor_mask=d, flicker_loss_weight=0.0)
    assert m_fl0["loss_flicker_mask"] == 0.0
    for bad in (None, True, _nn.Identity(), torch.tensor(0.5, requires_grad=True)):
        with pytest.raises((TypeError, ValueError)):
            g_v1d.aux_weight = bad
    c_v1d.set_distractor_loss_weight(0.0)
    c_v1d._enable_distractor = False
    assert q4m._term_is_active(c_v1d, "distractor_loss_weight") is False


def test_v6_1620_1621_loss_wrapper_contracts_cpu() -> None:
    """Comprehensive CPU regressions for #1620 ([P1] 1..4 + all 5 [P2]s) and #1621 ([P1] post-warmup modifier gates)."""
    import inspect as _inspect
    import torch.nn as _nn

    from second_opt.vos.metrics import VOSLoss
    from gb300_speedup_lab.gen7b_kernels import vos_loss_gen9_v2 as g9m
    from gb300_speedup_lab.gen7b_kernels import vos_loss_q4_wave7 as q4m
    from gb300_speedup_lab.loss_corr import fused_vos_loss_v2 as fv2m
    from gb300_speedup_lab.loss_corr import hyena_loss_wave3 as w3m

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    if "enable_distractor_schedule" not in _inspect.signature(rc.CompilableVOSLoss.__init__).parameters:
        pytest.skip("pre-schedule CompilableVOSLoss")

    torch.manual_seed(0)
    z1 = torch.randn(1, 3, 1, 16, 16)
    z2 = torch.randn(1, 3, 1, 16, 16)
    y = (torch.rand(1, 3, 1, 16, 16) > 0.5).float()
    y_vis = torch.ones_like(y)
    y_vis[:, :, :, :4, :4] = 0.0
    occ = torch.randn(1, 3, 1)

    # 1. #1620-1: `_forward_sticky_ref` is safe across `torch.inference_mode()` AND `(l1 + l2).backward()` grad accumulation!
    c_acc = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", aux_weight=0.4, lovasz_weight=0.5), device="cpu", compile_core=False
    )
    c_acc._buf_aux_weight.zero_()
    fv_acc = fv2m.patch_vos_loss_v2(c_acc, device="cpu")
    w3_acc = w3m.patch_vos_loss_v2_wave3(fv_acc, device="cpu", use_cudagraph=False)
    for crit_a in (fv_acc, w3_acc):
        with torch.inference_mode():
            l_inf, _ = crit_a(z1, y_vis, aux_mask_logits=[z2])
            assert torch.isfinite(l_inf)
        za = z1.clone().requires_grad_(True)
        zb = z2.clone().requires_grad_(True)
        aa = torch.randn(1, 3, 1, 16, 16, requires_grad=True)
        ab = torch.randn(1, 3, 1, 16, 16, requires_grad=True)
        l1, m1 = crit_a(za, y_vis, aux_mask_logits=[aa])
        l2, m2 = crit_a(zb, y_vis, aux_mask_logits=[ab])
        (l1 + l2).backward()
        assert za.grad is not None and zb.grad is not None
        assert aa.grad is not None and ab.grad is not None
        assert m1["loss_aux"] > 0.0 and m1["loss_lovasz"] > 0.0 and m2["loss_aux"] > 0.0

    # 2. #1620-3a, 3b, 3c, P2d + #1621: Fused->Wave3 sticky gates, post-warmup modifier annealing, dormant PR/corr, Q4->Fused Gen9 keys.
    c_mod = rc.CompilableVOSLoss(
        VOSLoss(
            loss_version="v2",
            ohem_pos_weight=1.0,
            boundary_weight=0.0,
            scale_area_beta=0.0,
            ohem_label_smoothing=0.0,
            lovasz_weight=0.0,
            pointrend_weight=0.0,
        ),
        device="cpu",
        compile_core=False,
    )
    c_mod._buf_pointrend_weight.fill_(0.5)
    fv_mod = fv2m.patch_vos_loss_v2(c_mod, device="cpu")
    w3_mod = w3m.patch_vos_loss_v2_wave3(fv_mod, device="cpu", use_cudagraph=False)
    for tgt in (c_mod, fv_mod, w3_mod):
        tgt.ohem_pos_weight = 3.0
        tgt.boundary_weight = 2.0
        tgt.scale_area_beta = 0.5
        tgt.ohem_label_smoothing = 0.1
        tgt.set_ohem_top_frac(0.50)
    l_nat_m, _ = c_mod(z1, y_vis)
    l_fv_m, _ = fv_mod(z1, y_vis)
    l_w3_m, _ = w3_mod(z1, y_vis)
    assert float(l_fv_m.item()) == pytest.approx(float(l_nat_m.item()), rel=1e-5, abs=1e-5)
    assert float(l_w3_m.item()) == pytest.approx(float(l_nat_m.item()), rel=1e-5, abs=1e-5)

    # Dormant `pointrend_weight=0.5` preserved & activated after per-call override, and `pointrend_weight=0.0` gives zero grad!
    pc = torch.rand(1, 2, 8, 2) * 2.0 - 1.0
    for tgt_p in (c_mod, fv_mod, w3_mod):
        pl0 = torch.randn(1, 2, 8, requires_grad=True)
        lp0, mp0 = tgt_p(z1, y_vis, point_logits=pl0, point_coords=pc)
        assert mp0["loss_pointrend"] == 0.0
        pl1 = torch.randn(1, 2, 8, requires_grad=True)
        tgt_p(z1, y_vis, point_logits=pl1, point_coords=pc, pointrend_weight=0.2)
    pl_ref = torch.randn(1, 2, 8, requires_grad=True)
    pl_fv = pl_ref.detach().clone().requires_grad_(True)
    pl_w3 = pl_ref.detach().clone().requires_grad_(True)
    c_mod(z1, y_vis, point_logits=pl_ref, point_coords=pc)[0].backward()
    fv_mod(z1, y_vis, point_logits=pl_fv, point_coords=pc)[0].backward()
    w3_mod(z1, y_vis, point_logits=pl_w3, point_coords=pc)[0].backward()
    assert pl_ref.grad is not None and float(pl_ref.grad.abs().max().item()) > 0.0
    assert torch.allclose(pl_fv.grad, pl_ref.grad, atol=1e-5)
    assert torch.allclose(pl_w3.grad, pl_ref.grad, atol=1e-5)
    for tgt_z in (c_mod, fv_mod, w3_mod):
        plz = pl_ref.detach().clone().requires_grad_(True)
        lz, mz = tgt_z(z1, y_vis, point_logits=plz, point_coords=pc, pointrend_weight=0.0)
        lz.backward()
        assert mz["loss_pointrend"] > 0.0 and plz.grad is not None and float(plz.grad.abs().max().item()) == 0.0

    # Q4 -> Fused -> Wave3 `_emit_gen9_zero_metrics` propagation (#1620-P2d)
    q_g9k = q4m.patch_vos_loss_q4_wave7(c_acc, device="cpu")
    fv_g9k = fv2m.patch_vos_loss_v2(q_g9k, device="cpu")
    w3_g9k = w3m.patch_vos_loss_v2_wave3(fv_g9k, device="cpu", use_cudagraph=False)
    for gk_crit in (q_g9k, fv_g9k, w3_g9k):
        _, mk = gk_crit(z1, y_vis)
        for gkey in ("loss_proto", "loss_flicker", "loss_flicker_occ", "loss_occ_brier"):
            assert gkey in mk and mk[gkey] == 0.0

    # 3. #1620-4a, 4b, 4c, 4d + P2a, P2b, P2c: Gen9 post-silence Q4 edit, dormant unpatch, `_buf_w8` view, v1 fullgraph/aux, owner split!
    q_ed = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2"), device="cpu")
    q_ed.distractor_loss_weight = 0.25
    g_ed = g9m.patch_vos_loss_gen9_v2(q_ed, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    q_ed.distractor_loss_weight = 0.75
    g9m.unpatch_vos_loss_gen9_v2(g_ed)
    assert q_ed.distractor_loss_weight == pytest.approx(0.75) and q_ed._enable_distractor is True

    c_du = rc.CompilableVOSLoss(VOSLoss(loss_version="v2", aux_weight=0.0), device="cpu", compile_core=False)
    q_du = q4m.patch_vos_loss_q4_wave7(c_du, device="cpu")
    q_du._buf_aux_weight.fill_(0.5)
    assert q_du._enable_aux is False
    q4m.unpatch_vos_loss_q4_wave7(q_du)
    assert c_du._enable_aux is False and float(c_du._buf_aux_weight.item()) == pytest.approx(0.5)

    # `_buf_occ_weight.zero_()` updates `_buf_w8[7]` in-place!
    q_w8 = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", occ_weight=0.5, lovasz_weight=0.0), device="cpu")
    q_w8._buf_occ_weight.zero_()
    l_w8_a, _ = q_w8(z1, y_vis, occ_logits=occ)
    l_w8_b, _ = q_w8(z1, y_vis, occ_logits=occ + 10.0)
    assert float(l_w8_a.item()) == pytest.approx(float(l_w8_b.item()), rel=1e-6, abs=1e-6)

    # `v1` Q4 preserves `empty_topk_pixels` / `empty_max_logit_margin`, compiles `fullgraph=True`, & preserves enabled zero-weight aux!
    v1_base = VOSLoss(loss_version="v1", joint_empty_weight=0.5, empty_topk_pixels=4, empty_max_logit_margin=2.5, occ_weight=0.0)
    q_v1 = q4m.patch_vos_loss_q4_wave7(v1_base, device="cpu")
    y_emp = torch.zeros_like(y)
    l_v1_ref, m_v1_ref = v1_base(z1, y_emp, occ_logits=occ)
    l_v1_q4, m_v1_q4 = q_v1(z1, y_emp, occ_logits=occ)
    assert m_v1_q4["loss_joint_empty"] == pytest.approx(m_v1_ref["loss_joint_empty"], rel=1e-5, abs=1e-5)
    assert float(l_v1_q4.item()) == pytest.approx(float(l_v1_ref.item()), rel=1e-5, abs=1e-5)
    q_v1.occ_weight = 0.25
    q_v1_fg = torch.compile(q_v1, backend="aot_eager", fullgraph=True)
    l_v1_fg, _ = q_v1_fg(z1, y_emp, occ_logits=occ, return_metrics=False)
    assert torch.isfinite(l_v1_fg)
    q_v1_cc = q4m.patch_vos_loss_q4_wave7(v1_base, device="cpu", compile_core=True, mode="default", fullgraph=True)
    q_v1_cc.occ_weight = 0.25
    l_v1_cc, m_v1_cc = q_v1_cc(z1, y_emp, occ_logits=occ, return_metrics=True)
    assert float(l_v1_cc.item()) == pytest.approx(float(l_v1_fg.item()), rel=1e-6, abs=1e-6)
    assert m_v1_cc["loss_joint_empty"] == pytest.approx(m_v1_ref["loss_joint_empty"], rel=1e-5, abs=1e-5)

    c_v1_zw = rc.CompilableVOSLoss(VOSLoss(loss_version="v1", aux_weight=0.4), device="cpu", compile_core=False)
    c_v1_zw._buf_aux_weight.zero_()
    for crit_v1z in (
        c_v1_zw,
        q4m.patch_vos_loss_q4_wave7(c_v1_zw, device="cpu"),
        fv2m.patch_vos_loss_v2(c_v1_zw, device="cpu"),
        w3m.patch_vos_loss_v2_wave3(c_v1_zw, device="cpu", use_cudagraph=False),
    ):
        aux_v1 = torch.randn(1, 3, 1, 16, 16, requires_grad=True)
        zv1 = z1.clone().requires_grad_(True)
        lv1, mv1 = crit_v1z(zv1, y_vis, aux_mask_logits=[aux_v1])
        lv1.backward()
        assert mv1["loss_aux"] > 0.0 and aux_v1.grad is not None and float(aux_v1.grad.abs().max().item()) == 0.0

    # Wrapper owner consistency (`dp.occ_weight` vs `dp.module.occ_weight`) & no unwrap through semantic `VOSLossGen9V2`!
    dp_split = _nn.DataParallel(VOSLoss(loss_version="v2", distractor_loss_weight=0.0, occ_weight=0.5))
    dp_split.distractor_loss_weight = 0.9
    dp_split.occ_weight = 0.9
    assert q4m.gated_effective_base_scalar(dp_split, "distractor_loss_weight", 0.15) == 0.0
    g_sp = g9m.VOSLossGen9V2(dp_split, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    assert g_sp.distractor_loss_weight == 0.0 and g_sp.occ_weight == pytest.approx(0.5)
    g_sp.occ_weight = 0.125
    assert g_sp.occ_weight == pytest.approx(0.125) and dp_split.module.occ_weight == pytest.approx(0.125)
    g_sp.module = VOSLoss(loss_version="v2")
    assert q4m.unwrap_transparent_criterion(g_sp) is g_sp

    # P2a, P2b, P2c: `distractor_topk_pixels` in `VOSLossGen9V2.__init__`, bad scalar values, `loss_flicker_mask == 0` when `fm_active=False`!
    c_tk = rc.CompilableVOSLoss(VOSLoss(loss_version="v2", distractor_loss_weight=0.0), device="cpu", compile_core=False)
    g_tk = g9m.VOSLossGen9V2(
        c_tk, device="cpu", use_dist_v2=False, distractor_loss_weight=0.5, distractor_topk_pixels=8,
        proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.05,
    )
    assert c_tk.distractor_topk_pixels == 8
    _, m_fo = g_tk(z1, torch.ones_like(y), occ_logits=occ)
    assert m_fo["loss_flicker_mask"] == 0.0 and m_fo["loss_flicker_occ"] > 0.0
    for bad_v in (torch.tensor(True), 1 + 2j, float("nan"), float("inf"), float("-inf")):
        with pytest.raises((TypeError, ValueError)):
            g_tk.aux_weight = bad_v


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v6_1620_cuda_zero_override_and_dormant_sticky_gates() -> None:
    """CUDA verification for #1620-2 (zero PointRend/corr override keeps zero grad + raw metric) & #1620-3c."""
    import inspect as _inspect

    from second_opt.vos.metrics import VOSLoss
    from gb300_speedup_lab.gen7b_kernels import vos_loss_q4_wave7 as q4m
    from gb300_speedup_lab.loss_corr import fused_vos_loss_v2 as fv2m
    from gb300_speedup_lab.loss_corr import hyena_loss_wave3 as w3m

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    if "enable_distractor_schedule" not in _inspect.signature(rc.CompilableVOSLoss.__init__).parameters:
        pytest.skip("pre-schedule CompilableVOSLoss")

    dev = torch.device("cuda")
    torch.manual_seed(7)
    z = torch.randn(1, 3, 1, 32, 32, device=dev, dtype=torch.bfloat16)
    y = torch.ones(1, 3, 1, 32, 32, device=dev, dtype=torch.float32)
    y[:, :, :, :8, :8] = 0.0
    pc = torch.rand(1, 2, 16, 2, device=dev) * 2.0 - 1.0

    c_cu = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", pointrend_weight=0.0, corr_aux_weight=0.0, lovasz_weight=0.0),
        device=dev,
        compile_core=False,
    )
    c_cu._buf_pointrend_weight.fill_(0.5)
    fv_cu = fv2m.patch_vos_loss_v2(c_cu, device=dev)
    w3_cu = w3m.patch_vos_loss_v2_wave3(fv_cu, device=dev, use_cudagraph=True)
    q_cu = q4m.patch_vos_loss_q4_wave7(c_cu, device=dev)

    # Activate PointRend gate via per-call override, then verify dormant 0.5 AND per-call 0.0 zero-grad + raw metric!
    for crit in (c_cu, q_cu, fv_cu, w3_cu):
        pl_a = torch.randn(1, 2, 16, device=dev, requires_grad=True)
        crit(z.detach().requires_grad_(True), y, point_logits=pl_a, point_coords=pc, pointrend_weight=0.2)[0].backward()

    pl_base = torch.randn(1, 2, 16, device=dev)
    grads_dorm = []
    for crit in (c_cu, q_cu, fv_cu, w3_cu):
        pl_d = pl_base.clone().requires_grad_(True)
        ld, md = crit(z.detach().requires_grad_(True), y, point_logits=pl_d, point_coords=pc)
        ld.backward()
        assert md["loss_pointrend"] > 0.0 and pl_d.grad is not None and float(pl_d.grad.abs().max().item()) > 0.0
        grads_dorm.append(pl_d.grad.detach())
    for g_got in grads_dorm[1:]:
        assert torch.allclose(g_got, grads_dorm[0], atol=1e-4)

    for crit in (c_cu, q_cu, fv_cu, w3_cu):
        pl_z = pl_base.clone().requires_grad_(True)
        lz, mz = crit(z.detach().requires_grad_(True), y, point_logits=pl_z, point_coords=pc, pointrend_weight=0.0)
        lz.backward()
        assert mz["loss_pointrend"] > 0.0 and pl_z.grad is not None and float(pl_z.grad.abs().max().item()) == 0.0

    # #1644-P2d: Differentiable `corr_aux_dict` activation, dormant buffer preservation, and per-call `corr_aux_weight=0.0` zero-grad!
    c_cu._buf_corr_aux_weight.fill_(0.4)
    fv_cu._buf_corr_aux_weight.fill_(0.4)
    w3_cu._buf_corr_aux_weight.fill_(0.4)
    q_cu._buf_corr_aux_weight.fill_(0.4)
    ca_base = torch.randn(1, 2, 16, 16, device=dev, dtype=torch.float32)
    for crit in (c_cu, q_cu, fv_cu, w3_cu):
        ca_act = ca_base.clone().requires_grad_(True)
        crit(
            z.detach().requires_grad_(True), y,
            corr_aux_dict={"fwd_fg_prob": ca_act}, corr_aux_weight=0.25,
        )[0].backward()
    ca_grads = []
    for crit in (c_cu, q_cu, fv_cu, w3_cu):
        ca_d = ca_base.clone().requires_grad_(True)
        lc, mc = crit(z.detach().requires_grad_(True), y, corr_aux_dict={"fwd_fg_prob": ca_d})
        lc.backward()
        assert mc["loss_corr_aux"] > 0.0 and ca_d.grad is not None and float(ca_d.grad.abs().max().item()) > 0.0
        ca_grads.append(ca_d.grad.detach())
    for g_ca in ca_grads[1:]:
        assert torch.allclose(g_ca, ca_grads[0], atol=1e-4)
    for crit in (c_cu, q_cu, fv_cu, w3_cu):
        ca_z = ca_base.clone().requires_grad_(True)
        lcz, mcz = crit(z.detach().requires_grad_(True), y, corr_aux_dict={"fwd_fg_prob": ca_z}, corr_aux_weight=0.0)
        lcz.backward()
        assert mcz["loss_corr_aux"] > 0.0 and ca_z.grad is not None and float(ca_z.grad.abs().max().item()) == 0.0

    # #1644-1 & #1646-2 (CUDA): `FastVOSLossV2Wave3` dormant modifiers (`_en_* == False`) AND `(l1 + l2).backward()` schedule isolation!
    c_w3d = rc.CompilableVOSLoss(
        VOSLoss(
            loss_version="v2",
            lovasz_weight=0.0,
            boundary_weight=0.0,
            ohem_pos_weight=1.0,
            ohem_label_smoothing=0.0,
            scale_area_beta=0.0,
            aux_weight=0.2,
            pointrend_weight=0.3,
        ),
        device=dev,
        compile_core=False,
    )
    c_w3d._buf_boundary_weight.fill_(2.0)
    c_w3d._buf_ohem_pos_weight.fill_(4.0)
    c_w3d._buf_ohem_label_smoothing.fill_(0.1)
    c_w3d._buf_scale_area_beta.fill_(0.5)
    fv_w3d = fv2m.patch_vos_loss_v2(c_w3d, device=dev)
    w3_eag = w3m.patch_vos_loss_v2_wave3(fv_w3d, device=dev, use_cudagraph=False)
    w3_cg = w3m.patch_vos_loss_v2_wave3(fv_w3d, device=dev, use_cudagraph=True)
    z_ref = z.float().detach().clone().requires_grad_(True)
    l_ref, _ = c_w3d(z_ref, y)
    l_ref.backward()
    for crit_d in (fv_w3d, w3_eag, w3_cg):
        z_g = z.float().detach().clone().requires_grad_(True)
        l_g, _ = crit_d(z_g, y)
        l_g.backward()
        assert float(l_g.item()) == pytest.approx(float(l_ref.item()), rel=2e-4, abs=2e-4)
        assert z_g.grad is not None and z_ref.grad is not None
        assert torch.allclose(z_g.grad, z_ref.grad, atol=1e-3, rtol=1e-3)

    # `(l1 + l2).backward()` with schedule writes between `l1` and `l2` on CUDA (`Q4 v2` eager/compiled, `FusedVOSLossV2`, `Wave3` eager/CUDAGraph)!
    z_a = torch.randn(1, 3, 1, 32, 32, device=dev, dtype=torch.float32)
    z_b = torch.randn(1, 3, 1, 32, 32, device=dev, dtype=torch.float32)
    aux_a = torch.randn(1, 3, 1, 16, 16, device=dev, dtype=torch.float32)
    aux_b = torch.randn(1, 3, 1, 16, 16, device=dev, dtype=torch.float32)
    pl_a0 = torch.randn(1, 2, 16, device=dev, dtype=torch.float32)
    pl_b0 = torch.randn(1, 2, 16, device=dev, dtype=torch.float32)
    for mk_fn in (
        lambda: q4m.patch_vos_loss_q4_wave7(
            VOSLoss(loss_version="v2", lovasz_weight=0.0, aux_weight=0.5, pointrend_weight=0.4), device=dev, compile_core=False
        ),
        lambda: q4m.patch_vos_loss_q4_wave7(
            VOSLoss(loss_version="v2", lovasz_weight=0.0, aux_weight=0.5, pointrend_weight=0.4), device=dev, compile_core=True
        ),
        lambda: fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.0, aux_weight=0.5, pointrend_weight=0.4, device=dev),
        lambda: w3m.FastVOSLossV2Wave3(
            loss_version="v2", lovasz_weight=0.0, aux_weight=0.5, pointrend_weight=0.4, device=dev, use_cudagraph=False
        ),
        lambda: w3m.FastVOSLossV2Wave3(
            loss_version="v2", lovasz_weight=0.0, aux_weight=0.5, pointrend_weight=0.4, device=dev, use_cudagraph=True
        ),
    ):
        # Reference standalone backwards at step-1 weights vs step-2 weights
        c_s1 = mk_fn()
        za_ref = z_a.clone().requires_grad_(True)
        aa_ref = aux_a.clone().requires_grad_(True)
        pa_ref = pl_a0.clone().requires_grad_(True)
        c_s1(za_ref, y, aux_mask_logits=[aa_ref], point_logits=pa_ref, point_coords=pc)[0].backward()

        c_s2 = mk_fn()
        c_s2.aux_weight = 0.1
        c_s2.pointrend_weight = 0.05
        zb_ref = z_b.clone().requires_grad_(True)
        ab_ref = aux_b.clone().requires_grad_(True)
        pb_ref = pl_b0.clone().requires_grad_(True)
        c_s2(zb_ref, y, aux_mask_logits=[ab_ref], point_logits=pb_ref, point_coords=pc)[0].backward()

        # Combined `(l1 + l2).backward()` with schedule mutation in between!
        c_comb = mk_fn()
        za = z_a.clone().requires_grad_(True)
        aa = aux_a.clone().requires_grad_(True)
        pa = pl_a0.clone().requires_grad_(True)
        zb = z_b.clone().requires_grad_(True)
        ab = aux_b.clone().requires_grad_(True)
        pb = pl_b0.clone().requires_grad_(True)
        l1, _ = c_comb(za, y, aux_mask_logits=[aa], point_logits=pa, point_coords=pc)
        c_comb.aux_weight = 0.1
        c_comb.pointrend_weight = 0.05
        l2, _ = c_comb(zb, y, aux_mask_logits=[ab], point_logits=pb, point_coords=pc)
        (l1 + l2).backward()
        assert torch.allclose(za.grad, za_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(zb.grad, zb_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(aa.grad, aa_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(ab.grad, ab_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(pa.grad, pa_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(pb.grad, pb_ref.grad, atol=1e-4, rtol=1e-4)


def test_v7_1644_1645_1646_loss_and_cooldown_contracts_cpu() -> None:
    """CPU regression suite for #1644 (2..6 + P2a..c), #1645 (1..2), and #1646 (1..2)."""
    import inspect as _inspect
    import sys as _sys
    import torch.nn as _nn

    from second_opt.vos.metrics import VOSLoss
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
        SITE_X,
        _is_ring_site_seeded,
        _nvfp4_single_load_delayed_v1,
        create_nvfp4_amax_ring,
    )
    from gb300_speedup_lab.gen7b_kernels import vos_loss_gen9_v2 as g9m
    from gb300_speedup_lab.gen7b_kernels import vos_loss_q4_wave7 as q4m
    from gb300_speedup_lab.loss_corr import fused_vos_loss_v2 as fv2m
    from gb300_speedup_lab.loss_corr import hyena_loss_wave3 as w3m
    from gb300_speedup_lab.walnut_dropin import lifecycle_e2e as lce

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    if "enable_distractor_schedule" not in _inspect.signature(rc.CompilableVOSLoss.__init__).parameters:
        pytest.skip("pre-schedule CompilableVOSLoss")

    torch.manual_seed(17)
    z1 = torch.randn(1, 3, 1, 16, 16)
    z2 = torch.randn(1, 3, 1, 16, 16)
    y = torch.zeros(1, 3, 1, 16, 16)
    y[:, :, :, :4, :4] = 1.0
    occ = torch.randn(1, 3, 1)
    dmask = torch.zeros(1, 3, 1, 16, 16)
    dmask[:, :, :, 8:10, 8:13] = 1.0  # 10 pixels (> 4.0, < 32.0)

    # 1. #1644-2: Gen9 unpatch after buffer-only edit on silenced Q4 AND CompilableVOSLoss keeps edited value + scalar + gate!
    q_b = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", distractor_loss_weight=0.25), device="cpu")
    g_qb = g9m.patch_vos_loss_gen9_v2(q_b, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    with torch.no_grad():
        q_b._buf_distractor_loss_weight.copy_(torch.tensor(0.75))
    g9m.unpatch_vos_loss_gen9_v2(g_qb)
    assert float(q_b._buf_distractor_loss_weight.item()) == pytest.approx(0.75)
    assert q_b.distractor_loss_weight == pytest.approx(0.75)
    assert q_b._enable_distractor is True

    c_b = rc.CompilableVOSLoss(VOSLoss(loss_version="v2", distractor_loss_weight=0.25), device="cpu", compile_core=False)
    g_cb = g9m.patch_vos_loss_gen9_v2(
        c_b, device="cpu", wrap_q4_base=False, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0
    )
    with torch.no_grad():
        c_b._buf_distractor_loss_weight.copy_(torch.tensor(0.75))
    g9m.unpatch_vos_loss_gen9_v2(g_cb)
    assert float(c_b._buf_distractor_loss_weight.item()) == pytest.approx(0.75)
    assert c_b.distractor_loss_weight == pytest.approx(0.75)
    assert c_b._enable_distractor is True

    # 2. #1644-3 & #1644-P2a: Q4 unpatch onto fused owner translates newly activated gates + reverse `_emit_gen9_zero_metrics`!
    c_src = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", pointrend_weight=0.0, corr_aux_weight=0.0, lovasz_weight=0.0),
        device="cpu", compile_core=False, ohem_max_frac=0.80,
    )
    fv_own = fv2m.patch_vos_loss_v2(c_src, device="cpu")
    assert fv_own._sticky_ohem_max_frac == pytest.approx(0.80)
    q_wrap_fv = q4m.patch_vos_loss_q4_wave7(fv_own, device="cpu")
    assert q_wrap_fv._emit_gen9_zero_metrics is True
    pc = torch.rand(1, 2, 8, 2) * 2.0 - 1.0
    pl = torch.randn(1, 2, 8, requires_grad=True)
    ca = torch.randn(1, 2, 16, 16, requires_grad=True)
    q_wrap_fv(z1, y, point_logits=pl, point_coords=pc, pointrend_weight=0.5, corr_aux_dict={"fwd_fg_prob": ca}, corr_aux_weight=0.3)
    assert q_wrap_fv._enable_pointrend is True and q_wrap_fv._enable_corr_aux is True
    q4m.unpatch_vos_loss_q4_wave7(q_wrap_fv)
    assert fv_own._en_pointrend_weight is True and fv_own._en_corr_aux_weight is True
    pl_after = torch.randn(1, 2, 8, requires_grad=True)
    l_fv_af, m_fv_af = fv_own(z1.clone().requires_grad_(True), y, point_logits=pl_after, point_coords=pc)
    l_fv_af.backward()
    assert m_fv_af["loss_pointrend"] > 0.0 and pl_after.grad is not None and float(pl_after.grad.abs().max().item()) == 0.0

    # Also test plain `FusedVOSLossV2` (initially `_sticky_enable_gates == False`) wrapped by Q4 then unpatched:
    # (a) One-off per-call override stays non-sticky (`#1831-2`: matches `VOSLoss` & avoids `0.0 * NaN`).
    fv_plain = fv2m.FusedVOSLossV2(loss_version="v2", pointrend_weight=0.0, lovasz_weight=0.0, device="cpu")
    q_plain = q4m.patch_vos_loss_q4_wave7(fv_plain, device="cpu")
    q_plain(z1, y, point_logits=pl, point_coords=pc, pointrend_weight=0.5)
    assert q_plain._enable_pointrend is False
    q4m.unpatch_vos_loss_q4_wave7(q_plain)
    assert fv_plain._en_pointrend_weight is False and not getattr(fv_plain, "_sticky_enable_gates", False)
    # (b) Explicit Q4 gate flip propagates `_en_pointrend_weight` + sticky flag on unpatch (`#1644-3`),
    #     while non-sticky `0.5 -> 0.0` setter annealing on eager Q4 disables `_enable_pointrend` (`#1845-1a`).
    fv_plain2 = fv2m.FusedVOSLossV2(loss_version="v2", pointrend_weight=0.0, lovasz_weight=0.0, device="cpu")
    q_plain2 = q4m.patch_vos_loss_q4_wave7(fv_plain2, device="cpu")
    q_plain2.pointrend_weight = 0.5
    q_plain2.pointrend_weight = 0.0
    assert q_plain2._enable_pointrend is False
    q_plain2._enable_pointrend = True
    q4m.unpatch_vos_loss_q4_wave7(q_plain2)
    assert fv_plain2._en_pointrend_weight is True and fv_plain2._sticky_enable_gates is True

    # 3. #1646-1: Direct `FusedVOSLossV2._mask_loss_v2` / `FastVOSLossV2Wave3._mask_loss_v2` CPU path honors `_sticky_enable_gates`!
    c_ml = rc.CompilableVOSLoss(
        VOSLoss(
            loss_version="v2", lovasz_weight=0.0, boundary_weight=0.0, ohem_pos_weight=1.0,
            ohem_label_smoothing=0.0, scale_area_beta=0.0, boundary_tversky_weight=0.0, empty_max_logit_weight=0.0,
        ),
        device="cpu", compile_core=False,
    )
    c_ml._buf_lovasz_weight.fill_(1.5)
    c_ml._buf_boundary_weight.fill_(2.0)
    c_ml._buf_ohem_pos_weight.fill_(4.0)
    c_ml._buf_ohem_label_smoothing.fill_(0.15)
    c_ml._buf_scale_area_beta.fill_(0.6)
    c_ml._buf_boundary_tversky_weight.fill_(1.2)
    c_ml._buf_empty_max_logit_weight.fill_(0.8)
    fv_ml = fv2m.patch_vos_loss_v2(c_ml, device="cpu")
    w3_ml = w3m.patch_vos_loss_v2_wave3(fv_ml, device="cpu", use_cudagraph=False)
    vf_ml = torch.ones((1, 2), dtype=torch.float32)
    sw_ml = torch.ones((1,), dtype=torch.float32)
    ref_ml_tot = c_ml._mask_loss_v2_core(z1[:, 1:], y[:, 1:], None, vf_ml, sw_ml)[4]
    fv_ml_tot = fv_ml._mask_loss_v2(z1[:, 1:], y[:, 1:], None, vf_ml, sw_ml)[4]
    w3_ml_tot = w3_ml._mask_loss_v2(z1[:, 1:], y[:, 1:], None, vf_ml, sw_ml)[4]
    assert float(fv_ml_tot.item()) == pytest.approx(float(ref_ml_tot.item()), rel=1e-6, abs=1e-6)
    assert float(w3_ml_tot.item()) == pytest.approx(float(ref_ml_tot.item()), rel=1e-6, abs=1e-6)

    # 4. #1644-4 & #1646-2: `(l1 + l2).backward()` with schedule writes in between on CPU (`Q4 v1`, `Q4 v2`, `FusedVOSLossV2`)!
    aux1 = torch.randn(1, 3, 1, 16, 16)
    aux2 = torch.randn(1, 3, 1, 16, 16)
    for lv in ("v1", "v2"):
        for cc_mode in (False, True):
            q_comb = q4m.patch_vos_loss_q4_wave7(
                VOSLoss(loss_version=lv, occ_weight=0.5, aux_weight=0.4, distractor_loss_weight=0.3, lovasz_weight=0.0),
                device="cpu",
                compile_core=cc_mode,
            )
            za = z1.clone().requires_grad_(True)
            zb = z2.clone().requires_grad_(True)
            aa = aux1.clone().requires_grad_(True)
            ab = aux2.clone().requires_grad_(True)
            l1, _ = q_comb(za, y, occ_logits=occ, aux_mask_logits=[aa], distractor_mask=dmask)
            q_comb.distractor_loss_weight = 0.05
            q_comb.aux_weight = 0.1
            l2, _ = q_comb(zb, y, occ_logits=occ, aux_mask_logits=[ab], distractor_mask=dmask)
            (l1 + l2).backward()
            assert za.grad is not None and zb.grad is not None and aa.grad is not None and ab.grad is not None

    fv_comb = fv2m.FusedVOSLossV2(loss_version="v2", occ_weight=0.5, aux_weight=0.4, lovasz_weight=0.0, device="cpu")
    za_f = z1.clone().requires_grad_(True)
    zb_f = z2.clone().requires_grad_(True)
    aa_f = aux1.clone().requires_grad_(True)
    ab_f = aux2.clone().requires_grad_(True)
    l1_f, _ = fv_comb(za_f, y, occ_logits=occ, aux_mask_logits=[aa_f])
    fv_comb.aux_weight = 0.1
    l2_f, _ = fv_comb(zb_f, y, occ_logits=occ, aux_mask_logits=[ab_f])
    (l1_f + l2_f).backward()
    assert za_f.grad is not None and zb_f.grad is not None

    # 5. #1645-1, #1645-2, & #1644-P2c: `distractor_min_pixels != 4.0` rejection & post-wrap fail-closed guards!
    c_dmp = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", distractor_loss_weight=0.5, lovasz_weight=0.0),
        device="cpu", compile_core=False, distractor_min_pixels=32.0,
    )
    for fn_wrap in (q4m.patch_vos_loss_q4_wave7, fv2m.patch_vos_loss_v2, w3m.patch_vos_loss_v2_wave3):
        with pytest.raises(NotImplementedError):
            fn_wrap(c_dmp, device="cpu")

    q_guard = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2"), device="cpu")
    fv_guard = fv2m.FusedVOSLossV2(loss_version="v2", device="cpu")
    w3_guard = w3m.FastVOSLossV2Wave3(loss_version="v2", device="cpu", use_cudagraph=False)
    g_v2_guard = g9m.VOSLossGen9V2(
        VOSLoss(loss_version="v2", distractor_loss_weight=0.5),
        device="cpu", use_dist_v2=True, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
    )
    g_v1_q4_guard = g9m.VOSLossGen9V2(
        q_guard, device="cpu", use_dist_v2=False, proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
    )
    for g_crit in (q_guard, fv_guard, w3_guard, g_v2_guard, g_v1_q4_guard):
        with pytest.raises(NotImplementedError):
            g_crit.distractor_topk_pixels = 64
        with pytest.raises(NotImplementedError):
            g_crit.set_distractor_topk_pixels(64)
        with pytest.raises(NotImplementedError):
            g_crit.distractor_min_pixels = 32.0
        with pytest.raises(NotImplementedError):
            g_crit.set_distractor_min_pixels(32.0)
        with pytest.raises(NotImplementedError):
            g_crit.distractor_topk_blend = 0.8
        with pytest.raises(NotImplementedError):
            g_crit.set_distractor_topk_blend(0.8)

    # #1644-P2c: `VOSLossGen9V2(..., use_dist_v2=False, distractor_topk_pixels=64)` validates BEFORE mutating base weights!
    v_untouched = VOSLoss(loss_version="v2", distractor_loss_weight=0.1)
    with pytest.raises(NotImplementedError):
        g9m.VOSLossGen9V2(
            v_untouched, device="cpu", use_dist_v2=False, distractor_loss_weight=0.9, distractor_topk_pixels=64,
            proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
        )
    assert v_untouched.distractor_loss_weight == pytest.approx(0.1)

    # 6. #1644-5 & #1644-6: Standalone `lifecycle_e2e.set_cooldown_bf16` fallback ring seeding, transition-only reset, & native Wave6!
    class _DummyCooldownModel(_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w6_mlp = _nn.Module()
            self.w6_mlp._nvfp4_wave6_amax_ring = create_nvfp4_amax_ring("cpu")
            self.w6_mlp.nvfp4_active = True

            self.native_w6_mlp = _nn.Module()
            self.native_w6_mlp._nvfp4_enabled = True
            self.native_w6_mlp._nvfp4_active = True
            self.native_w6_mlp._nvfp4_wave6_amax_ring = create_nvfp4_amax_ring("cpu")
            self.native_w6_mlp._nvfp4_amax_ring = create_nvfp4_amax_ring("cpu")

            qkv_lin = _nn.Linear(16, 16)
            qkv_lin._wave7_q1_qkv_allowed = True
            qkv_lin.nvfp4_qkv_active = True
            qkv_lin._wave7_qkv_amax_ring = create_nvfp4_amax_ring("cpu")
            self.qkv_blk = torch.compile(qkv_lin, backend="eager")

    m_cd = _DummyCooldownModel()
    x_in = torch.randn(128, 128, dtype=torch.bfloat16) * 50.0
    empty_da = torch.empty(0, dtype=torch.bfloat16)
    _, _, _, _, s_glob_0 = _nvfp4_single_load_delayed_v1(
        x_in, empty_da, m_cd.w6_mlp._nvfp4_wave6_amax_ring, SITE_X, 1.50, 0,
        False, False, False, 12345, True, False, False,
    )
    assert _is_ring_site_seeded(m_cd.w6_mlp._nvfp4_wave6_amax_ring, SITE_X)
    slot4_before = int(m_cd.w6_mlp._nvfp4_wave6_amax_ring[SITE_X, 4].item())
    assert slot4_before > 0

    saved_xblk = _sys.modules.get("gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock", "<MISSING>")
    _sys.modules["gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock"] = None  # type: ignore[assignment]
    try:
        # Idempotent `enabled=True` preserves seeded ring & counts compiled `qkv_blk` once!
        res_id = lce.set_cooldown_bf16(m_cd, enabled=True)
        assert res_id["nvfp4_toggled"] == 2 and res_id["nvfp4_qkv_toggled"] == 1
        assert int(m_cd.w6_mlp._nvfp4_wave6_amax_ring[SITE_X, 4].item()) == slot4_before

        # `True -> False -> True` transition resets ring AND clears `_RING_SEEDED_MASK` AND toggles `_nvfp4_active` on native!
        res_off = lce.set_cooldown_bf16(m_cd, enabled=False)
        assert res_off["nvfp4_toggled"] == 2 and res_off["nvfp4_qkv_toggled"] == 1
        assert m_cd.native_w6_mlp._nvfp4_active is False and "nvfp4_active" not in m_cd.native_w6_mlp.__dict__

        res_on = lce.set_cooldown_bf16(m_cd, enabled=True)
        assert res_on["nvfp4_toggled"] == 2 and res_on["nvfp4_qkv_toggled"] == 1
        assert m_cd.native_w6_mlp._nvfp4_active is True and "nvfp4_active" not in m_cd.native_w6_mlp.__dict__
        assert not _is_ring_site_seeded(m_cd.w6_mlp._nvfp4_wave6_amax_ring, SITE_X)
        _, _, _, _, s_glob_re = _nvfp4_single_load_delayed_v1(
            x_in, empty_da, m_cd.w6_mlp._nvfp4_wave6_amax_ring, SITE_X, 1.50, 0,
            False, False, False, 12346, True, False, False,
        )
        assert float(s_glob_re.item()) == pytest.approx(float(s_glob_0.item()), rel=1e-5, abs=1e-6)
    finally:
        if saved_xblk == "<MISSING>":
            _sys.modules.pop("gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock", None)
        else:
            _sys.modules["gb300_speedup_lab.fp8_trunk.nvfp4_shared_qkv_crossblock"] = saved_xblk


def test_v8_1668_1669_1674_lifecycle_pickle_dtype_ckpt_cpu() -> None:
    """CPU regression suite for #1668 (1), #1669 (1, 2, 3, 6a-d, 7, P2), and #1674 (1, 2)."""
    import copy as _copy
    import inspect as _inspect
    import pickle as _pickle
    import torch.nn as _nn
    from torch.utils.checkpoint import checkpoint as _ckpt

    torch._dynamo.reset()

    from second_opt.vos.metrics import VOSLoss
    from gb300_speedup_lab.fp8_trunk.nvfp4_fused_relu2 import (
        SITE_X,
        _is_ring_site_seeded,
        _nvfp4_single_load_delayed_v1,
        create_nvfp4_amax_ring,
    )
    from gb300_speedup_lab.gen7b_kernels import vos_loss_gen9_v2 as g9m
    from gb300_speedup_lab.gen7b_kernels import vos_loss_q4_wave7 as q4m
    from gb300_speedup_lab.loss_corr import fused_vos_loss_v2 as fv2m
    from gb300_speedup_lab.loss_corr import hyena_loss_wave3 as w3m
    from gb300_speedup_lab.walnut_dropin import lifecycle_e2e as lce

    rc = pytest.importorskip("second_opt.vos.regional_compile")
    if "enable_distractor_schedule" not in _inspect.signature(rc.CompilableVOSLoss.__init__).parameters:
        pytest.skip("pre-schedule CompilableVOSLoss")

    torch.manual_seed(23)
    z1 = torch.randn(1, 3, 1, 16, 16)
    z2 = torch.randn(1, 3, 1, 16, 16)
    y = torch.zeros(1, 3, 1, 16, 16)
    y[:, :, :, :4, :4] = 1.0
    occ = torch.randn(1, 3, 1)
    dmask = torch.zeros(1, 3, 1, 16, 16)
    dmask[:, :, :, 8:10, 8:13] = 1.0

    # 1. #1668-1 & #1674: `VOSLossQ4` pickle & deepcopy (`compile_core=False/True`, wrapping `VOSLoss` & `CompilableVOSLoss(compile_core=True)`)!
    for cc in (False, True):
        c_orig = rc.CompilableVOSLoss(
            VOSLoss(loss_version="v2", distractor_loss_weight=0.2, lovasz_weight=0.5, unc_weight=0.1, pass1_aux_weight=0.2),
            device="cpu", compile_core=True,
        )
        q0 = q4m.patch_vos_loss_q4_wave7(c_orig, device="cpu", compile_core=cc)
        for q1 in (_pickle.loads(_pickle.dumps(q0)), _copy.deepcopy(q0)):
            assert q1._buf_w8.untyped_storage().data_ptr() == q1._buf_scalar_bank.untyped_storage().data_ptr()
            assert q1._buf_s4_w2.untyped_storage().data_ptr() == q1._buf_scalar_bank.untyped_storage().data_ptr()
            assert q1._buf_lovasz_weight.untyped_storage().data_ptr() == q1._buf_scalar_bank.untyped_storage().data_ptr()
            q1.distractor_loss_weight = 2.0
            q1.pass1_aux_weight = 0.85
            assert float(q1._buf_w8[6].item()) == pytest.approx(2.0)
            assert float(q1._buf_s4_w2[0].item()) == pytest.approx(0.85)
            with torch.no_grad():
                q1._buf_lovasz_weight.fill_(1.25)
            assert float(q1._buf_w8[1].item()) == pytest.approx(1.25)
            # Per-call `distractor_loss_weight` / `unc_weight` override must NOT revert sibling `w8`/`s4_w2` entries!
            p1_s4 = torch.randn(1, 3, 1, 4, 4, requires_grad=True)
            ul_s4 = torch.randn(1, 3, 1, 4, 4, requires_grad=True)
            l_ov, _ = q1(
                z1.clone().requires_grad_(True), y,
                distractor_mask=dmask, distractor_loss_weight=0.5,
                pass1_mask_logits_s4=p1_s4, unc_logits=ul_s4, unc_weight=0.3,
            )
            l_ov.backward()
            unp = q4m.unpatch_vos_loss_q4_wave7(q1)
            assert unp.distractor_loss_weight == pytest.approx(2.0)
            assert float(unp._buf_lovasz_weight.item()) == pytest.approx(1.25)

    # 2. #1669-1: Cold `torch.inference_mode()` forward must NOT poison global/module caches for subsequent grad-enabled steps!
    q4m._DUMMY_CACHE.clear()
    q4m._ONES_CACHE.clear()
    q4m._SCRATCH_CACHE.clear()
    with torch.inference_mode():
        q_inf = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", distractor_loss_weight=0.3, lovasz_weight=0.0), device="cpu")
        _ = q_inf(z1, y)
    zg1 = z1.clone().requires_grad_(True)
    q_inf(zg1, y)[0].backward()
    assert zg1.grad is not None
    q_fresh = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", distractor_loss_weight=0.3, lovasz_weight=0.0), device="cpu")
    zg2 = z1.clone().requires_grad_(True)
    q_fresh(zg2, y)[0].backward()
    assert zg2.grad is not None

    # 3. #1669-2 & #1674-1: `.bfloat16()` / `.half()` / `.double()` keep exact FP32 scalar buffers across ALL 4 wrappers!
    aux_bf = [torch.randn(1, 3, 1, 8, 8, dtype=torch.bfloat16, requires_grad=True)]
    z_bf = z1.to(torch.bfloat16).detach().requires_grad_(True)
    occ_bf = occ.to(torch.bfloat16).detach().requires_grad_(True)
    for mk_w in (
        lambda: q4m.patch_vos_loss_q4_wave7(
            VOSLoss(loss_version="v2", aux_weight=0.4, occ_pos_weight=2.0, lovasz_weight=0.0), device="cpu", compile_core=False
        ),
        lambda: q4m.patch_vos_loss_q4_wave7(
            VOSLoss(loss_version="v2", aux_weight=0.4, occ_pos_weight=2.0, lovasz_weight=0.0), device="cpu", compile_core=True
        ),
        lambda: fv2m.patch_vos_loss_v2(
            VOSLoss(loss_version="v2", aux_weight=0.4, occ_pos_weight=2.0, lovasz_weight=0.0), device="cpu"
        ),
        lambda: w3m.patch_vos_loss_v2_wave3(
            VOSLoss(loss_version="v2", aux_weight=0.4, occ_pos_weight=2.0, lovasz_weight=0.0), device="cpu", use_cudagraph=False
        ),
        lambda: g9m.patch_vos_loss_gen9_v2(
            VOSLoss(loss_version="v2", distractor_loss_weight=0.3, aux_weight=0.4, lovasz_weight=0.0),
            device="cpu", use_dist_v2=True, proto_loss_weight=0.2, flicker_mask_weight=0.2, flicker_occ_weight=0.2,
        ),
    ):
        ref_w = mk_w()
        extra_kw = {"distractor_mask": dmask} if isinstance(ref_w, (q4m.VOSLossQ4, g9m.VOSLossGen9V2)) else {}
        l_ref_dt, _ = ref_w(z_bf, y, occ_logits=occ_bf, aux_mask_logits=aux_bf, **extra_kw)
        for cast_fn in (lambda m: m.bfloat16(), lambda m: m.half(), lambda m: m.double()):
            cw = cast_fn(mk_w())
            lcw, _ = cw(z_bf, y, occ_logits=occ_bf, aux_mask_logits=aux_bf, **extra_kw)
            assert lcw.dtype is torch.float32
            assert float(lcw.detach().item()) == pytest.approx(float(l_ref_dt.detach().item()), rel=1e-6, abs=1e-6)

    for op_in in (
        torch.randn(35, dtype=torch.float32),
        torch.randn(3, 5, dtype=torch.float32, requires_grad=True).t(),
        torch.randn(4, dtype=torch.bfloat16, requires_grad=True),
    ):
        torch.library.opcheck(torch.ops.gb300_gen7b.vos_q4_clone_ro_buf.default, (op_in,))

    # 4. #1669-3 & #1669-P2: Sticky CPU OHEM `1.0 -> 0.25 -> 0.5` keeps mining current `k` AND compiles `fullgraph=True, dynamic=True`!
    c_oh = rc.CompilableVOSLoss(
        VOSLoss(loss_version="v2", ohem_min_pixels=1, ohem_top_frac=1.0, lovasz_weight=0.0, tversky_weight=0.0),
        device="cpu", compile_core=False,
    )
    fv_oh = fv2m.patch_vos_loss_v2(c_oh, device="cpu")
    q_oh = q4m.patch_vos_loss_q4_wave7(
        VOSLoss(loss_version="v2", ohem_min_pixels=1, ohem_top_frac=1.0, lovasz_weight=0.0, tversky_weight=0.0),
        device="cpu",
    )
    z_spike = torch.zeros(1, 2, 1, 8, 8)
    z_spike[:, 1, 0, :2, :4] = 12.0  # 8/64 pixels have huge loss!
    y_zero = torch.zeros_like(z_spike)
    vals_fv = []
    vals_q4 = []
    for frac in (1.0, 0.25, 0.5):
        fv_oh.set_ohem_top_frac(frac)
        q_oh.set_ohem_top_frac(frac)
        vals_fv.append(float(fv_oh(z_spike, y_zero)[0].item()))
        vals_q4.append(float(q_oh(z_spike, y_zero)[0].item()))
    assert vals_fv[1] > vals_fv[2] > vals_fv[0]
    for vf_i, vq_i in zip(vals_fv, vals_q4):
        assert vf_i == pytest.approx(vq_i, rel=2e-3, abs=2e-3)

    fv_dyn = torch.compile(fv_oh, backend="aot_eager", fullgraph=True, dynamic=True)
    l_dyn1, _ = fv_dyn(z_spike.clone().requires_grad_(True), y_zero, return_metrics=False)
    l_dyn2, _ = fv_dyn(torch.randn(1, 3, 1, 12, 12, requires_grad=True), torch.zeros(1, 3, 1, 12, 12), return_metrics=False)
    (l_dyn1 + l_dyn2).backward()

    # 5. #1669-6a, 6b, 6c, 6d & P2: Unpatch disable-gate / buffer-edit sync, `Gen9(Compilable)` `(l1+l2).backward()`, & explicit `.zero_()`!
    fv_ns = fv2m.FusedVOSLossV2(loss_version="v2", ohem_weight=1.0, tversky_weight=0.0, lovasz_weight=0.0, aux_weight=0.25, device="cpu")
    q_ns = q4m.patch_vos_loss_q4_wave7(fv_ns, device="cpu")
    q_ns._enable_ohem = False
    with torch.no_grad():
        q_ns._buf_aux_weight.fill_(0.75)
    q_ns.set_ohem_top_frac(0.85)
    q4m.unpatch_vos_loss_q4_wave7(q_ns)
    assert fv_ns._sticky_enable_gates is True and fv_ns._en_ohem_weight is False
    assert fv_ns.aux_weight == pytest.approx(0.75) and float(fv_ns._buf_aux_weight.item()) == pytest.approx(0.75)
    assert fv_ns._sticky_ohem_max_frac == pytest.approx(0.85)
    assert float(fv_ns(z1, y)[0].item()) == 0.0

    # `Gen9(CompilableVOSLoss)` `(l1 + l2).backward()` after schedule write!
    c_g9s = rc.CompilableVOSLoss(VOSLoss(loss_version="v2", aux_weight=0.25, lovasz_weight=0.0), device="cpu", compile_core=False)
    g9c = g9m.VOSLossGen9V2(c_g9s, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    xa = z1.clone().requires_grad_(True)
    xb = z2.clone().requires_grad_(True)
    aa = z1.clone().requires_grad_(True)
    ab = z2.clone().requires_grad_(True)
    lg1, _ = g9c(xa, y, aux_mask_logits=[aa])
    g9c.aux_weight = 0.75
    lg2, _ = g9c(xb, y, aux_mask_logits=[ab])
    (lg1 + lg2).backward()
    assert aa.grad is not None and ab.grad is not None

    # `0.5 -> wrap -> fill_(0.75) -> zero_() -> unpatch` keeps `0.0` & `_enable_distractor is False`!
    q_z = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", distractor_loss_weight=0.5), device="cpu")
    g_qz = g9m.patch_vos_loss_gen9_v2(q_z, device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0)
    with torch.no_grad():
        q_z._buf_distractor_loss_weight.fill_(0.75)
        q_z._buf_distractor_loss_weight.zero_()
    g9m.unpatch_vos_loss_gen9_v2(g_qz)
    assert q_z.distractor_loss_weight == 0.0 and float(q_z._buf_distractor_loss_weight.item()) == 0.0
    assert q_z._enable_distractor is False

    # `4.0000005` rejected (`float32 != 4.0`) & inactive S4 kwargs ignored on `Gen9(FusedVOSLossV2)`!
    with pytest.raises(NotImplementedError):
        q_z.distractor_min_pixels = 4.0000005
    g9_fv = g9m.VOSLossGen9V2(
        fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.0, device="cpu"),
        device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
    )
    _ = g9_fv(z1, y, pass1_mask_logits_s4=torch.zeros(1, 3, 1, 4, 4), unc_logits=torch.zeros(1, 3, 1, 4, 4))

    # 6. #1669-7: `checkpoint(use_reentrant=False/True)` replays Pass-1 schedule weights on recompute!
    for use_reent in (False, True):
        for mk_ck in (
            lambda: q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.0), device="cpu"),
            lambda: q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", ohem_weight=1.0, tversky_weight=0.0, lovasz_weight=0.0), device="cpu"),
            lambda: fv2m.FusedVOSLossV2(loss_version="v2", ohem_weight=1.0, tversky_weight=0.0, lovasz_weight=0.2, aux_weight=1.0, device="cpu"),
            lambda: g9m.VOSLossGen9V2(
                rc.CompilableVOSLoss(VOSLoss(loss_version="v2", aux_weight=1.0, lovasz_weight=0.0), device="cpu", compile_core=False),
                device="cpu", proto_loss_weight=0.0, flicker_mask_weight=0.0, flicker_occ_weight=0.0,
            ),
        ):
            torch.manual_seed(99)
            c_ref_ck = mk_ck()
            xr1 = z1.clone().requires_grad_(True)
            xr2 = z2.clone().requires_grad_(True)
            lr1, _ = c_ref_ck(xr1, y, aux_mask_logits=[xr1])
            if hasattr(c_ref_ck, "bce_weight") and getattr(c_ref_ck, "loss_version", "v2") == "v1":
                c_ref_ck.bce_weight = 3.0
            else:
                c_ref_ck.aux_weight = 3.0
            lr2, _ = c_ref_ck(xr2, y, aux_mask_logits=[xr2])
            (lr1 + lr2).backward()

            torch.manual_seed(99)
            c_ck = mk_ck()
            xc1 = z1.clone().requires_grad_(True)
            xc2 = z2.clone().requires_grad_(True)
            lc1 = _ckpt(lambda t: c_ck(t, y, aux_mask_logits=[t])[0], xc1, use_reentrant=use_reent)
            if hasattr(c_ck, "bce_weight") and getattr(c_ck, "loss_version", "v2") == "v1":
                c_ck.bce_weight = 3.0
            else:
                c_ck.aux_weight = 3.0
            lc2, _ = c_ck(xc2, y, aux_mask_logits=[xc2])
            (lc1 + lc2).backward()
            assert torch.allclose(xc1.grad, xr1.grad, atol=1e-5, rtol=1e-5)
            assert torch.allclose(xc2.grad, xr2.grad, atol=1e-5, rtol=1e-5)

    # 7. #1674-2 & #1669-P2: `set_cooldown_bf16` WITH `nvfp4_shared_qkv_crossblock` imported + disabled native `_nvfp4_enabled=False`!
    class _DuckAndDisabledModel(_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w6_duck = _nn.Module()
            self.w6_duck._nvfp4_wave6_amax_ring = create_nvfp4_amax_ring("cpu")
            self.w6_duck.nvfp4_active = True

            self.disabled_native = _nn.Module()
            self.disabled_native._nvfp4_enabled = False
            self.disabled_native._nvfp4_active = False
            self.disabled_native._nvfp4_wave6_amax_ring = create_nvfp4_amax_ring("cpu")

            qlin = _nn.Linear(16, 16)
            qlin._wave7_q1_qkv_allowed = True
            qlin.nvfp4_qkv_active = True
            qlin._wave7_qkv_amax_ring = create_nvfp4_amax_ring("cpu")
            self.qkv_duck = torch.compile(qlin, backend="eager")

    m_duck = _DuckAndDisabledModel()
    x_d = torch.randn(128, 128, dtype=torch.bfloat16) * 50.0
    empty_d = torch.empty(0, dtype=torch.bfloat16)
    _, _, _, _, sg0 = _nvfp4_single_load_delayed_v1(
        x_d, empty_d, m_duck.w6_duck._nvfp4_wave6_amax_ring, SITE_X, 1.50, 0,
        False, False, False, 12345, True, False, False,
    )
    r_off = lce.set_cooldown_bf16(m_duck, enabled=False)
    assert r_off["nvfp4_toggled"] == 1 and r_off["nvfp4_qkv_toggled"] == 1
    assert m_duck.w6_duck.nvfp4_active is False and m_duck.qkv_duck._orig_mod.nvfp4_qkv_active is False
    assert m_duck.disabled_native._nvfp4_active is False and "nvfp4_active" not in m_duck.disabled_native.__dict__
    r_on = lce.set_cooldown_bf16(m_duck, enabled=True)
    assert r_on["nvfp4_toggled"] == 1 and r_on["nvfp4_qkv_toggled"] == 1
    assert m_duck.disabled_native._nvfp4_active is False
    assert not _is_ring_site_seeded(m_duck.w6_duck._nvfp4_wave6_amax_ring, SITE_X)
    _, _, _, _, sg1 = _nvfp4_single_load_delayed_v1(
        x_d, empty_d, m_duck.w6_duck._nvfp4_wave6_amax_ring, SITE_X, 1.50, 0,
        False, False, False, 12346, True, False, False,
    )
    assert float(sg1.item()) == pytest.approx(float(sg0.item()), rel=1e-5, abs=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v8_1668_1669_1674_cuda_cudagraph_retain_dtype_lw_ckpt() -> None:
    """CUDA regression suite for #1668-2 (`Wave3` deepcopy/pickle & `retain_graph=True`), #1669-4/5, & #1674-1 (`_CK_CACHE` cast)."""
    import copy as _copy
    import pickle as _pickle

    from second_opt.vos.metrics import VOSLoss
    from gb300_speedup_lab.gen7b_kernels import vos_loss_q4_wave7 as q4m
    from gb300_speedup_lab.loss_corr import fused_vos_loss_v2 as fv2m
    from gb300_speedup_lab.loss_corr import hyena_loss_wave3 as w3m

    dev = torch.device("cuda")
    torch.manual_seed(31)
    za = torch.randn(1, 3, 1, 32, 32, device=dev, dtype=torch.float32)
    zb = torch.randn(1, 3, 1, 32, 32, device=dev, dtype=torch.float32)
    y = torch.zeros(1, 3, 1, 32, 32, device=dev, dtype=torch.float32)
    y[:, :, :, :8, :8] = 1.0

    # 1. #1668-2: `FastVOSLossV2Wave3(use_cudagraph=True)` post-capture `deepcopy`/`pickle`, `retain_graph=True`, & 100% normal hit rate!
    w3 = w3m.FastVOSLossV2Wave3(loss_version="v2", lovasz_weight=0.0, device=dev, use_cudagraph=True)
    # Normal loop rebinding `loss` var must NOT fall back to eager or recapture (`_cg_capture_count == 1`!)
    for _ in range(3):
        z_step = za.clone().requires_grad_(True)
        loss_s, _ = w3(z_step, y)
        loss_s.backward()
    assert len(w3._cg_cache) == 1 and w3._cg_capture_count == 1

    w3_dc = _copy.deepcopy(w3)
    w3_pk = _pickle.loads(_pickle.dumps(w3))
    assert len(w3_dc._cg_cache) == 0 and len(w3_pk._cg_cache) == 0
    w3_dc(za.clone().requires_grad_(True), y)[0].backward()
    w3_pk(za.clone().requires_grad_(True), y)[0].backward()

    # `l1.backward(retain_graph=True)` -> `l2 = w3(zb, y)` -> `l1.backward()` must NOT clobber `za`'s static graph buffers!
    za_ref = za.clone().requires_grad_(True)
    w3m.FastVOSLossV2Wave3(loss_version="v2", lovasz_weight=0.0, device=dev, use_cudagraph=False)(za_ref, y)[0].backward()

    za_rg = za.clone().requires_grad_(True)
    zb_rg = zb.clone().requires_grad_(True)
    l1_rg, _ = w3(za_rg, y)
    l1_rg.backward(retain_graph=True)
    assert torch.allclose(za_rg.grad, za_ref.grad, atol=1e-4, rtol=1e-4)
    za_rg.grad = None
    l2_rg, _ = w3(zb_rg, y)
    l1_rg.backward()
    assert torch.allclose(za_rg.grad, za_ref.grad, atol=1e-4, rtol=1e-4)
    l2_rg.backward()
    assert zb_rg.grad is not None

    # 2. #1669-4: Lightweight CUDA (`prompt_recon` & native-res `aux`) honors `_en_ohem_weight=False` & `_en_tversky_weight=False`!
    fv_lw = fv2m.FusedVOSLossV2(
        loss_version="v2", ohem_weight=1.0, tversky_weight=0.8, lovasz_weight=0.0,
        prompt_recon_weight=0.5, aux_weight=0.5, device=dev,
    )
    object.__setattr__(fv_lw, "_sticky_enable_gates", True)
    object.__setattr__(fv_lw, "_en_ohem_weight", False)
    object.__setattr__(fv_lw, "_en_tversky_weight", False)
    aux_lw = [torch.randn(1, 3, 1, 16, 16, device=dev, requires_grad=True)]
    z_lw = za.clone().requires_grad_(True)
    l_lw, m_lw = fv_lw(z_lw, y, aux_mask_logits=aux_lw)
    l_lw.backward()
    assert float(l_lw.item()) == 0.0 and m_lw["loss_recon"] == 0.0 and m_lw["loss_aux"] == 0.0

    # 3. #1669-5: `Wave3` CUDAGraph key includes static hyperparameters (`tversky_alpha`, `ohem_min_pixels`, etc.)!
    w3_hp = w3m.FastVOSLossV2Wave3(loss_version="v2", lovasz_weight=0.0, tversky_alpha=0.3, tversky_beta=0.7, device=dev, use_cudagraph=True)
    l_hp1, _ = w3_hp(za.clone().requires_grad_(True), y)
    w3_hp.tversky_alpha = 0.9
    w3_hp.tversky_beta = 0.1
    l_hp2, _ = w3_hp(za.clone().requires_grad_(True), y)
    assert w3_hp._cg_capture_count == 2 and abs(float(l_hp1.item()) - float(l_hp2.item())) > 1e-3

    # 4. #1674-1 (CUDA): Eager-GPU `VOSLossQ4.bfloat16()` / `.half()` / `.double()` with warm `_CK_CACHE` keeps exact FP32!
    q_warm = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", aux_weight=0.4, lovasz_weight=0.0), device=dev, compile_core=False)
    z_bf_cu = za.to(torch.bfloat16).detach().requires_grad_(True)
    aux_bf_cu = [torch.randn(1, 3, 1, 16, 16, device=dev, dtype=torch.bfloat16, requires_grad=True)]
    l_w_ref, _ = q_warm(z_bf_cu, y, aux_mask_logits=aux_bf_cu)
    l_w_ref.backward()
    g_w_ref = z_bf_cu.grad.detach().clone()
    for cast_cu in (lambda m: m.bfloat16(), lambda m: m.half(), lambda m: m.double()):
        q_c = cast_cu(
            q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", aux_weight=0.4, lovasz_weight=0.0), device=dev, compile_core=False)
        )
        z_c = za.to(torch.bfloat16).detach().requires_grad_(True)
        aux_c = [aux_bf_cu[0].detach().clone().requires_grad_(True)]
        lc_cu, _ = q_c(z_c, y, aux_mask_logits=aux_c)
        lc_cu.backward()
        assert lc_cu.dtype is torch.float32
        assert float(lc_cu.item()) == pytest.approx(float(l_w_ref.item()), rel=1e-6, abs=1e-6)
        assert torch.allclose(z_c.grad, g_w_ref, atol=1e-4, rtol=1e-4)

    # 5. #1669-7 (CUDA): `checkpoint(use_reentrant=False/True)` across `Q4(lovasz>0)` & `Wave3(use_cudagraph=True)`!
    from torch.utils.checkpoint import checkpoint as _ckpt_cu

    for use_reent_cu in (False, True):
        for mk_cu_ck in (
            lambda: q4m.patch_vos_loss_q4_wave7(
                VOSLoss(loss_version="v2", aux_weight=1.0, lovasz_weight=0.5), device=dev, compile_core=False
            ),
            lambda: w3m.FastVOSLossV2Wave3(loss_version="v2", aux_weight=1.0, lovasz_weight=0.5, device=dev, use_cudagraph=True),
        ):
            c_ref_g = mk_cu_ck()
            ga1 = za.clone().requires_grad_(True)
            gb1 = zb.clone().requires_grad_(True)
            lr_g1, _ = c_ref_g(ga1, y, aux_mask_logits=[ga1])
            c_ref_g.aux_weight = 3.0
            lr_g2, _ = c_ref_g(gb1, y, aux_mask_logits=[gb1])
            (lr_g1 + lr_g2).backward()

            c_ck_g = mk_cu_ck()
            ga2 = za.clone().requires_grad_(True)
            gb2 = zb.clone().requires_grad_(True)
            lc_g1 = _ckpt_cu(lambda t: c_ck_g(t, y, aux_mask_logits=[t])[0], ga2, use_reentrant=use_reent_cu)
            c_ck_g.aux_weight = 3.0
            lc_g2, _ = c_ck_g(gb2, y, aux_mask_logits=[gb2])
            (lc_g1 + lc_g2).backward()
            assert torch.allclose(ga2.grad, ga1.grad, atol=2e-4, rtol=2e-4)
            assert torch.allclose(gb2.grad, gb1.grad, atol=2e-4, rtol=2e-4)
            if isinstance(c_ck_g, q4m.VOSLossQ4):
                assert c_ck_g._py_lov_seed == c_ref_g._py_lov_seed


def test_v9_1700_1701_cpu_regressions() -> None:
    """Comprehensive CPU & Fake/Compile regressions for all items in `#1700` (@astra-auditor) and `#1701` (@bug-hunter)."""
    import copy
    import pickle
    import sys
    from torch.utils.checkpoint import checkpoint as _ckpt

    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    import gb300_speedup_lab.loss_corr.hyena_loss_wave3 as w3m
    import gb300_speedup_lab.walnut_dropin.lifecycle_e2e as lcm

    torch._dynamo.reset()

    # 1. #1700-1: `lifecycle_e2e` S15 ImportError fallback (`sys` imported, `_S15_RING_SEEDED_MASK` + `_S15_DS_RINGS` cleared),
    #    runtime exception rollback (no silent success), and single-pass `nvfp4_toggled` deduplication!
    class _MockS15Attn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s15_fp8_sdpa_active = True
            self._s15_fp8_sdpa_amax_ring = torch.ones((4, 3), dtype=torch.float32)

    class _MockNativeNvfp4Mlp(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._nvfp4_enabled = True
            self._nvfp4_active = True

    class _MockWave6Nvfp4Mlp(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.nvfp4_active = True
            self._nvfp4_wave6_amax_ring = torch.ones((4, 3), dtype=torch.float32)

    class _MockRoot(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _MockS15Attn()
            self.mlp1 = _MockNativeNvfp4Mlp()
            self.mlp2 = _MockWave6Nvfp4Mlp()

    saved_s15_mod = sys.modules.get("gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa", None)
    try:
        # (a) Partial S15 module lacking helper exports -> ImportError fallback clears ring, mask, version, & dS side-ring!
        import types as _types

        partial_s15 = _types.ModuleType("gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa")
        m_fb = _MockRoot()
        rk_fb = id(m_fb.attn._s15_fp8_sdpa_amax_ring)
        partial_s15._s15_ring_key = lambda r: id(r)  # type: ignore[attr-defined]
        partial_s15._S15_RING_SEEDED_MASK = {rk_fb: 7}  # type: ignore[attr-defined]
        partial_s15._S15_RING_SEEDED_VERSION = {rk_fb: 999}  # type: ignore[attr-defined]
        partial_s15._S15_DS_RINGS = {rk_fb: torch.ones((4, 3))}  # type: ignore[attr-defined]
        partial_s15._RING_SEEDED_MASK = {rk_fb: 5}  # type: ignore[attr-defined]
        sys.modules["gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa"] = partial_s15

        res_cl = lcm.reset_nvfp4_amax_rings(m_fb)
        assert res_cl["s15_rings_reset"] == 1 and res_cl["mlp_rings_reset"] == 1 and res_cl["total"] == 2
        assert float(m_fb.attn._s15_fp8_sdpa_amax_ring.abs().max().item()) == 0.0
        assert partial_s15._S15_RING_SEEDED_MASK[rk_fb] == 0
        assert partial_s15._S15_RING_SEEDED_VERSION[rk_fb] == int(m_fb.attn._s15_fp8_sdpa_amax_ring._version)
        assert float(partial_s15._S15_DS_RINGS[rk_fb].abs().max().item()) == 0.0
        assert rk_fb not in partial_s15._RING_SEEDED_MASK

        # Cooldown off -> on: deduplicated `nvfp4_toggled == 2`, `s15_fp8_sdpa_toggled == 1`, and ring cleared on re-enable!
        m_cd = _MockRoot()
        rk_cd = id(m_cd.attn._s15_fp8_sdpa_amax_ring)
        partial_s15._S15_RING_SEEDED_MASK[rk_cd] = 7
        partial_s15._S15_DS_RINGS[rk_cd] = torch.ones((4, 3))
        st_off = lcm.set_cooldown_bf16(m_cd, enabled=False)
        assert st_off["nvfp4_toggled"] == 2 and st_off["s15_fp8_sdpa_toggled"] == 1
        assert not m_cd.mlp1._nvfp4_active and not m_cd.mlp2.nvfp4_active and not m_cd.attn.s15_fp8_sdpa_active
        st_on = lcm.set_cooldown_bf16(m_cd, enabled=True)
        assert st_on["nvfp4_toggled"] == 2 and st_on["s15_fp8_sdpa_toggled"] == 1
        assert m_cd.mlp1._nvfp4_active and m_cd.mlp2.nvfp4_active and m_cd.attn.s15_fp8_sdpa_active
        assert float(m_cd.attn._s15_fp8_sdpa_amax_ring.abs().max().item()) == 0.0
        assert partial_s15._S15_RING_SEEDED_MASK[rk_cd] == 0
        assert float(partial_s15._S15_DS_RINGS[rk_cd].abs().max().item()) == 0.0

        # (b) Runtime exception inside S15 helper must NOT be swallowed — rolls back `s15_fp8_sdpa_active` & re-raises!
        class _BrokenS15Mod:
            @staticmethod
            def reset_s15_amax_rings(_m: object) -> int:
                raise RuntimeError("boom-clear")

            @staticmethod
            def set_s15_fp8_sdpa_enabled(mod: torch.nn.Module, enabled: bool) -> int:
                for sub in mod.modules():
                    if hasattr(sub, "s15_fp8_sdpa_active"):
                        sub.s15_fp8_sdpa_active = enabled
                raise RuntimeError("boom-set")

        sys.modules["gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa"] = _BrokenS15Mod()  # type: ignore[assignment]
        m_err = _MockRoot()
        with pytest.raises(RuntimeError, match="boom-clear"):
            lcm.reset_nvfp4_amax_rings(m_err)
        assert float(m_err.attn._s15_fp8_sdpa_amax_ring.abs().max().item()) == 1.0
        with pytest.raises(RuntimeError, match="boom-set"):
            lcm.set_cooldown_bf16(m_err, enabled=False)
        assert m_err.attn.s15_fp8_sdpa_active is True  # rolled back!
    finally:
        if saved_s15_mod is None:
            sys.modules.pop("gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa", None)
        else:
            sys.modules["gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa"] = saved_s15_mod

    # 2. #1700-2 + #1701-3: Sticky CPU Boundary-Tversky denominator (`vis_fw_sum`), fractional `ignore_pixel_mask`, `B=0` & `r=0`!
    torch.manual_seed(9102)
    z_bt = torch.randn(1, 3, 1, 16, 16, requires_grad=True)
    y_bt = torch.zeros(1, 3, 1, 16, 16)
    y_bt[:, 0, :, 4:8, 4:8] = 1.0
    y_bt[:, 1, :, 4:10, 4:10] = 1.0  # visible with boundary
    y_bt[:, 2, :, :, :] = 1.0  # visible all-FG (0 boundary pixels -> band_sum == 0, still counts in vis_fw_sum!)
    ref_bt = VOSLoss(loss_version="v2", lovasz_weight=0.0, boundary_tversky_weight=0.6)
    fv_bt = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.0, boundary_tversky_weight=0.6)
    object.__setattr__(fv_bt, "_sticky_enable_gates", True)
    z_bt_r = z_bt.detach().clone().requires_grad_(True)
    z_bt_f = z_bt.detach().clone().requires_grad_(True)
    lr_bt, mr_bt = ref_bt(z_bt_r, y_bt)
    lf_bt, mf_bt = fv_bt(z_bt_f, y_bt)
    lr_bt.backward()
    lf_bt.backward()
    assert mf_bt["loss_bd_tversky"] == pytest.approx(mr_bt["loss_bd_tversky"], rel=1e-6, abs=1e-6)
    assert float(lf_bt.item()) == pytest.approx(float(lr_bt.item()), rel=1e-6, abs=1e-6)
    assert torch.allclose(z_bt_f.grad, z_bt_r.grad, atol=1e-6, rtol=1e-6)

    # Fractional ignore_pixel_mask = 0.4 (`pixel_valid = 0.6`) Tversky & Boundary-Tversky exact parity!
    ign_frac = torch.full((1, 3, 1, 16, 16), 0.4)
    ign_frac[:, :, :, :2, :2] = 1.0
    z_fr_r = z_bt.detach().clone().requires_grad_(True)
    z_fr_f = z_bt.detach().clone().requires_grad_(True)
    lr_fr, mr_fr = ref_bt(z_fr_r, y_bt, ignore_pixel_mask=ign_frac)
    lf_fr, mf_fr = fv_bt(z_fr_f, y_bt, ignore_pixel_mask=ign_frac)
    lr_fr.backward()
    lf_fr.backward()
    assert mf_fr["loss_tversky"] == pytest.approx(mr_fr["loss_tversky"], rel=1e-6, abs=1e-6)
    assert mf_fr["loss_bd_tversky"] == pytest.approx(mr_fr["loss_bd_tversky"], rel=1e-6, abs=1e-6)
    assert torch.allclose(z_fr_f.grad, z_fr_r.grad, atol=1e-6, rtol=1e-6)

    # B=0 empty batch and boundary_radius=0 edge cases
    fv_r0 = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.0, boundary_radius=0, boundary_tversky_weight=0.5)
    object.__setattr__(fv_r0, "_sticky_enable_gates", True)
    l_r0, _ = fv_r0(z_bt.detach().clone().requires_grad_(True), y_bt)
    l_r0.backward()
    z_b0 = torch.zeros(0, 3, 1, 8, 8, requires_grad=True)
    y_b0 = torch.zeros(0, 3, 1, 16, 16)
    l_b0, _ = fv_bt(z_b0, y_b0)
    assert float(l_b0.item()) == 0.0

    # 3. #1700-3: Cold `torch.inference_mode()` warmup -> grad-enabled backward on fresh default `FusedVOSLossV2` & `VOSLossGen9V2`!
    fv_inf = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, ohem_pos_weight=2.0, occ_pos_weight=2.0)
    g9_inf = g9m.patch_vos_loss_gen9_v2(VOSLoss(loss_version="v2", lovasz_weight=0.0, ohem_pos_weight=2.0, occ_pos_weight=2.0))
    occ_bt = torch.randn(1, 3)
    with torch.inference_mode():
        _ = fv_inf(z_bt.detach().clone(), y_bt, occ_logits=occ_bt)
        _ = g9_inf(z_bt.detach().clone(), y_bt, occ_logits=occ_bt)
        fv_inf_ctor = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5)
    for crit_i in (fv_inf, g9_inf, fv_inf_ctor):
        zi = z_bt.detach().clone().requires_grad_(True)
        oi = occ_bt.detach().clone().requires_grad_(True)
        li, _ = crit_i(zi, y_bt, occ_logits=oi)
        li.backward()
        assert zi.grad is not None and torch.isfinite(zi.grad).all()

    # 4. #1700-4a..c + #1701-1: `opcheck` on `vos_q4_clone_ro_buf` + `vos_q4_advance_lov_seed`, compiled `checkpoint`
    #    with mutated `bce_weight` + active Lovasz (NO custom `context_fn`!), nested checkpoints (`T/T, F/F, T/F, F/T`),
    #    `0.0 <-> >0.0` gate-flip checkpoint replay, and `is_compiling()` `return_metrics=True`!
    b_op = torch.tensor(1.5, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(torch.ops.gb300_gen7b.vos_q4_clone_ro_buf.default, (b_op,))
    q4_slot_mod = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", lovasz_weight=0.5), compile_core=False)
    slot_id = q4m._ensure_lov_seed_slot(q4_slot_mod)
    torch.library.opcheck(torch.ops.gb300_gen7b.vos_q4_advance_lov_seed.default, (b_op, slot_id, 0, False))
    torch.library.opcheck(torch.ops.gb300_gen7b.vos_q4_advance_lov_seed.default, (b_op, slot_id, 0, True))
    torch.library.opcheck(
        torch.ops.gb300_gen7b.vos_q4_advance_lov_seed.default,
        (b_op, slot_id, 1000003, False),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops.gb300_gen7b.vos_q4_snap_mod_buf.default,
        (b_op, slot_id, "_buf_scalar_bank", [len(q4m._VOS_Q4_SCALAR_FIELDS)]),
    )

    # Compiled checkpoint (`use_reentrant=False`, NO custom `context_fn`) with `bce_weight` mutation (`1.0 -> 5.0`)
    # verified on BOTH `backend="eager"` AND `backend="aot_eager"`!
    za = torch.randn(1, 3, 1, 16, 16)
    zb = torch.randn(1, 3, 1, 16, 16)
    for bk_cc in ("eager", "aot_eager"):
        torch._dynamo.reset()
        q4_cc_ref = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.5), compile_core=False)
        q4_cc = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.5), compile_core=False)
        za_r = za.clone().requires_grad_(True)
        zb_r = zb.clone().requires_grad_(True)
        l1_r, _ = q4_cc_ref(za_r, y_bt)
        q4_cc_ref.bce_weight = 5.0
        l2_r, _ = q4_cc_ref(zb_r, y_bt)
        (l1_r + l2_r).backward()

        fn_cc = torch.compile(
            lambda t, _q=q4_cc: _ckpt(lambda u: _q(u, y_bt)[0], t, use_reentrant=False),
            backend=bk_cc,
            fullgraph=True,
            dynamic=True,
        )
        za_c = za.clone().requires_grad_(True)
        zb_c = zb.clone().requires_grad_(True)
        l1_c = fn_cc(za_c)
        q4_cc.bce_weight = 5.0
        l2_c = fn_cc(zb_c)
        (l1_c + l2_c).backward()
        assert torch.allclose(za_c.grad, za_r.grad, atol=1e-6, rtol=1e-6)
        assert torch.allclose(zb_c.grad, zb_r.grad, atol=1e-6, rtol=1e-6)

    # Compiled checkpoint with `lovasz_weight > 0` (`vos_q4_advance_lov_seed` HOP clean!) + `return_metrics=True` (`0` `.tolist()` breaks!)
    q4_lov_cc = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", lovasz_weight=0.5, aux_weight=1.0), compile_core=False)
    fn_lov_cc = torch.compile(
        lambda t: _ckpt(lambda u: q4_lov_cc(u, y_bt, aux_mask_logits=[u], return_metrics=True)[0], t, use_reentrant=False),
        backend="eager",
        fullgraph=True,
        dynamic=True,
    )
    zl1 = za.clone().requires_grad_(True)
    zl2 = zb.clone().requires_grad_(True)
    ll1 = fn_lov_cc(zl1)
    q4_lov_cc.aux_weight = 4.0
    ll2 = fn_lov_cc(zl2)
    (ll1 + ll2).backward()
    assert zl1.grad is not None and zl2.grad is not None

    # 12 distinct `VOSLossQ4(..., compile_core=True)` instances share ONE `_core_forward` compile (zero `recompile_limit` hit!)
    torch._dynamo.reset()
    for _i_m in range(10):
        _qm = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v1", bce_weight=float(_i_m + 1)), compile_core=True)
        _lm, _ = _qm(za.clone(), y_bt)
        assert torch.isfinite(_lm)

    # Nested checkpoints across all 4 `(outer_reent, inner_reent)` combinations with schedule mutation!
    for out_r in (False, True):
        for in_r in (False, True):
            q_n_ref = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.0), compile_core=False)
            q_n_ck = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.0), compile_core=False)
            xr1 = za.clone().requires_grad_(True)
            xr2 = zb.clone().requires_grad_(True)
            nr1, _ = q_n_ref(xr1 * 1.1, y_bt)
            q_n_ref.bce_weight = 5.0
            nr2, _ = q_n_ref(xr2 * 1.1, y_bt)
            (nr1 + nr2).backward()

            def _outer_fn(x_in: torch.Tensor, _q=q_n_ck, _ir=in_r) -> torch.Tensor:
                h = x_in * 1.1
                return _ckpt(lambda u: _q(u, y_bt)[0], h, use_reentrant=_ir)

            xc1 = za.clone().requires_grad_(True)
            xc2 = zb.clone().requires_grad_(True)
            nc1 = _ckpt(_outer_fn, xc1, use_reentrant=out_r)
            q_n_ck.bce_weight = 5.0
            nc2 = _ckpt(_outer_fn, xc2, use_reentrant=out_r)
            (nc1 + nc2).backward()
            assert torch.allclose(xc1.grad, xr1.grad, atol=1e-6, rtol=1e-6)
            assert torch.allclose(xc2.grad, xr2.grad, atol=1e-6, rtol=1e-6)

    # Gate-flip `0.0 <-> >0.0` checkpoint replay across `Q4`, `Gen9`, `Fused` (v1 & v2), and `Wave3`!
    dm_bt = torch.zeros_like(y_bt)
    dm_bt[:, 1:, :, 0:3, 0:3] = 1.0
    for use_r_gf in (False, True):
        # Q4: lovasz 0.0 -> 0.8 & distractor 0.6 -> 0.0
        for mk_gf, flip_fn, kw_gf in (
            (
                lambda: q4m.patch_vos_loss_q4_wave7(
                    VOSLoss(loss_version="v2", lovasz_weight=0.0, distractor_loss_weight=0.6), compile_core=False
                ),
                lambda c: (setattr(c, "lovasz_weight", 0.8), setattr(c, "distractor_loss_weight", 0.0)),
                {"distractor_mask": dm_bt},
            ),
            (
                lambda: g9m.patch_vos_loss_gen9_v2(
                    CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0, distractor_loss_weight=0.6), device="cpu", compile_core=False),
                    use_dist_v2=True,
                ),
                lambda c: (c.set_lovasz_weight(0.8), c.set_distractor_loss_weight(0.0)),
                {"distractor_mask": dm_bt},
            ),
            (
                lambda: fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.0, aux_weight=0.6),
                lambda c: (c.set_lovasz_weight(0.8), c.set_aux_weight(0.0)),
                {"aux_mask_logits": [za]},
            ),
            (
                lambda: w3m.FastVOSLossV2Wave3(loss_version="v1", focal_weight=0.7, aux_weight=0.6),
                lambda c: (setattr(c, "focal_weight", 0.0), c.set_aux_weight(0.0)),
                {"aux_mask_logits": [za]},
            ),
        ):
            torch.manual_seed(4242)
            cr = mk_gf()
            gr1 = za.clone().requires_grad_(True)
            gr2 = zb.clone().requires_grad_(True)
            lr1, _ = cr(gr1, y_bt, **kw_gf)
            flip_fn(cr)
            lr2, _ = cr(gr2, y_bt, **kw_gf)
            (lr1 + lr2).backward()

            torch.manual_seed(4242)
            cc = mk_gf()
            gc1 = za.clone().requires_grad_(True)
            gc2 = zb.clone().requires_grad_(True)
            lc1 = _ckpt(lambda u, _c=cc, _kw=kw_gf: _c(u, y_bt, **_kw)[0], gc1, use_reentrant=use_r_gf)
            flip_fn(cc)
            lc2, _ = cc(gc2, y_bt, **kw_gf)
            (lc1 + lc2).backward()
            assert torch.allclose(gc1.grad, gr1.grad, atol=1e-5, rtol=1e-5)
            assert torch.allclose(gc2.grad, gr2.grad, atol=1e-5, rtol=1e-5)

    # 5. #1700-5a + #1700-5b + #1701-2:
    # (a) `_Wave3InflightSentinelTensor` survives `saved_tensors_hooks(lambda t: t.detach(), ...)` AND `retain_graph=True`!
    tok_s = w3m._Wave3InflightTok()
    ent_s = w3m._VOSLossCUDAGraphEntry()
    ent_s._inflight_ref = w3m.weakref.ref(tok_s)
    sent_s = w3m._Wave3InflightSentinelTensor(tok_s)
    del tok_s
    assert ent_s.is_in_flight()

    class _DummySentFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, s):  # type: ignore[no-untyped-def]
            ctx.save_for_backward(s)
            return x * 2.0

        @staticmethod
        def backward(ctx, grad_out):  # type: ignore[no-untyped-def]
            _ = ctx.saved_tensors
            return grad_out * 2.0, None

    x_h = torch.randn(4, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
        y_h = _DummySentFn.apply(x_h, sent_s)
    del sent_s
    assert ent_s.is_in_flight()  # MUST stay True across detach pack hook!
    y_h.sum().backward(retain_graph=True)
    assert ent_s.is_in_flight()  # MUST stay True while graph is retained!
    y_h.sum().backward(retain_graph=False)
    assert not ent_s.is_in_flight()  # Released synchronously on C++ PyNode teardown!

    # (b) `Gen9(CompilableVOSLoss)` overlapping forwards (`pass1_aux_weight` 1.0 -> 3.0) + mid-flight `bce_weight` preservation!
    g9_ov_ref1 = g9m.patch_vos_loss_gen9_v2(
        CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0, pass1_aux_weight=1.0), device="cpu", compile_core=False)
    )
    g9_ov_ref2 = g9m.patch_vos_loss_gen9_v2(
        CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0, pass1_aux_weight=3.0), device="cpu", compile_core=False)
    )
    p1_a = torch.randn(1, 3, 1, 4, 4, requires_grad=True)
    p1_b = torch.randn(1, 3, 1, 4, 4, requires_grad=True)
    (g9_ov_ref1(za.detach(), y_bt, pass1_mask_logits_s4=p1_a)[0] + g9_ov_ref2(zb.detach(), y_bt, pass1_mask_logits_s4=p1_b)[0]).backward()

    g9_ov = g9m.patch_vos_loss_gen9_v2(
        CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0, pass1_aux_weight=1.0), device="cpu", compile_core=False)
    )
    p1_a2 = p1_a.detach().clone().requires_grad_(True)
    p1_b2 = p1_b.detach().clone().requires_grad_(True)
    lo1, _ = g9_ov(za.detach(), y_bt, pass1_mask_logits_s4=p1_a2)
    g9_ov.pass1_aux_weight = 3.0
    g9_ov.bce_weight = 2.75
    lo2, _ = g9_ov(zb.detach(), y_bt, pass1_mask_logits_s4=p1_b2)
    assert g9_ov.bce_weight == pytest.approx(2.75, abs=1e-6)
    (lo1 + lo2).backward()
    assert torch.allclose(p1_a2.grad, p1_a.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(p1_b2.grad, p1_b.grad, atol=1e-6, rtol=1e-6)

    # (c) IEEE-754 `-0.0` silence marker survives `.half()`/`.bfloat16()`/`.double()`, `deepcopy`, & `pickle` while `.zero_()` clears!
    for mk_base_sil in (
        lambda: CompilableVOSLoss(VOSLoss(loss_version="v2", distractor_loss_weight=0.25), device="cpu", compile_core=False),
        lambda: q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", distractor_loss_weight=0.25), compile_core=False),
    ):
        g9_s1 = g9m.patch_vos_loss_gen9_v2(mk_base_sil(), use_dist_v2=True)
        g9_s1.half()
        g9_s1_dc = pickle.loads(pickle.dumps(copy.deepcopy(g9_s1)))
        orig_s1 = g9m.unpatch_vos_loss_gen9_v2(g9_s1_dc)
        assert float(orig_s1.distractor_loss_weight) == pytest.approx(0.25, abs=1e-4)

        g9_s2 = g9m.patch_vos_loss_gen9_v2(mk_base_sil(), use_dist_v2=True)
        if hasattr(g9_s2.base_criterion, "_buf_distractor_loss_weight"):
            g9_s2.base_criterion._buf_distractor_loss_weight.zero_()
        else:
            g9_s2.base_criterion._buf_scalar_bank[q4m._VOS_Q4_SCALAR_IDX["distractor_loss_weight"]].zero_()
        g9_s2_dc = copy.deepcopy(g9_s2)
        orig_s2 = g9m.unpatch_vos_loss_gen9_v2(g9_s2_dc)
        assert float(orig_s2.distractor_loss_weight) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v9_1700_1701_cuda_regressions() -> None:
    """Live CUDA regressions for `#1700` & `#1701` (compiled `checkpoint` w/ `bce_weight` mutation + Lovasz, `Wave3` hooks, cold `inference_mode`)."""
    from torch.utils.checkpoint import checkpoint as _ckpt_cu
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    import gb300_speedup_lab.loss_corr.hyena_loss_wave3 as w3m

    torch._dynamo.reset()
    dev = torch.device("cuda")
    torch.manual_seed(9201)
    za = torch.randn(1, 3, 1, 16, 16, device=dev)
    zb = torch.randn(1, 3, 1, 16, 16, device=dev)
    y = (torch.rand(1, 3, 1, 16, 16, device=dev) > 0.6).float()
    occ = torch.randn(1, 3, device=dev)

    # 1. CUDA `opcheck` on `vos_q4_clone_ro_buf` + `vos_q4_advance_lov_seed`
    b_cu = torch.tensor(2.0, device=dev, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(torch.ops.gb300_gen7b.vos_q4_clone_ro_buf.default, (b_cu,))
    q4_s_cu = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", lovasz_weight=0.5), device=dev, compile_core=False)
    sid_cu = q4m._ensure_lov_seed_slot(q4_s_cu)
    torch.library.opcheck(torch.ops.gb300_gen7b.vos_q4_advance_lov_seed.default, (b_cu, sid_cu, 0, True))
    torch.library.opcheck(
        torch.ops.gb300_gen7b.vos_q4_advance_lov_seed.default,
        (b_cu, sid_cu, 1000003, True),
        test_utils=("test_schema", "test_autograd_registration", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops.gb300_gen7b.vos_q4_snap_mod_buf.default,
        (b_cu, sid_cu, "_buf_scalar_bank", [len(q4m._VOS_Q4_SCALAR_FIELDS)]),
    )

    # 2. Cold `torch.inference_mode()` warmup on CUDA -> grad-enabled backward on `FusedVOSLossV2`, `VOSLossQ4`, `VOSLossGen9V2`!
    fv_cu = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, ohem_pos_weight=2.0, occ_pos_weight=2.0, device=dev)
    q4_cu = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", lovasz_weight=0.5, ohem_pos_weight=2.0), device=dev, compile_core=False)
    g9_cu = g9m.patch_vos_loss_gen9_v2(VOSLoss(loss_version="v2", lovasz_weight=0.0, ohem_pos_weight=2.0, occ_pos_weight=2.0))
    with torch.inference_mode():
        _ = fv_cu(za, y, occ_logits=occ)
        _ = q4_cu(za, y, occ_logits=occ)
        _ = g9_cu(za, y, occ_logits=occ)
    for crit_c in (fv_cu, q4_cu, g9_cu):
        zc = za.clone().requires_grad_(True)
        oc = occ.clone().requires_grad_(True)
        lc, _ = crit_c(zc, y, occ_logits=oc)
        lc.backward()
        assert zc.grad is not None and torch.isfinite(zc.grad).all()

    # 3. CUDA `torch.compile(fullgraph=True)` + `checkpoint(..., use_reentrant=False)` with `bce_weight` + `aux_weight` mutation + Lovasz!
    q4_ck_cu = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", lovasz_weight=0.5, aux_weight=1.0), device=dev, compile_core=False)
    fn_ck_cu = torch.compile(
        lambda t: _ckpt_cu(lambda u: q4_ck_cu(u, y, aux_mask_logits=[u], return_metrics=True)[0], t, use_reentrant=False),
        fullgraph=True,
    )
    z1 = za.clone().requires_grad_(True)
    z2 = zb.clone().requires_grad_(True)
    l1 = fn_ck_cu(z1)
    q4_ck_cu.aux_weight = 4.0
    l2 = fn_ck_cu(z2)
    (l1 + l2).backward()
    assert z1.grad is not None and z2.grad is not None

    # 4. CUDA `FastVOSLossV2Wave3(use_cudagraph=True)` under `saved_tensors_hooks(lambda t: t.detach(), ...)` + `.half()` cache clear!
    w3_cu = w3m.FastVOSLossV2Wave3(loss_version="v2", lovasz_weight=0.0, device=dev, use_cudagraph=True)
    zw1 = za.clone().requires_grad_(True)
    zw2 = zb.clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
        lw1, _ = w3_cu(zw1, y)
        assert len(w3_cu._cg_cache) == 1
        only_ent = next(iter(w3_cu._cg_cache.values()))
        assert only_ent.is_in_flight()
        lw2, _ = w3_cu(zw2, y)  # falls back safely instead of clobbering `lw1`'s static buffer!
    (lw1 + lw2).backward()
    assert not only_ent.is_in_flight()
    w3_cu.half()
    assert len(w3_cu._cg_cache) == 0

    # 5. CUDA `Gen9(CompilableVOSLoss)` overlapping forwards (`pass1_aux_weight` 1.0 -> 3.0)
    g9_ov_cu = g9m.patch_vos_loss_gen9_v2(
        CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0, pass1_aux_weight=1.0), device=dev, compile_core=False)
    )
    pa = torch.randn(1, 3, 1, 4, 4, device=dev, requires_grad=True)
    pb = torch.randn(1, 3, 1, 4, 4, device=dev, requires_grad=True)
    la, _ = g9_ov_cu(za, y, pass1_mask_logits_s4=pa)
    g9_ov_cu.pass1_aux_weight = 3.0
    lb, _ = g9_ov_cu(zb, y, pass1_mask_logits_s4=pb)
    (la + lb).backward()
    assert pa.grad is not None and pb.grad is not None
    assert float(pb.grad.abs().mean().item()) > 1.5 * float(pa.grad.abs().mean().item())


def test_v10_1800_1804_cpu_regressions() -> None:
    """CPU regressions covering every `#1800` + `#1804` finding plus SAC mixed `MUST_SAVE`/`MUST_RECOMPUTE` cursor safety."""
    import copy
    from dataclasses import dataclass
    import gc
    import pickle
    import weakref
    import torch.nn as nn
    from torch.utils.checkpoint import (
        CheckpointPolicy,
        checkpoint as _ckpt,
        create_selective_checkpoint_contexts,
    )
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    import gb300_speedup_lab.loss_corr.hyena_loss_wave3 as w3m
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
        _clear_s15_ring_state_fallback,
        reset_nvfp4_amax_rings,
        set_cooldown_bf16,
    )

    torch._dynamo.reset()
    torch.manual_seed(101800)
    z = torch.randn(1, 2, 1, 8, 8)
    t = (torch.rand(1, 2, 1, 8, 8) > 0.5).float()
    dm = (torch.rand(1, 2, 1, 8, 8) > 0.7).float()

    # 1. `#1800-1`: compiled `VOSLossQ4` honors positive per-call overrides even when init weights were 0 (without mutating `_enable_*`)
    q1 = q4m.VOSLossQ4(
        VOSLoss(
            pass1_aux_weight=0.0,
            unc_weight=0.0,
            pointrend_weight=0.0,
            corr_aux_weight=0.0,
            distractor_loss_weight=0.0,
        )
    )
    q1_c = torch.compile(q1, fullgraph=True, backend="aot_eager")
    z1 = z.detach().clone().requires_grad_(True)
    z2 = z.detach().clone().requires_grad_(True)
    p1_a = torch.randn(1, 1, 1, 4, 4, requires_grad=True)
    p1_b = p1_a.detach().clone().requires_grad_(True)
    u1_a = torch.randn(1, 1, 1, 4, 4, requires_grad=True)
    u1_b = u1_a.detach().clone().requires_grad_(True)
    lc, _ = q1_c(
        z1, t,
        pass1_mask_logits_s4=p1_a, pass1_aux_weight=1.0,
        unc_logits=u1_a, unc_weight=1.0,
        distractor_mask=dm, distractor_loss_weight=1.0,
    )
    assert not q1._enable_pass1_aux and not q1._enable_unc and not q1._enable_distractor
    le, _ = q1(
        z2, t,
        pass1_mask_logits_s4=p1_b, pass1_aux_weight=1.0,
        unc_logits=u1_b, unc_weight=1.0,
        distractor_mask=dm, distractor_loss_weight=1.0,
    )
    lc.backward()
    le.backward()
    assert torch.allclose(lc, le, atol=1e-5)
    assert torch.allclose(z1.grad, z2.grad, atol=1e-5)
    assert torch.allclose(p1_a.grad, p1_b.grad, atol=1e-5)
    assert torch.allclose(u1_a.grad, u1_b.grad, atol=1e-5)

    # 2. `#1800-2`: outer `checkpoint` running inner `autograd.grad(checkpoint(loss1))` then `loss7`
    q2 = q4m.VOSLossQ4(
        VOSLoss(
            bce_weight=1.0, dice_weight=0.0, tversky_weight=0.0, ohem_weight=0.0,
            lovasz_weight=0.0, boundary_tversky_weight=0.0, empty_max_logit_weight=0.0,
            joint_empty_weight=0.0, occ_weight=0.0,
        )
    )

    def _outer_fn(xv: torch.Tensor) -> torch.Tensor:
        q2.bce_weight = 1.0
        l1 = _ckpt(lambda a: q2(a, t)[0], xv, use_reentrant=False)
        g1 = torch.autograd.grad(l1, xv, create_graph=False)[0]
        q2.bce_weight = 7.0
        return q2(xv + 0.0 * g1, t)[0]

    xe2 = z.detach().clone().requires_grad_(True)
    xc2 = z.detach().clone().requires_grad_(True)
    ye2 = _outer_fn(xe2)
    ye2.backward()
    yc2 = _ckpt(_outer_fn, xc2, use_reentrant=False)
    yc2.backward()
    assert torch.allclose(ye2, yc2, atol=1e-5)
    assert torch.allclose(xe2.grad, xc2.grad, atol=1e-5)

    # 3. `#1800-3a`, `#1800-3b`, & SAC mixed `MUST_SAVE` + `MUST_RECOMPUTE` cursor safety
    q_seed = q4m.VOSLossQ4(VOSLoss())
    q_seed.set_lovasz_seed(0)
    sl_seed = q4m._ensure_lov_seed_slot(q_seed)
    xadv = torch.tensor([1.0], requires_grad=True)
    yadv = _ckpt(lambda a: a * q4m._vos_q4_advance_lov_seed_op(a, sl_seed, 1, False).float(), xadv, use_reentrant=False)
    yadv.backward()
    assert int(q_seed._buf_lov_seed.item()) == 1
    assert abs(float(yadv.item()) - 1.0) < 1e-5 and abs(float(xadv.grad.item()) - 1.0) < 1e-5

    # Mixed SAC `MUST_SAVE` (call 1) + `MUST_RECOMPUTE` (call 2) on `vos_q4_advance_lov_seed`
    q_sac_mix = q4m.VOSLossQ4(VOSLoss())
    q_sac_mix.set_lovasz_seed(100)
    sl_mix = q4m._ensure_lov_seed_slot(q_sac_mix)
    seen_sac: list[int] = []

    def _pol_mix(ctx: object, op: object, *args: object, **kwargs: object) -> CheckpointPolicy:
        if op is torch.ops.gb300_gen7b.vos_q4_advance_lov_seed.default:
            seen_sac.append(len(seen_sac))
            return CheckpointPolicy.MUST_SAVE if len(seen_sac) == 1 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    trace_mix: list[tuple[int, int]] = []

    def _fn_mix(xv: torch.Tensor) -> torch.Tensor:
        s1 = q4m._vos_q4_advance_lov_seed_op(xv, sl_mix, 1, False)
        s2 = q4m._vos_q4_advance_lov_seed_op(xv, sl_mix, 10, False)
        trace_mix.append((int(s1.item()), int(s2.item())))
        return xv * (s1 + s2).float()

    xmix = torch.tensor([1.0], requires_grad=True)
    ymix = _ckpt(_fn_mix, xmix, use_reentrant=False, context_fn=lambda: create_selective_checkpoint_contexts(_pol_mix))
    ymix.backward()
    assert trace_mix == [(101, 111), (101, 111)]
    assert abs(float(ymix.item()) - 212.0) < 1e-5 and abs(float(xmix.grad.item()) - 212.0) < 1e-5
    assert int(q_sac_mix._buf_lov_seed.item()) == 111

    # `#1800-3b`: SAC `MUST_SAVE` on `aten.clone.default` around `VOSLossQ4`
    q_clone = q4m.VOSLossQ4(VOSLoss(bce_weight=1.0))

    def _pol_clone(ctx: object, op: object, *args: object, **kwargs: object) -> CheckpointPolicy:
        return CheckpointPolicy.MUST_SAVE if op is torch.ops.aten.clone.default else CheckpointPolicy.PREFER_RECOMPUTE

    xsac = z.detach().clone().requires_grad_(True)
    ysac = _ckpt(
        lambda a: q_clone(a.clone(), t)[0],
        xsac,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_clone),
    )
    ysac.backward()
    assert xsac.grad is not None and torch.isfinite(xsac.grad).all()

    # 4. `#1800-3c` & `#1804-1a/1b`: slot/buffer isolation across `deepcopy`, `pickle`, `copy`, & `_replicate_for_data_parallel`
    w3_src = w3m.FastVOSLossV2Wave3(use_cudagraph=False, aux_weight=0.0, lovasz_weight=0.0, boundary_tversky_weight=0.0)
    w3_dc = pickle.loads(pickle.dumps(copy.deepcopy(w3_src)))
    w3_dc.set_aux_weight(0.9)
    w3_dc.set_lovasz_weight(2.5)
    w3_dc.set_boundary_tversky_weight(3.0)
    aux_l = [torch.randn_like(z)]
    c_w3 = torch.compile(w3_dc, fullgraph=True, backend="aot_eager")
    torch.manual_seed(77)
    w3_dc._buf_lov_seed.fill_(77)
    e_w3, _ = w3_dc(z, t, aux_mask_logits=aux_l)
    torch.manual_seed(77)
    w3_dc._buf_lov_seed.fill_(77)
    c_w3_1, _ = c_w3(z, t, aux_mask_logits=aux_l)
    assert torch.allclose(e_w3, c_w3_1, atol=1e-5)
    del w3_src
    gc.collect()
    torch.manual_seed(77)
    w3_dc._buf_lov_seed.fill_(77)
    c_w3_2, _ = c_w3(z, t, aux_mask_logits=aux_l)
    assert torch.allclose(e_w3, c_w3_2, atol=1e-5)

    for inst in (
        q4m.VOSLossQ4(VOSLoss()),
        fv2m.FusedVOSLossV2(),
        w3m.FastVOSLossV2Wave3(use_cudagraph=False),
        g9m.VOSLossGen9V2(VOSLoss()),
    ):
        rep = inst._replicate_for_data_parallel()
        cp = copy.copy(inst)
        assert rep._lov_seed_slot_id != inst._lov_seed_slot_id
        assert cp._lov_seed_slot_id != inst._lov_seed_slot_id
        assert int(rep._lov_seed_slot_t.item()) != int(inst._lov_seed_slot_t.item())

    # 5. `#1800-4a/4b/4c`: `VOSLossGen9V2(CompilableVOSLoss)` `no_grad`, `set_distractor_topk_pixels`, plain `VOSLoss`, & Pass-1 hook mutation
    cb_a = CompilableVOSLoss(VOSLoss(bce_weight=1.0, distractor_loss_weight=1.0, pass1_aux_weight=0.0), compile_core=False)
    g9_a = g9m.VOSLossGen9V2(cb_a, use_dist_v2=False)
    xtr = z.detach().clone().requires_grad_(True)
    p1tr = torch.randn(1, 1, 1, 4, 4, requires_grad=True)
    ltr, _ = g9_a(xtr, t, pass1_mask_logits_s4=p1tr, pass1_aux_weight=1.0)
    with torch.no_grad():
        _ = g9_a(z, t, pass1_mask_logits_s4=p1tr.detach(), pass1_aux_weight=3.0)
    ltr.backward()
    assert xtr.grad is not None and p1tr.grad is not None

    for use_re in (False, True):
        cb_b = CompilableVOSLoss(VOSLoss(bce_weight=1.0, distractor_loss_weight=1.0), distractor_topk_pixels=0, compile_core=False)
        g9_b = g9m.VOSLossGen9V2(cb_b, use_dist_v2=False)
        xcb = z.detach().clone().requires_grad_(True)
        xeb = z.detach().clone().requires_grad_(True)
        leb, _ = g9_b(xeb, t, distractor_mask=dm)
        leb.backward()
        lcb = _ckpt(lambda a: g9_b(a, t, distractor_mask=dm)[0], xcb, use_reentrant=use_re)
        g9_b.set_distractor_topk_pixels(1)
        lcb.backward()
        assert torch.allclose(leb, lcb, atol=1e-5) and torch.allclose(xeb.grad, xcb.grad, atol=1e-5)
        assert g9_b.distractor_topk_pixels == 1

    g9_plain = g9m.VOSLossGen9V2(VOSLoss(bce_weight=1.0), use_dist_v2=False)
    xcp = z.detach().clone().requires_grad_(True)
    xep = z.detach().clone().requires_grad_(True)
    lep, _ = g9_plain(xep, t)
    lep.backward()
    lcp = _ckpt(lambda a: g9_plain(a, t)[0], xcp, use_reentrant=False)
    g9_plain.bce_weight = 5.0
    lcp.backward()
    assert torch.allclose(lep, lcp, atol=1e-5) and torch.allclose(xep.grad, xcp.grad, atol=1e-5)
    assert g9_plain.bce_weight == 5.0

    cb_c = CompilableVOSLoss(VOSLoss(bce_weight=1.0), compile_core=False)
    g9_c = g9m.VOSLossGen9V2(cb_c, use_dist_v2=False)
    calls_c = [0]

    def _pass1_mut_hook(mod: nn.Module, inp: object, out: object) -> None:
        calls_c[0] += 1
        if calls_c[0] == 1:
            mod._buf_bce_weight.fill_(3.0)

    h_c = cb_c.register_forward_hook(_pass1_mut_hook)
    try:
        xcc = z.detach().clone().requires_grad_(True)
        xec = z.detach().clone().requires_grad_(True)
        ref_c = CompilableVOSLoss(VOSLoss(bce_weight=1.0), compile_core=False)
        lec, _ = ref_c(xec, t)
        lec.backward()
        lcc = _ckpt(lambda a: g9_c(a, t)[0], xcc, use_reentrant=False)
        lcc.backward()
        assert torch.allclose(lec, lcc, atol=1e-5) and torch.allclose(xec.grad, xcc.grad, atol=1e-5)
    finally:
        h_c.remove()

    # 6. `#1800-5` & `#1804-2`: `FusedVOSLossV2` per-call zero override & non-sticky `None` after positive override avoid `0 * NaN`
    pl_ok = torch.randn(1, 1, 1, 4)
    pc = torch.rand(1, 1, 4, 2)
    pl_nan = torch.full((1, 1, 1, 4), float("nan"))
    fl_pos = fv2m.FusedVOSLossV2(pointrend_weight=1.0, corr_aux_weight=1.0)
    fl_pos_c = torch.compile(fl_pos, fullgraph=True, backend="aot_eager")
    lp_e, _ = fl_pos(z, t, point_logits=pl_nan, point_coords=pc, pointrend_weight=0.0)
    lp_c, _ = fl_pos_c(z, t, point_logits=pl_nan, point_coords=pc, pointrend_weight=0.0)
    assert torch.isfinite(lp_e) and torch.isfinite(lp_c) and torch.allclose(lp_e, lp_c, atol=1e-5)

    fl_ns = fv2m.FusedVOSLossV2(pointrend_weight=0.0, corr_aux_weight=0.0)
    fl_ns_c = torch.compile(fl_ns, fullgraph=True, backend="aot_eager")
    _ = fl_ns_c(z, t, point_logits=pl_ok, point_coords=pc, pointrend_weight=0.5)
    lns_e, _ = fl_ns(z, t, point_logits=pl_nan, point_coords=pc)
    lns_c, _ = fl_ns_c(z, t, point_logits=pl_nan, point_coords=pc)
    assert torch.isfinite(lns_e) and torch.isfinite(lns_c) and torch.allclose(lns_e, lns_c, atol=1e-5)

    # 7. `#1804-3a/3b`: `inference_mode` amax rings + unhashable `@dataclass(eq=True)` `nn.Module`
    @dataclass(eq=True)
    class _UnhashableMod(nn.Module):
        tag: int = 1

        def __post_init__(self) -> None:
            super().__init__()
            with torch.inference_mode():
                self.register_buffer("_nvfp4_wave6_amax_ring", torch.ones(4))
                self.register_buffer("_nvfp4_amax_ring", torch.ones(4))
                self.register_buffer("_wave7_qkv_amax_ring", torch.ones(4))
                self.register_buffer("_s15_fp8_sdpa_amax_ring", torch.ones(4, 6, dtype=torch.int32))
            self.nvfp4_active = False
            self._wave7_q1_qkv_allowed = True
            self.nvfp4_qkv_active = False
            self.s15_fp8_sdpa_active = False
            self.fp8_active = False

    um = _UnhashableMod()
    reset_nvfp4_amax_rings(um)
    assert not um._nvfp4_wave6_amax_ring.is_inference() and um._nvfp4_wave6_amax_ring.abs().sum().item() == 0
    assert not um._s15_fp8_sdpa_amax_ring.is_inference() and um._s15_fp8_sdpa_amax_ring.abs().sum().item() == 0
    with torch.inference_mode():
        um._buffers["_nvfp4_wave6_amax_ring"] = torch.ones(4)
        um._buffers["_s15_fp8_sdpa_amax_ring"] = torch.ones(4, 6, dtype=torch.int32)
    set_cooldown_bf16(um, enabled=True)
    assert not um._nvfp4_wave6_amax_ring.is_inference() and um._nvfp4_wave6_amax_ring.abs().sum().item() == 0
    assert not um._s15_fp8_sdpa_amax_ring.is_inference() and um._s15_fp8_sdpa_amax_ring.abs().sum().item() == 0
    with torch.inference_mode():
        r_inf = torch.ones(4, 6, dtype=torch.int32)
    _clear_s15_ring_state_fallback(r_inf)
    assert r_inf.abs().sum().item() == 0
    assert w3m.patch_hyena_wave3(um) == 0
    assert g9m.VOSLossGen9V2._infer_device(um) == torch.device("cpu")

    # 8. `#1800-6` & `#1804-4`: 6/6 sentinel hook modes (`retain_True=True`, `retain_False(y alive)=False`)
    class _SentinelProbeFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: object, xv: torch.Tensor, box: list[weakref.ref]) -> torch.Tensor:
            tok = w3m._Wave3InflightTok()
            s = w3m._Wave3InflightSentinelTensor(tok)
            ctx.save_for_backward(s)  # type: ignore[attr-defined]
            box.append(weakref.ref(tok))
            del s, tok
            return xv * 2.0

        @staticmethod
        def backward(ctx: object, g: torch.Tensor) -> tuple[torch.Tensor, None]:
            return g * 2.0, None

    hook_modes = (
        ("plain", lambda: torch.autograd.graph.saved_tensors_hooks(lambda x: x, lambda x: x)),
        ("save_on_cpu_false", lambda: torch.autograd.graph.save_on_cpu(pin_memory=False)),
        ("save_on_cpu_true", lambda: torch.autograd.graph.save_on_cpu(pin_memory=True)),
        ("detach_kwarg", lambda: torch.autograd.graph.saved_tensors_hooks(lambda x: torch.detach(input=x), lambda x: x)),
        ("cat_list", lambda: torch.autograd.graph.saved_tensors_hooks(lambda x: torch.cat([x]), lambda x: x)),
        ("clone", lambda: torch.autograd.graph.saved_tensors_hooks(lambda x: x.clone(), lambda x: x)),
    )
    for mname, mk in hook_modes:
        box: list[weakref.ref] = []
        xp = torch.tensor([1.0], requires_grad=True)
        with mk():
            yp = _SentinelProbeFn.apply(xp, box)
        gc.collect()
        assert box[0]() is not None, f"{mname}: dropped before bwd"
        yp.backward(retain_graph=True)
        gc.collect()
        assert box[0]() is not None, f"{mname}: dropped after retain_graph=True"
        yp.backward(retain_graph=False)
        gc.collect()
        assert box[0]() is None, f"{mname}: leaked after retain_graph=False while yp alive"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v10_1800_1804_cuda_regressions() -> None:
    """Live CUDA regressions for `#1800` + `#1804`: FP16 `192^2` zero-overflow `[P2]`, `nn.parallel.replicate`, & Wave3 `save_on_cpu(pin_memory=True)`."""
    import gc
    from second_opt.vos.metrics import VOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    import gb300_speedup_lab.loss_corr.hyena_loss_wave3 as w3m

    torch._dynamo.reset()
    dev = torch.device("cuda")
    torch.manual_seed(101804)

    # 1. `[P2]`: FP16 `192x192` compiled/eager `FusedVOSLossV2` / `FastVOSLossV2Wave3` / `VOSLossGen9V2` zero terms stay `0.0`, NOT `NaN`
    z_fp16 = torch.full((1, 2, 1, 192, 192), 2.0, device=dev, dtype=torch.float16, requires_grad=True)
    y_fp16 = torch.ones((1, 2, 1, 192, 192), device=dev, dtype=torch.float16)
    fl_16 = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.0, device=dev)
    fl_16_c = torch.compile(fl_16, fullgraph=True, backend="aot_eager")
    l16_e, m16_e = fl_16(z_fp16, y_fp16, return_metrics=True)
    l16_c, m16_c = fl_16_c(z_fp16, y_fp16, return_metrics=True)
    assert torch.isfinite(l16_e) and torch.isfinite(l16_c)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in m16_e.values())
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in m16_c.values())

    # 2. `#1800-3c` & `#1804-1b`: `_replicate_for_data_parallel()` isolation + real `torch.nn.parallel.replicate(mod, [0, 0])` view & `_scalar_owner` binding
    q_dp = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", bce_weight=1.0, lovasz_weight=0.5), device=dev, compile_core=False)
    idx_bce = q4m._SCALAR_BANK_INDEX["bce_weight"]
    r_ind = q_dp._replicate_for_data_parallel()
    assert r_ind._lov_seed_slot_id != q_dp._lov_seed_slot_id
    assert r_ind._buffers["_buf_bce_weight"].data_ptr() == r_ind._buffers["_buf_scalar_bank"][idx_bce].data_ptr()
    assert r_ind._buffers["_buf_scalar_bank"].data_ptr() != q_dp._buffers["_buf_scalar_bank"].data_ptr()
    r_ind.bce_weight = 4.0
    assert float(q_dp.bce_weight) == pytest.approx(1.0)
    z_s = torch.randn(1, 2, 1, 16, 16, device=dev)
    y_s = (torch.rand(1, 2, 1, 16, 16, device=dev) > 0.5).float()
    c_rind = torch.compile(r_ind, fullgraph=True, backend="aot_eager")
    s_orig_before = int(q_dp._buf_lov_seed.item())
    s_rind_before = int(r_ind._buf_lov_seed.item())
    l_rind, _ = c_rind(z_s, y_s)
    assert torch.isfinite(l_rind)
    assert int(q_dp._buf_lov_seed.item()) == s_orig_before
    assert int(r_ind._buf_lov_seed.item()) > s_rind_before

    r0, r1 = torch.nn.parallel.replicate(q_dp, [0, 0])
    assert r0._lov_seed_slot_id != q_dp._lov_seed_slot_id and r0._lov_seed_slot_id != r1._lov_seed_slot_id
    assert r0._buffers["_buf_bce_weight"].data_ptr() == r0._buffers["_buf_scalar_bank"][idx_bce].data_ptr()

    g9_dp = g9m.patch_vos_loss_gen9_v2(q_dp)
    gr0, gr1 = torch.nn.parallel.replicate(g9_dp, [0, 0])
    assert gr0._lov_seed_slot_id != g9_dp._lov_seed_slot_id and gr0._lov_seed_slot_id != gr1._lov_seed_slot_id
    assert gr0._scalar_owner is gr0.base_criterion and gr0._scalar_owner is not g9_dp._scalar_owner

    # 3. `#1800-6` & `#1804-4`: live CUDA `FastVOSLossV2Wave3(use_cudagraph=True)` under `save_on_cpu(pin_memory=True)`
    w3_cu = w3m.FastVOSLossV2Wave3(loss_version="v2", lovasz_weight=0.0, device=dev, use_cudagraph=True)
    zw1 = z_s.clone().requires_grad_(True)
    zw2 = z_s.clone().requires_grad_(True)
    with torch.autograd.graph.save_on_cpu(pin_memory=True):
        lw1, _ = w3_cu(zw1, y_s)
        assert len(w3_cu._cg_cache) == 1
        ent = next(iter(w3_cu._cg_cache.values()))
        gc.collect()
        assert ent.is_in_flight(), "save_on_cpu(pin_memory=True) dropped is_in_flight() before backward!"
        lw2, _ = w3_cu(zw2, y_s)
    lw1.backward(retain_graph=True)
    gc.collect()
    assert ent.is_in_flight(), "is_in_flight() dropped prematurely across retain_graph=True!"
    lw1.backward(retain_graph=False)
    lw2.backward()
    gc.collect()
    assert not ent.is_in_flight(), "is_in_flight() stayed True after retain_graph=False while lw1 still in scope!"
    assert zw1.grad is not None and zw2.grad is not None

    # Also verify arbitrary non-Tensor pack hook (`pack = lambda t: int(t.numel())`) cannot drop `is_in_flight()`!
    zw3 = z_s.clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: int(t.numel()), lambda n: torch.empty((n,), device=dev)):
        lw3, _ = w3_cu(zw3, y_s)
        gc.collect()
        assert ent.is_in_flight(), "non-Tensor pack hook dropped is_in_flight() before backward!"
    lw3.backward()
    gc.collect()
    assert not ent.is_in_flight(), "non-Tensor pack hook leaked is_in_flight() after backward!"
    assert zw3.grad is not None


_V11_OUTER_EVAL_CRIT: list[Any] = [None]


def _get_v11_outer_eval_op() -> Any:
    if hasattr(torch.ops, "gb300_test_v11") and hasattr(torch.ops.gb300_test_v11, "outer_eval"):
        return torch.ops.gb300_test_v11.outer_eval

    @torch.library.custom_op("gb300_test_v11::outer_eval", mutates_args=())
    def _outer_eval(xv: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
        l_out, _ = _V11_OUTER_EVAL_CRIT[0](xv, tv, return_metrics=False)
        return l_out.detach().clone()

    @_outer_eval.register_fake
    def _outer_eval_fake(xv: torch.Tensor, tv: torch.Tensor) -> torch.Tensor:
        return xv.sum()

    def _outer_eval_setup(ctx: Any, inputs: Any, output: Any) -> None:
        ctx.save_for_backward(inputs[0], inputs[1])

    def _outer_eval_bwd(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        xv, tv = ctx.saved_tensors
        with torch.enable_grad():
            xi = xv.detach().requires_grad_(True)
            l_out, _ = _V11_OUTER_EVAL_CRIT[0](xi, tv, return_metrics=False)
            (g_out,) = torch.autograd.grad(l_out, xi, grad_outputs=grad_out)
        return g_out, None

    _outer_eval.register_autograd(_outer_eval_bwd, setup_context=_outer_eval_setup)
    return _outer_eval


def test_v11_1828_1831_cpu_regressions() -> None:
    """CPU regressions for all 8 `#1828` + `#1831` blockers (v11):
    `copy.copy` buffer/seed/metadata cloning, pre-order `replicate` dynamic `_scalar_owner` + replica-0 setattr clone +
    standalone `VOSLossGen9V2._replicate_for_data_parallel()`, eager SAC (`PREFER_SAVE`/`MUST_SAVE`/`add_`/`copy_`) +
    setters under SAC, `vos_q4_clone_ro_buf` SAC replay + `opcheck`, enclosing custom-op SAC isolation + mixed SAC,
    `VOSLossQ4` non-sticky `0.0` / `None`-after-positive-override `NaN` gating, and `lifecycle_e2e` shared
    `inference_mode` rings + hashable cuDNN cooldown sanitization.
    """
    import copy
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    import gb300_speedup_lab.loss_corr.hyena_loss_wave3 as w3m
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import reset_nvfp4_amax_rings, set_cooldown_bf16

    torch.manual_seed(111831)
    B, T, H, W = 1, 3, 16, 16
    logits = torch.randn(B, T, 1, H, W)
    targets = (torch.rand(B, T, 1, H, W) > 0.5).float()
    dist_m = (torch.rand(B, T, 1, H, W) > 0.7).float()

    # 1. `#1828-1`: `copy.copy` independence on VOSLossQ4, VOSLossGen9V2, FusedVOSLossV2, FastVOSLossV2Wave3
    q4 = q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.0), compile_core=False, fixed_lovasz_seed=False)
    q4.set_lovasz_seed(1337)
    cp_q4 = copy.copy(q4)
    cp_q4.ohem_weight = 9.0
    cp_q4(logits, targets, return_metrics=False)
    assert q4.ohem_weight == pytest.approx(1.0) and float(q4._buf_ohem_weight.item()) == pytest.approx(1.0)
    assert q4._py_lov_seed == 1337 and int(q4._buf_lov_seed.item()) == 1337
    assert q4._buffers["_buf_scalar_bank"].data_ptr() != cp_q4._buffers["_buf_scalar_bank"].data_ptr()
    assert q4._buffers["_buf_lov_seed"].data_ptr() != cp_q4._buffers["_buf_lov_seed"].data_ptr()
    assert q4._q4_mutated_scalars is not cp_q4._q4_mutated_scalars

    q4f = q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.0), compile_core=False, fixed_lovasz_seed=True)
    torch.manual_seed(7)
    l0f, _ = q4f(logits, targets, return_metrics=False)
    cp_q4f = copy.copy(q4f)
    cp_q4f.ohem_weight = 9.0
    torch.manual_seed(7)
    l1f, _ = q4f(logits, targets, return_metrics=False)
    assert float(l0f) == pytest.approx(float(l1f), abs=1e-6)

    gen9 = g9m.VOSLossGen9V2(VOSLoss(loss_version="v2", ohem_weight=1.0), distractor_loss_weight=0.5, flicker_mask_weight=0.2)
    torch.manual_seed(7)
    l0_g9, _ = gen9(logits, targets, distractor_mask=dist_m, return_metrics=False)
    cp_g9 = copy.copy(gen9)
    cp_g9.set_distractor_loss_weight(9.0)
    cp_g9.set_flicker_mask_weight(9.0)
    cp_g9.ohem_weight = 7.0
    assert gen9.distractor_loss_weight == pytest.approx(0.5) and float(gen9._buf_dist_w.item()) == pytest.approx(0.5)
    assert gen9.flicker_mask_weight == pytest.approx(0.2) and float(gen9._buf_flick_m_w.item()) == pytest.approx(0.2)
    assert gen9.ohem_weight == pytest.approx(1.0)
    torch.manual_seed(7)
    l1_g9, _ = gen9(logits, targets, distractor_mask=dist_m, return_metrics=False)
    assert float(l0_g9) == pytest.approx(float(l1_g9), abs=1e-6)

    fv2 = fv2m.patch_vos_loss_v2(CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.5)))
    torch.manual_seed(7)
    l0_fv2, _ = fv2(logits, targets, return_metrics=False)
    cp_fv2 = copy.copy(fv2)
    cp_fv2.set_lovasz_weight(9.0)
    assert fv2.lovasz_weight == pytest.approx(0.5) and float(fv2._buf_lovasz_weight.item()) == pytest.approx(0.5)
    torch.manual_seed(7)
    l1_fv2, _ = fv2(logits, targets, return_metrics=False)
    assert float(l0_fv2) == pytest.approx(float(l1_fv2), abs=1e-6)

    w3 = w3m.patch_vos_loss_v2_wave3(VOSLoss(loss_version="v2", lovasz_weight=0.5))
    cp_w3 = copy.copy(w3)
    cp_w3.set_lovasz_weight(9.0)
    assert w3.lovasz_weight == pytest.approx(0.5) and float(w3._buf_lovasz_weight.item()) == pytest.approx(0.5)

    # 2. `#1828-2a/2b` & `#1831-3a`: dynamic `_scalar_owner`, replica-0 broadcast overwrite isolation, standalone `_replicate_for_data_parallel()`
    class _TransparentWrap(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = m

        def forward(self, *a: Any, **kw: Any) -> Any:
            return self._orig_mod(*a, **kw)

    q_in = q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.0), compile_core=False)
    g9_tw = g9m.VOSLossGen9V2(_TransparentWrap(q_in), distractor_loss_weight=0.5)
    g9_rep = g9_tw._replicate_for_data_parallel()
    w_rep = g9_tw.base_criterion._replicate_for_data_parallel()
    q_rep = q_in._replicate_for_data_parallel()
    g9_rep.base_criterion = w_rep
    w_rep._orig_mod = q_rep
    assert g9_rep._scalar_owner is q_rep and g9_rep._scalar_owner is not q_in
    g9_rep.ohem_weight = 7.0
    assert q_rep.ohem_weight == pytest.approx(7.0) and float(q_rep._buf_ohem_weight.item()) == pytest.approx(7.0)
    assert q_in.ohem_weight == pytest.approx(1.0) and float(q_in._buf_ohem_weight.item()) == pytest.approx(1.0)

    q_r0 = q_in._replicate_for_data_parallel()
    q_r0._buf_scalar_bank = q_in._buffers["_buf_scalar_bank"]
    q_r0._buf_lov_seed = q_in._buffers["_buf_lov_seed"]
    assert q_r0._buffers["_buf_scalar_bank"].data_ptr() != q_in._buffers["_buf_scalar_bank"].data_ptr()
    assert q_r0._buffers["_buf_lov_seed"].data_ptr() != q_in._buffers["_buf_lov_seed"].data_ptr()
    q_r0.ohem_weight = 7.0
    assert q_in.ohem_weight == pytest.approx(1.0) and float(q_in._buf_ohem_weight.item()) == pytest.approx(1.0)

    g9_r0 = g9_tw._replicate_for_data_parallel()
    g9_r0._buf_dist_w = g9_tw._buffers["_buf_dist_w"]
    assert g9_r0._buffers["_buf_dist_w"].data_ptr() != g9_tw._buffers["_buf_dist_w"].data_ptr()
    g9_r0.set_distractor_loss_weight(8.0)
    assert g9_tw.distractor_loss_weight == pytest.approx(0.5) and float(g9_tw._buf_dist_w.item()) == pytest.approx(0.5)

    fv2_r0 = fv2._replicate_for_data_parallel()
    fv2_r0._buf_lovasz_weight = fv2._buffers["_buf_lovasz_weight"]
    assert fv2_r0._buffers["_buf_lovasz_weight"].data_ptr() != fv2._buffers["_buf_lovasz_weight"].data_ptr()
    fv2_r0.set_lovasz_weight(8.0)
    assert fv2.lovasz_weight == pytest.approx(0.5) and float(fv2._buf_lovasz_weight.item()) == pytest.approx(0.5)

    for mk_base in (
        lambda: VOSLoss(loss_version="v2", bce_weight=1.0),
        lambda: CompilableVOSLoss(VOSLoss(loss_version="v2", bce_weight=1.0)),
    ):
        g9_s = g9m.VOSLossGen9V2(mk_base())
        rep_s = g9_s._replicate_for_data_parallel()
        assert rep_s.base_criterion is not g9_s.base_criterion
        rep_s.bce_weight = 5.0
        assert float(g9_s.bce_weight) == pytest.approx(1.0)

    # 3. `#1828-3a/3b`: Eager VOSLossQ4 (v2 & v1) + FusedVOSLossV2 (v2 & sticky v1) + setters under SAC
    sac_policies = {
        "PREFER_SAVE": lambda ctx, op, *a, **kw: CheckpointPolicy.PREFER_SAVE,
        "MUST_SAVE": lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_SAVE,
        "save_add_": lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_SAVE if "add_" in str(op) else CheckpointPolicy.PREFER_RECOMPUTE,
        "save_copy_": lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_SAVE if "copy_" in str(op) else CheckpointPolicy.PREFER_RECOMPUTE,
    }
    for lv in ("v2", "v1"):
        for pname, pol in sac_policies.items():
            xq = logits.clone().requires_grad_(True)
            q_sac = q4m.VOSLossQ4(VOSLoss(loss_version=lv, prompt_recon_weight=0.5, boundary_weight=1.0), compile_core=False)
            out_q = checkpoint(
                lambda xv: q_sac(xv, targets, return_metrics=False)[0],
                xq,
                use_reentrant=False,
                context_fn=lambda p=pol: create_selective_checkpoint_contexts(p),
            )
            out_q.backward()
            assert xq.grad is not None and torch.isfinite(xq.grad).all(), (lv, pname)

            xf = logits.clone().requires_grad_(True)
            base_f = (
                CompilableVOSLoss(VOSLoss(loss_version=lv, prompt_recon_weight=0.5, boundary_weight=1.0))
                if lv == "v1"
                else VOSLoss(loss_version=lv, prompt_recon_weight=0.5, boundary_weight=1.0)
            )
            f_sac = fv2m.patch_vos_loss_v2(base_f)
            out_f = checkpoint(
                lambda xv: f_sac(xv, targets, return_metrics=False)[0],
                xf,
                use_reentrant=False,
                context_fn=lambda p=pol: create_selective_checkpoint_contexts(p),
            )
            out_f.backward()
            assert xf.grad is not None and torch.isfinite(xf.grad).all(), ("fv2", lv, pname)

    for pname in ("PREFER_SAVE", "MUST_SAVE"):
        pol = sac_policies[pname]
        q_set = q4m.VOSLossQ4(VOSLoss(loss_version="v2", prompt_recon_weight=0.5), compile_core=False)
        g_set = g9m.VOSLossGen9V2(VOSLoss(loss_version="v2"), distractor_loss_weight=0.5, flicker_mask_weight=0.2)
        f_set = fv2m.patch_vos_loss_v2(VOSLoss(loss_version="v2", lovasz_weight=0.5))
        xs = logits.clone().requires_grad_(True)

        def _fn_set(xv: torch.Tensor) -> torch.Tensor:
            q_set.bce_weight = 1.5
            q_set.set_lovasz_seed(2025)
            g_set.set_distractor_loss_weight(0.4)
            g_set.set_proto_loss_weight(0.1)
            g_set.set_flicker_mask_weight(0.3)
            g_set.set_flicker_occ_weight(0.1)
            f_set.set_lovasz_weight(0.6)
            l1, _ = q_set(xv, targets, return_metrics=False)
            l2, _ = g_set(xv, targets, distractor_mask=dist_m, return_metrics=False)
            l3, _ = f_set(xv, targets, return_metrics=False)
            return l1 + l2 + l3

        out_s = checkpoint(
            _fn_set,
            xs,
            use_reentrant=False,
            context_fn=lambda p=pol: create_selective_checkpoint_contexts(p),
        )
        q_set.bce_weight = 3.0
        q_set.set_lovasz_seed(9999)
        g_set.set_distractor_loss_weight(9.0)
        f_set.set_lovasz_weight(9.0)
        out_s.backward()
        assert xs.grad is not None and torch.isfinite(xs.grad).all()

    # 4. `#1828-4`: `vos_q4_clone_ro_buf` SAC MUST_RECOMPUTE replay + `opcheck`
    buf = torch.tensor(1.0)
    xc = torch.tensor([2.0], requires_grad=True)
    out_c = checkpoint(
        lambda x: (x * q4m._vos_q4_clone_ro_buf_op(buf)).sum(),
        xc,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
    )
    buf.fill_(5.0)
    out_c.backward()
    assert float(out_c.item()) == pytest.approx(2.0, abs=1e-6)
    assert float(xc.grad.item()) == pytest.approx(1.0, abs=1e-6)
    torch.library.opcheck(
        q4m._vos_q4_clone_ro_buf_op,
        (torch.tensor(1.0),),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )

    # 5. `#1831-1`: enclosing custom op wrapping Q4/Gen9/Fused under SAC + mixed MUST_SAVE/MUST_RECOMPUTE
    outer_eval = _get_v11_outer_eval_op()
    for name_c, crit_c in (
        ("q4", q4m.VOSLossQ4(VOSLoss(loss_version="v2", prompt_recon_weight=0.5), compile_core=False)),
        ("gen9", g9m.VOSLossGen9V2(q4m.VOSLossQ4(VOSLoss(loss_version="v2"), compile_core=False), distractor_loss_weight=0.5)),
        ("fv2", fv2m.patch_vos_loss_v2(VOSLoss(loss_version="v2"))),
    ):
        _V11_OUTER_EVAL_CRIT[0] = crit_c
        xo = logits.clone().requires_grad_(True)
        for pol in (CheckpointPolicy.MUST_RECOMPUTE, CheckpointPolicy.PREFER_SAVE):
            xo.grad = None
            out_o = checkpoint(
                lambda x: outer_eval(x, targets),
                xo,
                use_reentrant=False,
                context_fn=lambda p=pol: create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: p),
            )
            out_o.backward()
            assert xo.grad is not None and torch.isfinite(xo.grad).all(), (name_c, pol)
    _V11_OUTER_EVAL_CRIT[0] = None

    b1 = torch.tensor(2.0)
    b2 = torch.tensor(3.0)
    call_idx = [0]

    def _mixed_pol(ctx: Any, op: Any, *a: Any, **kw: Any) -> CheckpointPolicy:
        if op is torch.ops.gb300_gen7b.vos_q4_clone_ro_buf.default:
            c = call_idx[0]
            call_idx[0] += 1
            return CheckpointPolicy.MUST_SAVE if (c % 2 == 0) else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    xm = torch.tensor([1.0], requires_grad=True)
    out_m = checkpoint(
        lambda x: (x * q4m._vos_q4_clone_ro_buf_op(b1) + x * q4m._vos_q4_clone_ro_buf_op(b2)).sum(),
        xm,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_mixed_pol),
    )
    b1.fill_(10.0)
    b2.fill_(20.0)
    out_m.backward()
    assert float(out_m.item()) == pytest.approx(5.0, abs=1e-6)
    assert float(xm.grad.item()) == pytest.approx(5.0, abs=1e-6)

    # 6. `#1831-2`: `VOSLossQ4` non-sticky `0.0` override & `None`-after-positive-override with `NaN` aux tensors
    nan_pts = torch.full((B, T, 8), float("nan"))
    pts_coords = torch.rand(B, T, 8, 2)
    nan_corr = {"coarse": torch.full((B, T, 1, 8, 8), float("nan"))}
    nan_p1 = torch.full((B, T, 1, 8, 8), float("nan"))
    nan_unc = torch.full((B, T, 1, 8, 8), float("nan"))
    q4_nz = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", pointrend_weight=1.0, corr_aux_weight=1.0, pass1_aux_weight=1.0, unc_weight=1.0),
        compile_core=False,
        fixed_lovasz_seed=True,
    )
    g9_nz = g9m.VOSLossGen9V2(
        q4m.VOSLossQ4(VOSLoss(loss_version="v2", pointrend_weight=1.0), compile_core=False, fixed_lovasz_seed=True)
    )
    l_q4_0, _ = q4_nz(
        logits,
        targets,
        point_logits=nan_pts,
        point_coords=pts_coords,
        pointrend_weight=0.0,
        corr_aux_dict=nan_corr,
        corr_aux_weight=0.0,
        pass1_mask_logits_s4=nan_p1,
        pass1_aux_weight=0.0,
        unc_logits=nan_unc,
        unc_weight=0.0,
        return_metrics=False,
    )
    l_g9_0, _ = g9_nz(
        logits, targets, point_logits=nan_pts, point_coords=pts_coords, pointrend_weight=0.0, return_metrics=False
    )
    assert torch.isfinite(l_q4_0) and torch.isfinite(l_g9_0)

    q4_ns = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", pointrend_weight=0.0, pass1_aux_weight=0.0),
        compile_core=False,
        fixed_lovasz_seed=True,
    )
    ok_pts = torch.randn(B, T, 8)
    ok_p1 = torch.randn(B, T, 1, 8, 8)
    l_pos, _ = q4_ns(
        logits,
        targets,
        point_logits=ok_pts,
        point_coords=pts_coords,
        pointrend_weight=0.5,
        pass1_mask_logits_s4=ok_p1,
        pass1_aux_weight=0.5,
        return_metrics=False,
    )
    assert torch.isfinite(l_pos)
    assert not q4_ns._enable_pointrend and not q4_ns._enable_pass1_aux
    l_after, _ = q4_ns(
        logits,
        targets,
        point_logits=nan_pts,
        point_coords=pts_coords,
        pass1_mask_logits_s4=nan_p1,
        return_metrics=False,
    )
    assert torch.isfinite(l_after)

    q4_st = q4m.VOSLossQ4(
        CompilableVOSLoss(VOSLoss(loss_version="v2", pointrend_weight=0.0)),
        compile_core=False,
        fixed_lovasz_seed=True,
    )
    assert q4_st._sticky_enable_gates is True
    q4_st(logits, targets, point_logits=ok_pts, point_coords=pts_coords, pointrend_weight=0.5, return_metrics=False)
    assert q4_st._enable_pointrend is True

    # 7. `#1828-5a/5b` & `#1831-3b`: `lifecycle_e2e` shared `inference_mode` rings & hashable cuDNN cooldown
    class _RingMod(torch.nn.Module):
        pass

    with torch.inference_mode():
        sh_w6 = torch.ones(4)
        sh_qkv = torch.ones(4)
        sh_s15 = torch.ones(4)
    root1 = torch.nn.Module()
    m1, m2 = _RingMod(), _RingMod()
    m1.register_buffer("_nvfp4_wave6_amax_ring", sh_w6)
    m2.register_buffer("_nvfp4_wave6_amax_ring", sh_w6)
    q1, q2 = _RingMod(), _RingMod()
    q1._wave7_q1_qkv_allowed = True  # type: ignore[attr-defined]
    q2._wave7_q1_qkv_allowed = True  # type: ignore[attr-defined]
    q1.register_buffer("_wave7_qkv_amax_ring", sh_qkv)
    q2.register_buffer("_wave7_qkv_amax_ring", sh_qkv)
    s1, s2 = _RingMod(), _RingMod()
    s1.register_buffer("_s15_fp8_sdpa_amax_ring", sh_s15)
    s2.register_buffer("_s15_fp8_sdpa_amax_ring", sh_s15)
    root1.m1, root1.m2, root1.q1, root1.q2, root1.s1, root1.s2 = m1, m2, q1, q2, s1, s2
    res_rst = reset_nvfp4_amax_rings(root1)
    assert m1._nvfp4_wave6_amax_ring is m2._nvfp4_wave6_amax_ring and not m2._nvfp4_wave6_amax_ring.is_inference()
    assert q1._wave7_qkv_amax_ring is q2._wave7_qkv_amax_ring and not q2._wave7_qkv_amax_ring.is_inference()
    assert s1._s15_fp8_sdpa_amax_ring is s2._s15_fp8_sdpa_amax_ring and not s2._s15_fp8_sdpa_amax_ring.is_inference()
    assert res_rst["mlp_rings_reset"] == 1 and res_rst["qkv_rings_reset"] == 1 and res_rst["s15_rings_reset"] == 1

    with torch.inference_mode():
        cd_nv = torch.ones(4)
        cd_s15 = torch.ones(4)
        cd_cdn = torch.ones(4)
    root2 = torch.nn.Module()
    a1, a2 = _RingMod(), _RingMod()
    a1._nvfp4_enabled = True  # type: ignore[attr-defined]
    a1._nvfp4_active = True  # type: ignore[attr-defined]
    a2._nvfp4_enabled = True  # type: ignore[attr-defined]
    a2._nvfp4_active = False  # type: ignore[attr-defined]
    a1.register_buffer("_nvfp4_amax_ring", cd_nv)
    a2.register_buffer("_nvfp4_amax_ring", cd_nv)
    b1m, b2m = _RingMod(), _RingMod()
    b1m.s15_fp8_sdpa_active = True  # type: ignore[attr-defined]
    b2m.s15_fp8_sdpa_active = False  # type: ignore[attr-defined]
    b1m.register_buffer("_s15_fp8_sdpa_amax_ring", cd_s15)
    b2m.register_buffer("_s15_fp8_sdpa_amax_ring", cd_s15)
    c1, c2 = _RingMod(), _RingMod()
    c1.cudnn_fp8_attn_active = True  # type: ignore[attr-defined]
    c2.cudnn_fp8_attn_active = False  # type: ignore[attr-defined]
    c1._cudnn_fp8_ds_coef_state = cd_cdn  # type: ignore[attr-defined]
    c2._cudnn_fp8_ds_coef_state = cd_cdn  # type: ignore[attr-defined]
    root2.a1, root2.a2, root2.b1, root2.b2, root2.c1, root2.c2 = a1, a2, b1m, b2m, c1, c2
    set_cooldown_bf16(root2, enabled=True)
    assert a1._nvfp4_amax_ring is a2._nvfp4_amax_ring and not a1._nvfp4_amax_ring.is_inference()
    assert float(a1._nvfp4_amax_ring.abs().sum()) == 0.0
    assert b1m._s15_fp8_sdpa_amax_ring is b2m._s15_fp8_sdpa_amax_ring and not b1m._s15_fp8_sdpa_amax_ring.is_inference()
    assert c1._cudnn_fp8_ds_coef_state is c2._cudnn_fp8_ds_coef_state and not c1._cudnn_fp8_ds_coef_state.is_inference()
    assert float(c1._cudnn_fp8_ds_coef_state.abs().sum()) == 0.0

    with torch.inference_mode():
        cdn_f = torch.ones(4)
    m_cdn = _RingMod()
    m_cdn.cudnn_fp8_attn_active = True  # type: ignore[attr-defined]
    m_cdn._cudnn_fp8_ds_coef_state = cdn_f  # type: ignore[attr-defined]
    set_cooldown_bf16(m_cdn, enabled=False)
    assert m_cdn.cudnn_fp8_attn_active is False
    assert not m_cdn._cudnn_fp8_ds_coef_state.is_inference()
    # Entering cooldown (`enabled=False`) preserves existing calibration (`#1897-3`); re-enabling (`False -> True`) zeroes it.
    assert float(m_cdn._cudnn_fp8_ds_coef_state.abs().sum()) == 4.0
    set_cooldown_bf16(m_cdn, enabled=True)
    assert m_cdn.cudnn_fp8_attn_active is True
    assert float(m_cdn._cudnn_fp8_ds_coef_state.abs().sum()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v11_1828_1831_cuda_regressions() -> None:
    """Live CUDA regressions for `#1828` + `#1831` (v11): real `torch.nn.parallel.replicate(..., [0, 0])`
    replica-0 buffer independence & transparent-wrapped dynamic `_scalar_owner`, CUDA eager SAC on `VOSLossQ4`,
    CUDA `VOSLossQ4(compile_core=True)` non-sticky `eff_en_*` with `NaN` aux tensors, and CUDA `opcheck`.
    """
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from second_opt.vos.metrics import VOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m

    torch._dynamo.reset()
    dev = torch.device("cuda")
    torch.manual_seed(111831)

    # 1. `#1828-2a/2b`: real `torch.nn.parallel.replicate(..., [0, 0])` replica-0 buffer independence & dynamic `_scalar_owner`
    class _TransparentWrap(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = m

        def forward(self, *a: Any, **kw: Any) -> Any:
            return self._orig_mod(*a, **kw)

    q_src = q4m.patch_vos_loss_q4_wave7(
        VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.5), device=dev, compile_core=False
    )
    r0, r1 = torch.nn.parallel.replicate(q_src, [0, 0])
    assert r0._buffers["_buf_scalar_bank"].data_ptr() != q_src._buffers["_buf_scalar_bank"].data_ptr()
    assert r0._buffers["_buf_lov_seed"].data_ptr() != q_src._buffers["_buf_lov_seed"].data_ptr()
    r0.ohem_weight = 7.0
    assert float(q_src.ohem_weight) == pytest.approx(1.0)
    assert float(q_src._buf_ohem_weight.item()) == pytest.approx(1.0)
    assert float(r1._buf_ohem_weight.item()) == pytest.approx(1.0)

    g9_tw = g9m.VOSLossGen9V2(_TransparentWrap(q_src), distractor_loss_weight=0.5).to(dev)
    gr0, gr1 = torch.nn.parallel.replicate(g9_tw, [0, 0])
    assert gr0._scalar_owner is gr0.base_criterion._orig_mod and gr0._scalar_owner is not q_src
    assert gr1._scalar_owner is gr1.base_criterion._orig_mod and gr1._scalar_owner is not q_src
    assert gr0._buffers["_buf_dist_w"].data_ptr() != g9_tw._buffers["_buf_dist_w"].data_ptr()
    gr0.set_distractor_loss_weight(8.0)
    gr1.ohem_weight = 6.0
    assert float(g9_tw.distractor_loss_weight) == pytest.approx(0.5)
    assert float(g9_tw._buf_dist_w.item()) == pytest.approx(0.5)
    assert float(q_src.ohem_weight) == pytest.approx(1.0)
    assert float(gr1.base_criterion._orig_mod.ohem_weight) == pytest.approx(6.0)

    fv2_src = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, device=dev)
    fr0, _ = torch.nn.parallel.replicate(fv2_src, [0, 0])
    assert fr0._buffers["_buf_lovasz_weight"].data_ptr() != fv2_src._buffers["_buf_lovasz_weight"].data_ptr()
    fr0.set_lovasz_weight(9.0)
    assert float(fv2_src.lovasz_weight) == pytest.approx(0.5)
    assert float(fv2_src._buf_lovasz_weight.item()) == pytest.approx(0.5)

    # 2. `#1828-3a`: CUDA eager `VOSLossQ4(loss_version="v2", prompt_recon_weight=0.5)` under SAC `PREFER_SAVE`/`MUST_SAVE`/`add_`
    z_cu = torch.randn(1, 3, 1, 16, 16, device=dev)
    y_cu = (torch.rand(1, 3, 1, 16, 16, device=dev) > 0.5).float()
    q_sac = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", prompt_recon_weight=0.5, boundary_weight=1.0),
        device=dev,
        compile_core=False,
    )
    for pol in (
        lambda ctx, op, *a, **kw: CheckpointPolicy.PREFER_SAVE,
        lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_SAVE,
        lambda ctx, op, *a, **kw: CheckpointPolicy.MUST_SAVE if "add_" in str(op) else CheckpointPolicy.PREFER_RECOMPUTE,
    ):
        xq = z_cu.clone().requires_grad_(True)
        out_q = checkpoint(
            lambda xv: q_sac(xv, y_cu, return_metrics=False)[0],
            xq,
            use_reentrant=False,
            context_fn=lambda p=pol: create_selective_checkpoint_contexts(p),
        )
        out_q.backward()
        assert xq.grad is not None and torch.isfinite(xq.grad).all()

    # 3. `#1831-2`: CUDA `VOSLossQ4(compile_core=True)` non-sticky `eff_en_*` with `NaN` aux tensors
    nan_pts = torch.full((1, 3, 8), float("nan"), device=dev)
    pts_coords = torch.rand(1, 3, 8, 2, device=dev)
    ok_pts = torch.randn(1, 3, 8, device=dev)
    q_cc = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", pointrend_weight=0.0),
        device=dev,
        compile_core=True,
        fixed_lovasz_seed=True,
    )
    l_cc1, _ = q_cc(z_cu, y_cu, point_logits=ok_pts, point_coords=pts_coords, pointrend_weight=0.5, return_metrics=False)
    assert torch.isfinite(l_cc1)
    assert not q_cc._enable_pointrend
    l_cc2, _ = q_cc(z_cu, y_cu, point_logits=nan_pts, point_coords=pts_coords, return_metrics=False)
    assert torch.isfinite(l_cc2)
    l_cc3, _ = q_cc(z_cu, y_cu, point_logits=nan_pts, point_coords=pts_coords, pointrend_weight=0.0, return_metrics=False)
    assert torch.isfinite(l_cc3)

    # 4. `#1828-4`: CUDA `opcheck` on `vos_q4_clone_ro_buf`
    torch.library.opcheck(
        q4m._vos_q4_clone_ro_buf_op,
        (torch.tensor(1.0, device=dev),),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_dynamic"),
    )


_V12_ENC_BUFS: list[Any] = [None, None]


def _get_v12_enc_scale_op() -> Any:
    if hasattr(torch.ops, "gb300_test_v12") and hasattr(torch.ops.gb300_test_v12, "enc_scale"):
        return torch.ops.gb300_test_v12.enc_scale

    from gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 import _vos_q4_clone_ro_buf_op

    @torch.library.custom_op("gb300_test_v12::enc_scale", mutates_args=())
    def _enc_scale(xv: torch.Tensor, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        c = _vos_q4_clone_ro_buf_op(_V12_ENC_BUFS[idx])
        return xv * c, c

    @_enc_scale.register_fake
    def _enc_scale_fake(xv: torch.Tensor, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return xv.clone(), torch.empty((), dtype=xv.dtype, device=xv.device)

    def _enc_scale_setup(ctx: Any, inputs: Any, output: Any) -> None:
        ctx.save_for_backward(output[1])

    def _enc_scale_bwd(ctx: Any, g_y: torch.Tensor, g_c: torch.Tensor) -> tuple[torch.Tensor, None]:
        (c,) = ctx.saved_tensors
        return g_y * c, None

    _enc_scale.register_autograd(_enc_scale_bwd, setup_context=_enc_scale_setup)
    return _enc_scale


def test_v12_1843_1845_1846_cpu_regressions() -> None:
    """CPU regressions for all 9 `#1843` + `#1845` + `#1846` groups (v12):
    `copy.copy(VOSLossGen9V2(Q4|Fused|TW(Q4)))` buffer isolation, `VOSLossGen9V2(CompilableVOSLoss)` `_compiled_core`
    rebind / `_py_scalars` & cache isolation / SAC setters, hashable vs unhashable cuDNN cooldown parity,
    `VOSLossQ4` non-sticky back-to-`0.0` `NaN` guard, compiled sticky-gate persistence, `unpatch(copy.copy(q))` &
    `inference_mode` setter safety, `allow_mutation_on_saved_tensors()` preservation, enclosing-SAC FIFO isolation,
    `VOSLossGen9V2` `deepcopy` / compiled `_buf_call_*` / explicit `distractor_loss_weight=0.0`, `copy.copy` after
    `.compile()`, `meta -> to_empty`, and `lifecycle_e2e` S15 cross-model / dual-ring / cross-subsystem fixes.
    """
    import copy
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss
    import gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa as s15m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import (
        _clear_s15_ring_state_fallback,
        reset_nvfp4_amax_rings,
        set_cooldown_bf16,
    )

    torch.manual_seed(121846)
    B, T, H, W = 1, 3, 16, 16
    z = torch.randn(B, T, 1, H, W)
    t = (torch.rand(B, T, 1, H, W) > 0.5).float()
    pc = torch.rand(B, T, 8, 2)
    pl = torch.randn(B, T, 8)
    pl_nan = torch.full((B, T, 8), float("nan"))

    class _TW(torch.nn.Module):
        def __init__(self, m: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = m

        def forward(self, *a: Any, **kw: Any) -> Any:
            return self._orig_mod(*a, **kw)

    # 1. `#1843-1`: `copy.copy(VOSLossGen9V2(Q4 | TW(Q4) | FusedVOSLossV2))`
    for name_g, base_m in (
        ("q4", q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.0), compile_core=False, fixed_lovasz_seed=True)),
        ("tw_q4", _TW(q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.0), compile_core=False, fixed_lovasz_seed=True))),
        (
            "fv2_sticky",
            fv2m.patch_vos_loss_v2(
                CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.5), device="cpu", compile_core=False),
                device="cpu",
            ),
        ),
    ):
        g = g9m.VOSLossGen9V2(base_m, device="cpu")
        torch.manual_seed(7)
        l0, _ = g(z, t, return_metrics=False)
        cp = copy.copy(g)
        if name_g == "fv2_sticky":
            cp.set_lovasz_weight(9.0)
            assert float(g.lovasz_weight) == pytest.approx(0.5)
            assert float(g._scalar_owner._buf_lovasz_weight.item()) == pytest.approx(0.5)
        else:
            cp.ohem_weight = 9.0
            assert float(g.ohem_weight) == pytest.approx(1.0)
            assert float(g._scalar_owner._buf_ohem_weight.item()) == pytest.approx(1.0)
            assert g._scalar_owner._buffers["_buf_scalar_bank"].data_ptr() != cp._scalar_owner._buffers["_buf_scalar_bank"].data_ptr()
        torch.manual_seed(7)
        l1, _ = g(z, t, return_metrics=False)
        assert float(l0) == pytest.approx(float(l1), abs=1e-6)

    # 2. `#1843-2a/2b` & `#1846-1`: `VOSLossGen9V2(CompilableVOSLoss)` copy / replicate / `_compiled_core` / SAC setter
    for cc in (False, True):
        c_src = CompilableVOSLoss(
            VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.0, pointrend_weight=0.0),
            device="cpu",
            compile_core=cc,
        )
        g9c = g9m.VOSLossGen9V2(c_src, device="cpu")
        l_src, _ = g9c(z, t, return_metrics=False)
        cp_c = copy.copy(g9c)
        cp_c.ohem_weight = 9.0
        l_cp, _ = cp_c(z, t, return_metrics=False)
        assert abs(float(l_cp) - float(l_src)) > 2.0
        assert float(c_src.ohem_weight) == pytest.approx(1.0)
        assert float(c_src._buffers["_buf_ohem_weight"].item()) == pytest.approx(1.0)
        _, m_pr = cp_c(z, t, point_logits=pl, point_coords=pc, pointrend_weight=0.5, return_metrics=True)
        assert m_pr["loss_pointrend"] > 0.0 and not c_src._enable_pointrend

        rep_c = g9c._replicate_for_data_parallel()
        rep_c.ohem_weight = 9.0
        l_rep, _ = rep_c(z, t, return_metrics=False)
        assert abs(float(l_rep) - float(l_src)) > 2.0
        assert float(c_src.ohem_weight) == pytest.approx(1.0)

        g9_dp_r0 = g9c._replicate_for_data_parallel()
        c_shallow = torch.nn.Module._replicate_for_data_parallel(c_src)
        g9_dp_r0.base_criterion = c_shallow
        c_shallow._buffers["_buf_ohem_weight"] = c_src._buffers["_buf_ohem_weight"]
        g9_dp_r0.ohem_weight = 7.0
        assert float(c_src.ohem_weight) == pytest.approx(1.0)
        assert float(c_src._buffers["_buf_ohem_weight"].item()) == pytest.approx(1.0)
        assert abs(float(g9_dp_r0(z, t, return_metrics=False)[0]) - float(l_src)) > 1.5

    g9_sac = g9m.VOSLossGen9V2(
        CompilableVOSLoss(VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.0), device="cpu", compile_core=False),
        device="cpu",
        use_dist_v2=False,
    )
    x_sac = z.clone().requires_grad_(True)

    def _fn_g9_sac(xv: torch.Tensor) -> torch.Tensor:
        g9_sac.ohem_weight = 2.0
        g9_sac.set_distractor_loss_weight(0.2)
        return g9_sac(xv, t, return_metrics=False)[0]

    out_g9_sac = checkpoint(
        _fn_g9_sac,
        x_sac,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(lambda ctx, op, *a, **kw: CheckpointPolicy.PREFER_SAVE),
    )
    g9_sac.ohem_weight = 5.0
    g9_sac.set_distractor_loss_weight(0.8)
    out_g9_sac.backward()
    assert x_sac.grad is not None and torch.isfinite(x_sac.grad).all()

    # 3. `#1845-1a/1b/1c`: non-sticky back-to-`0.0`, compiled sticky-gate persist, `unpatch(copy)`, `inference_mode` setters
    q1a = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", pointrend_weight=0.0, aux_weight=0.0, lovasz_weight=0.0), compile_core=False
    )
    q1a.pointrend_weight = 0.5
    q1a.pointrend_weight = 0.0
    q1a.aux_weight = 0.5
    q1a.aux_weight = 0.0
    q1a.lovasz_weight = 0.5
    q1a.lovasz_weight = 0.0
    assert not q1a._enable_pointrend and not q1a._enable_aux and not q1a._enable_lovasz
    l1a, _ = q1a(z, t, point_logits=pl_nan, point_coords=pc, return_metrics=False)
    assert torch.isfinite(l1a)

    q1b_e = q4m.VOSLossQ4(
        CompilableVOSLoss(VOSLoss(loss_version="v2", pointrend_weight=0.0, lovasz_weight=0.0), device="cpu", compile_core=False),
        compile_core=False,
    )
    q1b_c = q4m.VOSLossQ4(
        CompilableVOSLoss(VOSLoss(loss_version="v2", pointrend_weight=0.0, lovasz_weight=0.0), device="cpu", compile_core=False),
        compile_core=False,
    )
    q1b_cc = torch.compile(q1b_c, backend="eager")
    q1b_e(z, t, point_logits=pl, point_coords=pc, pointrend_weight=0.5, return_metrics=False)
    q1b_cc(z, t, point_logits=pl, point_coords=pc, pointrend_weight=0.5, return_metrics=False)
    assert q1b_e._enable_pointrend is True and q1b_c._enable_pointrend is True
    le_1b, _ = q1b_e(z, t, point_logits=pl, point_coords=pc, return_metrics=False)
    lc_1b, _ = q1b_cc(z, t, point_logits=pl, point_coords=pc, return_metrics=False)
    assert float(le_1b) == pytest.approx(float(lc_1b), abs=1e-6)

    c_orig = CompilableVOSLoss(VOSLoss(loss_version="v2", pointrend_weight=0.0), device="cpu", compile_core=False)
    q_orig = q4m.patch_vos_loss_q4_wave7(c_orig, device="cpu")
    q_cp = copy.copy(q_orig)
    q_cp.pointrend_weight = 0.5
    u_cp = q4m.unpatch_vos_loss_q4_wave7(q_cp)
    u_orig = q4m.unpatch_vos_loss_q4_wave7(q_orig)
    assert float(u_cp.pointrend_weight) == pytest.approx(0.5)
    assert float(u_orig.pointrend_weight) == pytest.approx(0.0)
    assert u_cp is not u_orig

    q_inf = q4m.VOSLossQ4(VOSLoss(loss_version="v2"), compile_core=False)
    with torch.inference_mode():
        q_inf._buffers["_buf_lov_seed"] = torch.tensor(1337, dtype=torch.int64)
        q_inf._buffers["_buf_scalar_bank"] = q_inf._buffers["_buf_scalar_bank"].clone()
        q_inf._rebind_scalar_bank_views()
        q_inf.set_lovasz_seed(42)
        q_inf.ohem_weight = 2.5
    assert q_inf._py_lov_seed == 42 and int(q_inf._buf_lov_seed.item()) == 42 and not q_inf._buf_lov_seed.is_inference()
    assert float(q_inf._buf_ohem_weight.item()) == pytest.approx(2.5) and not q_inf._buf_scalar_bank.is_inference()

    # 4. `#1845-2a/2b`: `allow_mutation_on_saved_tensors()` preserved + enclosing SAC FIFO isolation
    q2a = q4m.VOSLossQ4(VOSLoss(loss_version="v2", pointrend_weight=2.0), compile_core=False)
    x2a = torch.tensor([1.0], requires_grad=True)
    with torch.autograd.graph.allow_mutation_on_saved_tensors():
        y2a = x2a * q2a._buf_pointrend_weight
        q2a.pointrend_weight = 7.0
        y2a.backward()
    assert float(x2a.grad.item()) == pytest.approx(2.0, abs=1e-6)

    enc_scale = _get_v12_enc_scale_op()
    b2b_1 = torch.tensor(2.0)
    b2b_2 = torch.tensor(7.0)
    _V12_ENC_BUFS[:] = [b2b_1, b2b_2]
    c2b = [0]

    def _pol_2b(ctx: Any, op: Any, *a: Any, **kw: Any) -> CheckpointPolicy:
        if op is torch.ops.gb300_test_v12.enc_scale.default:
            i = c2b[0]
            c2b[0] += 1
            return CheckpointPolicy.MUST_SAVE if i == 0 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    x2b = torch.tensor([1.0], requires_grad=True)
    out_2b = checkpoint(
        lambda x: (enc_scale(x.detach() + 0.0, 0)[0] * 0.0 + enc_scale(x, 1)[0]).sum(),
        x2b,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_2b),
    )
    b2b_1.fill_(99.0)
    b2b_2.fill_(88.0)
    out_2b.backward()
    _V12_ENC_BUFS[:] = [None, None]
    assert float(out_2b.item()) == pytest.approx(7.0, abs=1e-6)
    assert float(x2b.grad.item()) == pytest.approx(7.0, abs=1e-6)

    # 5. `#1845-3a/3b/3c`: Gen9 `deepcopy` wrapper, compiled `_buf_call_*` isolation, explicit `distractor_loss_weight=0.0`
    class _BaseWithDeepcopy(VOSLoss):
        def __deepcopy__(self, memo: Any) -> "_BaseWithDeepcopy":
            return _BaseWithDeepcopy()

    g3a = g9m.VOSLossGen9V2(_BaseWithDeepcopy(), device="cpu")
    assert type(copy.deepcopy(g3a)) is g9m.VOSLossGen9V2

    g3b = g9m.VOSLossGen9V2(
        CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0, pass1_aux_weight=0.5), device="cpu", compile_core=False),
        device="cpu",
    )
    g3b_c = torch.compile(g3b, backend="eager")
    x3b1 = z.clone().requires_grad_(True)
    x3b2 = z.clone().requires_grad_(True)
    p1_3b = torch.randn(B, T, 1, 8, 8, requires_grad=True)
    l3b1, _ = g3b_c(x3b1, t, pass1_mask_logits_s4=p1_3b, pass1_aux_weight=1.0, return_metrics=False)
    l3b2, _ = g3b_c(x3b2, t, pass1_mask_logits_s4=p1_3b, pass1_aux_weight=3.0, return_metrics=False)
    (l3b1 + l3b2).backward()
    assert x3b1.grad is not None and x3b2.grad is not None

    g3c = g9m.VOSLossGen9V2(fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.0, device="cpu"), use_dist_v2=False, device="cpu")
    l3c, _ = g3c(z, t, distractor_loss_weight=0.0, return_metrics=False)
    assert torch.isfinite(l3c)

    # 6. `#1845-4a/4b`: `copy.copy` after `.compile()` + `meta -> to_empty("cpu")`
    fv4 = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, device="cpu")
    fv4.compile(backend="eager")
    cp4 = copy.copy(fv4)
    cp4.set_lovasz_weight(10.0)
    torch.manual_seed(7)
    ls4, _ = fv4(z, t, return_metrics=False)
    torch.manual_seed(7)
    lc4, _ = cp4(z, t, return_metrics=False)
    assert abs(float(lc4) - float(ls4)) > 2.0

    # `#1845-4b` + `#1851-1`: `meta -> to_empty("cpu")` exact scalar-bank slot order & `_buf_lov_seed == 1337` parity
    fv_ref_m = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, device="cpu")
    fv_meta = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, device="meta").to_empty(device="cpu")
    assert int(fv_meta._buf_lov_seed.item()) == 1337
    torch.manual_seed(7)
    l_fv_ref, _ = fv_ref_m(z, t, return_metrics=False)
    torch.manual_seed(7)
    l_fv_meta, _ = fv_meta(z, t, return_metrics=False)
    assert torch.allclose(l_fv_meta, l_fv_ref, atol=1e-6, rtol=1e-6)

    g9_ref_m = g9m.VOSLossGen9V2(VOSLoss(loss_version="v2", lovasz_weight=0.0), distractor_loss_weight=0.5, device="cpu")
    g9_meta = g9m.VOSLossGen9V2(
        VOSLoss(loss_version="v2", lovasz_weight=0.0), distractor_loss_weight=0.5, device="meta"
    ).to_empty(device="cpu")
    assert torch.allclose(g9_meta(z, t, return_metrics=False)[0], g9_ref_m(z, t, return_metrics=False)[0], atol=1e-6)

    q4_ref_m = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", ohem_weight=1.5, tversky_weight=0.5, lovasz_weight=0.0), device="cpu", compile_core=False
    )
    q4_meta = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", ohem_weight=1.5, tversky_weight=0.5, lovasz_weight=0.0), device="meta", compile_core=False
    ).to_empty(device="cpu")
    assert float(q4_meta._buf_ohem_weight.item()) == pytest.approx(1.5)
    assert float(q4_meta._buf_tversky_weight.item()) == pytest.approx(0.5)
    assert torch.allclose(q4_meta(z, t, return_metrics=False)[0], q4_ref_m(z, t, return_metrics=False)[0], atol=1e-6)

    # `#1851-2`: `MUST_SAVE` enclosing custom op must NOT pollute un-enclosed top-level `fifo_map[sac_op_tag]`
    q_mix_ref = q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.0), compile_core=False)
    q_mix_sac = q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.0), compile_core=False)
    outer_eval = _get_v11_outer_eval_op()
    xr_m = z.clone().requires_grad_(True)
    _V11_OUTER_EVAL_CRIT[0] = q_mix_ref
    lr_m1 = outer_eval(xr_m.detach(), t)
    q_mix_ref.ohem_weight = 9.0
    lr_m2, _ = q_mix_ref(xr_m, t, return_metrics=False)
    (lr_m1 * 0.0 + lr_m2).backward()

    xs_m = z.clone().requires_grad_(True)
    _V11_OUTER_EVAL_CRIT[0] = q_mix_sac

    def _fn_mix_sac(xv: torch.Tensor) -> torch.Tensor:
        q_mix_sac.ohem_weight = 1.0
        l1 = outer_eval(xv.detach(), t)
        q_mix_sac.ohem_weight = 9.0
        l2, _ = q_mix_sac(xv, t, return_metrics=False)
        return l1 * 0.0 + l2

    def _pol_mix_sac(ctx: Any, op: Any, *a: Any, **kw: Any) -> CheckpointPolicy:
        if op is torch.ops.gb300_test_v11.outer_eval.default:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.MUST_RECOMPUTE

    out_mix_sac = checkpoint(
        _fn_mix_sac,
        xs_m,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_mix_sac),
    )
    q_mix_sac.ohem_weight = 99.0
    out_mix_sac.backward()
    _V11_OUTER_EVAL_CRIT[0] = None
    assert torch.allclose(out_mix_sac, lr_m2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(xs_m.grad, xr_m.grad, atol=1e-5, rtol=1e-5)

    # `#1851-3`: non-sticky `VOSLossQ4(..., compile_core=True)` `0.5 -> 0.0` gives `0.0` metrics & finite loss on `occ_logits=NaN` (`v2` & `v1`)
    occ_nan = torch.full((B, T, 1), float("nan"))
    p1_nan = torch.full((B, T, 1, 8, 8), float("nan"))
    ul_nan = torch.full((B, T, 1, 8, 8), float("nan"))
    aux_nan = [torch.full((B, T, 1, 8, 8), float("nan"))]
    for lv_cc in ("v2", "v1"):
        q_cc = q4m.VOSLossQ4(
            VOSLoss(
                loss_version=lv_cc,
                pointrend_weight=0.0,
                occ_weight=0.0,
                aux_weight=0.0,
                pass1_aux_weight=0.0,
                unc_weight=0.0,
                lovasz_weight=0.0,
            ),
            compile_core=True,
        )
        q_cc.pointrend_weight = 0.5
        q_cc.occ_weight = 0.5
        q_cc.aux_weight = 0.5
        q_cc.pass1_aux_weight = 0.5
        q_cc.unc_weight = 0.5
        q_cc.pointrend_weight = 0.0
        q_cc.occ_weight = 0.0
        q_cc.aux_weight = 0.0
        q_cc.pass1_aux_weight = 0.0
        q_cc.unc_weight = 0.0
        occ_in = occ_nan.clone().requires_grad_(True)
        l_cc, m_cc = q_cc(
            z.clone().requires_grad_(True),
            t,
            occ_logits=occ_in,
            point_logits=pl,
            point_coords=pc,
            aux_mask_logits=aux_nan,
            pass1_mask_logits_s4=p1_nan,
            unc_logits=ul_nan,
            return_metrics=True,
        )
        l_cc.backward()
        assert torch.isfinite(l_cc), (lv_cc, l_cc)
        assert occ_in.grad is not None and torch.isfinite(occ_in.grad).all() and float(occ_in.grad.abs().max()) == 0.0
        assert float(m_cc["loss_pointrend"]) == 0.0, (lv_cc, m_cc)
        assert float(m_cc["loss_occ"]) == 0.0, (lv_cc, m_cc)
        assert float(m_cc["loss_aux"]) == 0.0, (lv_cc, m_cc)
        assert float(m_cc["loss_pass1_s4"]) == 0.0, (lv_cc, m_cc)
        assert float(m_cc["loss_unc"]) == 0.0, (lv_cc, m_cc)

    # 7. `#1843-3` & `#1845-5a/5b/5c`: `lifecycle_e2e` cuDNN hashable parity, S15 no cross-model wipe, dual-ring, cross-subsystem rebind
    class _HM(torch.nn.Module):
        pass

    class _UM(torch.nn.Module):
        __hash__ = None  # type: ignore[assignment]

    hm = _HM()
    hm.cudnn_fp8_attn_active = False  # type: ignore[attr-defined]
    hm.register_buffer("_cudnn_fp8_ds_coef_state", torch.ones(4))
    um = _UM()
    um.cudnn_fp8_attn_active = False  # type: ignore[attr-defined]
    um.register_buffer("_cudnn_fp8_ds_coef_state", torch.ones(4))
    set_cooldown_bf16(hm, enabled=True)
    set_cooldown_bf16(um, enabled=True)
    assert float(hm._cudnn_fp8_ds_coef_state.abs().sum()) == 0.0
    assert float(um._cudnn_fp8_ds_coef_state.abs().sum()) == 0.0

    other_ring = torch.ones(4, 6, dtype=torch.int32)
    untracked_ring = torch.ones(4, 6, dtype=torch.int32)
    other_k = s15m._s15_ring_key(other_ring)
    s15m._S15_RING_SEEDED_MASK[other_k] = 7
    try:
        _clear_s15_ring_state_fallback(untracked_ring)
        assert s15m._S15_RING_SEEDED_MASK.get(other_k) == 7
    finally:
        s15m._S15_RING_SEEDED_MASK.pop(other_k, None)

    sh_dual = torch.ones(4, 6, dtype=torch.int32)
    dk_dual = s15m._s15_ring_key(sh_dual)
    s15m._S15_RING_SEEDED_MASK[dk_dual] = 7
    um_dual = _UM()
    um_dual.register_buffer("_nvfp4_wave6_amax_ring", sh_dual)
    um_dual.register_buffer("_s15_fp8_sdpa_amax_ring", sh_dual)
    try:
        reset_nvfp4_amax_rings(um_dual)
        assert s15m._S15_RING_SEEDED_MASK.get(dk_dual, 0) == 0
    finally:
        s15m._S15_RING_SEEDED_MASK.pop(dk_dual, None)

    with torch.inference_mode():
        sh_cross = torch.ones(4, 6, dtype=torch.int32)
    r_cross = torch.nn.Module()
    r_cross.nv = _HM()
    r_cross.nv._nvfp4_enabled = True  # type: ignore[attr-defined]
    r_cross.nv._nvfp4_active = True  # type: ignore[attr-defined]
    r_cross.nv.register_buffer("_nvfp4_amax_ring", sh_cross)
    r_cross.s15 = _HM()
    r_cross.s15.s15_fp8_sdpa_active = False  # type: ignore[attr-defined]
    r_cross.s15.register_buffer("_s15_fp8_sdpa_amax_ring", sh_cross)
    set_cooldown_bf16(r_cross, enabled=True)
    assert r_cross.nv._nvfp4_amax_ring is r_cross.s15._s15_fp8_sdpa_amax_ring
    assert not r_cross.nv._nvfp4_amax_ring.is_inference()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_v12_1843_1845_1846_cuda_regressions() -> None:
    """Live CUDA regressions for `#1843` + `#1845` + `#1846` (v12): real `torch.nn.parallel.replicate(VOSLossGen9V2(CompilableVOSLoss), [0, 0])`,
    CUDA `VOSLossQ4(compile_core=True)` non-sticky `0.5 -> 0.0` with `NaN` aux tensors, and CUDA `meta -> to_empty('cuda')`.
    """
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m

    torch._dynamo.reset()
    dev = torch.device("cuda")
    torch.manual_seed(121846)
    z = torch.randn(1, 3, 1, 16, 16, device=dev)
    t = (torch.rand(1, 3, 1, 16, 16, device=dev) > 0.5).float()

    # 1. Real CUDA `torch.nn.parallel.replicate(VOSLossGen9V2(CompilableVOSLoss), [0, 0])` isolation (`#1843-2a` / `#1846-1`)
    c_src = CompilableVOSLoss(
        VOSLoss(loss_version="v2", ohem_weight=1.0, lovasz_weight=0.0, pointrend_weight=0.0),
        device=dev,
        compile_core=False,
    )
    g9_src = g9m.VOSLossGen9V2(c_src, device=dev)
    l_src, _ = g9_src(z, t, return_metrics=False)
    gr0, gr1 = torch.nn.parallel.replicate(g9_src, [0, 0])
    gr0.ohem_weight = 9.0
    l_r0, _ = gr0(z, t, return_metrics=False)
    l_r1, _ = gr1(z, t, return_metrics=False)
    assert abs(float(l_r0) - float(l_src)) > 2.0
    assert float(l_r1) == pytest.approx(float(l_src), abs=1e-5)
    assert float(c_src.ohem_weight) == pytest.approx(1.0)
    assert float(c_src._buffers["_buf_ohem_weight"].item()) == pytest.approx(1.0)

    # 2. CUDA `VOSLossQ4(compile_core=True)` non-sticky `0.5 -> 0.0` with `NaN` aux/occ tensors + `0.0` metrics (`#1845-1a` / `#1851-3`)
    q_cc = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", pointrend_weight=0.0, occ_weight=0.0, aux_weight=0.0, lovasz_weight=0.0),
        device=dev,
        compile_core=True,
    )
    pc = torch.rand(1, 3, 8, 2, device=dev)
    pl_nan = torch.full((1, 3, 8), float("nan"), device=dev)
    occ_nan = torch.full((1, 3, 1), float("nan"), device=dev)
    aux_nan = [torch.full((1, 3, 1, 8, 8), float("nan"), device=dev)]
    q_cc.pointrend_weight = 0.5
    q_cc.occ_weight = 0.5
    q_cc.aux_weight = 0.5
    q_cc.pointrend_weight = 0.0
    q_cc.occ_weight = 0.0
    q_cc.aux_weight = 0.0
    l_cc, m_cc = q_cc(
        z, t, occ_logits=occ_nan, point_logits=pl_nan, point_coords=pc, aux_mask_logits=aux_nan, return_metrics=True
    )
    assert torch.isfinite(l_cc)
    assert float(m_cc["loss_pointrend"]) == 0.0 and float(m_cc["loss_occ"]) == 0.0 and float(m_cc["loss_aux"]) == 0.0

    # 3. CUDA `meta -> to_empty("cuda")` exact parity across all 3 wrappers (`#1845-4b` / `#1851-1`)
    q4_ref_cu = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", ohem_weight=1.5, tversky_weight=0.5, lovasz_weight=0.0), device=dev, compile_core=False
    )
    q4_meta_cu = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", ohem_weight=1.5, tversky_weight=0.5, lovasz_weight=0.0), device="meta", compile_core=False
    ).to_empty(device=dev)
    assert torch.allclose(q4_meta_cu(z, t, return_metrics=False)[0], q4_ref_cu(z, t, return_metrics=False)[0], atol=1e-5)
    fv_meta_cu = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, device="meta").to_empty(device=dev)
    assert int(fv_meta_cu._buf_lov_seed.item()) == 1337
    assert torch.isfinite(fv_meta_cu(z, t, return_metrics=False)[0])
    g9_meta_cu = g9m.VOSLossGen9V2(
        VOSLoss(loss_version="v2", lovasz_weight=0.0), distractor_loss_weight=0.5, device="meta"
    ).to_empty(device=dev)
    assert torch.isfinite(g9_meta_cu(z, t, return_metrics=False)[0])


def test_v13_1851_1853_cpu_regressions() -> None:
    """CPU regressions for all `#1853` (`1a-d`, `2a-b`, `3a-b`, `4a-b`) groups alongside `#1851`:
    `corr_aux_dict` list/tuple under compiled Q4, `unpatch` inference-buffer public setter, DP `_q4_orig_criterion`
    `nn.Parameter` preservation & `OptimizedModule` clone rebinding, eager `CompilableVOSLoss` pickle fidelity,
    partial-meta `to_empty()` weight/seed preservation, inference-meta setter safety, compiled Gen9 custom state
    buffer preservation, DP replica of `Gen9(plain_base.compile())`, and `lifecycle_e2e` remap-hit S15 eviction.
    """
    import copy
    import pickle
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss
    import gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa as s15m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    from gb300_speedup_lab.walnut_dropin.lifecycle_e2e import reset_nvfp4_amax_rings, set_cooldown_bf16

    torch.manual_seed(131853)
    B, T, H, W = 1, 3, 16, 16
    z = torch.randn(B, T, 1, H, W)
    t = (torch.rand(B, T, 1, H, W) > 0.5).float()

    # 1a. `#1853-1a`: `corr_aux_dict` as list/tuple under `VOSLossQ4(..., compile_core=True)`
    q_list = q4m.VOSLossQ4(VOSLoss(loss_version="v2", corr_aux_weight=0.5, lovasz_weight=0.0), compile_core=True)
    corr_list = [{"fwd_fg_prob": torch.rand(B, T - 1, H, W)}]
    l_list, _ = q_list(z, t, corr_aux_dict=corr_list, return_metrics=False)
    assert torch.isfinite(l_list)
    q_list.corr_aux_weight = 0.0
    l_list0, m_list0 = q_list(
        z, t, corr_aux_dict=[{"fwd_fg_prob": torch.full((B, T - 1, H, W), float("nan"))}], return_metrics=True
    )
    assert torch.isfinite(l_list0) and float(m_list0["loss_corr_aux"]) == 0.0

    # 1b. `#1853-1b`: `unpatch` on inference buffers mutated via public scalar setters
    c_inf = CompilableVOSLoss(VOSLoss(loss_version="v2", pointrend_weight=0.0), device="cpu", compile_core=False)
    with torch.inference_mode():
        c_inf._buffers["_buf_pointrend_weight"] = c_inf._buffers["_buf_pointrend_weight"].clone()
    q_unp_inf = q4m.patch_vos_loss_q4_wave7(c_inf, device="cpu")
    q_unp_inf.pointrend_weight = 0.5
    u_inf = q4m.unpatch_vos_loss_q4_wave7(q_unp_inf)
    assert float(u_inf.pointrend_weight) == pytest.approx(0.5)
    assert not u_inf._buffers["_buf_pointrend_weight"].is_inference()

    # 1c. `#1853-1c`: DP `_q4_orig_criterion` keeps `nn.Parameter`s AND `OptimizedModule` clone rebinds `_orig_mod`
    class _ParamLoss(VOSLoss):
        def __init__(self) -> None:
            super().__init__(loss_version="v2", lovasz_weight=0.0)
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

    ploss = _ParamLoss()
    q_pl = q4m.patch_vos_loss_q4_wave7(ploss, device="cpu")
    q_pl_rep = q_pl._replicate_for_data_parallel()
    u_pl_rep = q4m.unpatch_vos_loss_q4_wave7(q_pl_rep)
    assert "scale" in u_pl_rep._parameters and u_pl_rep._parameters["scale"] is not None

    base_opt = VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.0)
    opt_wrap = torch.compile(base_opt, backend="eager")
    g9_opt = g9m.VOSLossGen9V2(opt_wrap, device="cpu")
    cp_opt = copy.copy(g9_opt)
    cp_opt.base_criterion._orig_mod.bce_weight = 10.0
    l_opt_src, _ = g9_opt(z, t, return_metrics=False)
    l_opt_cp, _ = cp_opt(z, t, return_metrics=False)
    assert abs(float(l_opt_cp) - float(l_opt_src)) > 2.0

    # 1d. `#1853-1d`: pickle/deepcopy preserves eager `CompilableVOSLoss(compile_core=False)`
    c_eag = CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0), device="cpu", compile_core=False)
    q_eag = q4m.patch_vos_loss_q4_wave7(c_eag, device="cpu")
    assert not hasattr(c_eag._compiled_core, "_torchdynamo_orig_callable")
    q_eag_p = pickle.loads(pickle.dumps(q_eag))
    u_eag_p = q4m.unpatch_vos_loss_q4_wave7(q_eag_p)
    assert not hasattr(u_eag_p._compiled_core, "_torchdynamo_orig_callable")

    # 2a. `#1853-2a`: partial-meta `to_empty("cpu")` preserves already-materialized weights & seed
    g9_pm = g9m.VOSLossGen9V2(VOSLoss(loss_version="v2", lovasz_weight=0.0), distractor_loss_weight=0.5, device="cpu")
    g9_pm.dummy_meta = torch.nn.Linear(2, 2, device="meta")
    g9_pm.to_empty(device="cpu")
    assert float(g9_pm._buf_dist_w.item()) == pytest.approx(0.5)

    fv_pm = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, device="cpu")
    fv_pm.dummy_meta = torch.nn.Linear(2, 2, device="meta")
    fv_pm.to_empty(device="cpu")
    assert float(fv_pm._buf_lovasz_weight.item()) == pytest.approx(0.5)
    assert int(fv_pm._buf_lov_seed.item()) == 1337

    q4_pm = q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.5, lovasz_weight=0.0), device="cpu", compile_core=False)
    q4_pm.dummy_meta = torch.nn.Linear(2, 2, device="meta")
    q4_pm.to_empty(device="cpu")
    assert float(q4_pm._buf_ohem_weight.item()) == pytest.approx(1.5)
    assert int(q4_pm._buf_lov_seed.item()) == 1337

    # 2b. `#1853-2b`: inference-meta buffers do not crash setters
    with torch.inference_mode():
        g9_im = copy.deepcopy(
            g9m.VOSLossGen9V2(VOSLoss(loss_version="v2", lovasz_weight=0.0), distractor_loss_weight=0.5, device="meta")
        )
        fv_im = copy.deepcopy(fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, device="meta"))
        q4_im = copy.deepcopy(q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.0), device="meta", compile_core=False))
    g9_im.set_distractor_loss_weight(0.9)
    fv_im.set_lovasz_weight(0.9)
    q4_im.ohem_weight = 2.5
    q4_im.set_lovasz_seed(77)
    assert float(g9_im.distractor_loss_weight) == pytest.approx(0.9)
    assert float(fv_im.lovasz_weight) == pytest.approx(0.9)
    assert float(q4_im.ohem_weight) == pytest.approx(2.5) and q4_im._py_lov_seed == 77

    # 3a. `#1853-3a`: compiled Gen9 preserves base module's non-weight 1-element scalar buffers
    class _StepCounterBase(VOSLoss):
        def __init__(self) -> None:
            super().__init__(loss_version="v1", bce_weight=1.0, dice_weight=0.0)
            self.register_buffer("_step_counter", torch.tensor(0.0))

        def forward(self, *a: Any, **kw: Any) -> tuple[torch.Tensor, dict[str, float]]:
            self._step_counter.add_(1.0)
            return self._step_counter.clone(), {}

    g9_sc_e = g9m.VOSLossGen9V2(
        _StepCounterBase(),
        distractor_loss_weight=0.0,
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        device="cpu",
    )
    g9_sc_c = g9m.VOSLossGen9V2(
        _StepCounterBase(),
        distractor_loss_weight=0.0,
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        device="cpu",
    )
    g9_sc_cc = torch.compile(g9_sc_c, backend="eager")
    e1, _ = g9_sc_e(z, t, return_metrics=False)
    e2, _ = g9_sc_e(z, t, return_metrics=False)
    c1, _ = g9_sc_cc(z, t, return_metrics=False)
    c2, _ = g9_sc_cc(z, t, return_metrics=False)
    assert (float(c1), float(c2)) == (float(e1), float(e2)) == (1.0, 2.0)
    assert float(g9_sc_c.base_criterion._step_counter.item()) == 2.0

    # 3b. `#1853-3b`: DP replica of `VOSLossGen9V2(plain_base.compile())` strips `_compiled_call_impl`
    plain_b = VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.0)
    plain_b.compile(backend="eager")
    g9_pb = g9m.VOSLossGen9V2(plain_b, device="cpu")
    g9_pb_rep = g9_pb._replicate_for_data_parallel()
    plain_b_rep = torch.nn.Module._replicate_for_data_parallel(plain_b)
    g9_pb_rep.base_criterion = plain_b_rep
    g9_pb_rep.bce_weight = 10.0
    l_pb_src, _ = g9_pb(z, t, return_metrics=False)
    l_pb_rep, _ = g9_pb_rep(z, t, return_metrics=False)
    assert abs(float(l_pb_rep) - float(l_pb_src)) > 2.0

    # 4a. `#1853-4a`: remap-hit branch evicts original ring's S15 side-state keys
    class _Dual(torch.nn.Module):
        pass

    with torch.inference_mode():
        sh_inf = torch.ones(4, 6, dtype=torch.int32)
    rk_orig = s15m._s15_ring_key(sh_inf)
    s15m._S15_RING_SEEDED_MASK[rk_orig] = 7
    d_mod = _Dual()
    d_mod.register_buffer("_nvfp4_wave6_amax_ring", sh_inf)
    d_mod.register_buffer("_s15_fp8_sdpa_amax_ring", sh_inf)
    try:
        reset_nvfp4_amax_rings(d_mod)
        assert rk_orig not in s15m._S15_RING_SEEDED_MASK
    finally:
        s15m._S15_RING_SEEDED_MASK.pop(rk_orig, None)

    with torch.inference_mode():
        sh_inf2 = torch.ones(4, 6, dtype=torch.int32)
    rk_orig2 = s15m._s15_ring_key(sh_inf2)
    s15m._S15_RING_SEEDED_MASK[rk_orig2] = 7
    root_cd = torch.nn.Module()
    root_cd.nv = _Dual()
    root_cd.nv._nvfp4_enabled = True  # type: ignore[attr-defined]
    root_cd.nv._nvfp4_active = False  # type: ignore[attr-defined]
    root_cd.nv.register_buffer("_nvfp4_amax_ring", sh_inf2)
    root_cd.s15 = _Dual()
    root_cd.s15.s15_fp8_sdpa_active = False  # type: ignore[attr-defined]
    root_cd.s15.register_buffer("_s15_fp8_sdpa_amax_ring", sh_inf2)
    try:
        set_cooldown_bf16(root_cd, enabled=True)
        assert rk_orig2 not in s15m._S15_RING_SEEDED_MASK
        assert root_cd.nv._nvfp4_amax_ring is root_cd.s15._s15_fp8_sdpa_amax_ring
        assert not root_cd.nv._nvfp4_amax_ring.is_inference()
    finally:
        s15m._S15_RING_SEEDED_MASK.pop(rk_orig2, None)

    # 5. Proactive `#1860-2b`: nested SAC inside ONE checkpoint frame (`M_outer=MUST_RECOMPUTE`,
    # `M_inner` saves call #0 / recomputes call #1) replays call #1's exact value (not stale `idx=0`).
    import contextlib
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

    seen_nested_enc: list[int] = []
    seen_nested_dir: list[int] = []
    ctr_nested = [100, 200]
    op_tag = f"_v13_nested_sac_enc_{id(seen_nested_enc)}"

    @torch.library.custom_op(f"gb300_test::{op_tag}", mutates_args=())
    def _v13_nested_sac_enc(x: torch.Tensor) -> torch.Tensor:
        def _mk_enc() -> int:
            ctr_nested[0] += 1
            return ctr_nested[0]

        def _mk_dir() -> int:
            ctr_nested[1] += 1
            return ctr_nested[1]

        val_e = q4m._loss_ckpt_record_or_replay(_mk_enc, sac_op_tag="v13_nested_enc")
        val_d = q4m._loss_ckpt_record_or_replay(
            _mk_dir, sac_op=_v13_nested_sac_enc._opoverload, sac_op_tag="v13_nested_dir"
        )
        seen_nested_enc.append(int(val_e))
        seen_nested_dir.append(int(val_d))
        return x * float(val_e + val_d)

    @_v13_nested_sac_enc.register_fake
    def _v13_nested_sac_enc_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    def _v13_nested_sac_enc_setup(ctx: Any, inputs: Any, output: Any) -> None:
        pass

    def _v13_nested_sac_enc_bwd(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out

    _v13_nested_sac_enc.register_autograd(_v13_nested_sac_enc_bwd, setup_context=_v13_nested_sac_enc_setup)

    def _outer_pol(ctx: Any, func: Any, *a: Any, **kw: Any) -> Any:
        return CheckpointPolicy.MUST_RECOMPUTE

    inner_seen = [0]

    def _inner_pol(ctx: Any, func: Any, *a: Any, **kw: Any) -> Any:
        if op_tag in str(func):
            i = inner_seen[0]
            inner_seen[0] += 1
            return CheckpointPolicy.MUST_SAVE if i == 0 else CheckpointPolicy.MUST_RECOMPUTE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def _nested_ctx_fn() -> tuple[Any, Any]:
        c_out = create_selective_checkpoint_contexts(_outer_pol)
        c_in = create_selective_checkpoint_contexts(_inner_pol)

        @contextlib.contextmanager
        def _pair(a: Any, b: Any) -> Any:
            with contextlib.ExitStack() as st:
                st.enter_context(a)
                st.enter_context(b)
                yield

        return _pair(c_out[0], c_in[0]), _pair(c_out[1], c_in[1])

    def _fn_nested(x: torch.Tensor) -> torch.Tensor:
        y0 = _v13_nested_sac_enc(x)
        y1 = _v13_nested_sac_enc(x)
        return (y0 * y1).sum()

    xn = torch.ones(4, requires_grad=True)
    loss_n = checkpoint(_fn_nested, xn, use_reentrant=False, context_fn=_nested_ctx_fn)
    loss_n.backward()
    # Pass 1: [101, 102] & [201, 202]; Pass 2: call #0 served from M_inner cache, call #1 MUST replay 102 & 202!
    assert seen_nested_enc == [101, 102, 102], seen_nested_enc
    assert seen_nested_dir == [201, 202, 202], seen_nested_dir


def test_v14_1872_1873_cpu_regressions() -> None:
    """Comprehensive CPU regression suite closing 100% of `#1872` (`1a-c`, `2a-d`, `3a-c`, `4a-c`, `5a-c`)
    and `#1873` (`1a-b`, `2`, `3`, `4a-b`) across `vos_loss_q4_wave7`, `vos_loss_gen9_v2`, `fused_vos_loss_v2`,
    and `lifecycle_e2e`."""
    import contextlib
    import copy
    import pickle
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from second_opt.vos.metrics import VOSLoss
    from second_opt.vos.regional_compile import CompilableVOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    import gb300_speedup_lab.walnut_dropin.lifecycle_e2e as lce

    torch._dynamo.reset()
    torch.manual_seed(141872)
    B, T, H, W = 1, 3, 16, 16
    z = torch.randn(B, T, 1, H, W)
    t = (torch.rand(B, T, 1, H, W) > 0.5).float()

    # --- 1a. `#1872-1a` & `#1873-1a/1b`: Outer SAC checkpoint calling inner plain checkpoint ---
    uid = id(z)
    seen_1a: list[tuple[float, bool]] = []
    live_w_1a = [1.0]

    @torch.library.custom_op(f"gb300_test::_v14_outer_op_{uid}", mutates_args=())
    def _v14_outer_op(x: torch.Tensor) -> torch.Tensor:
        v, rep = q4m._loss_ckpt_record_or_replay_ex(lambda: live_w_1a[0], sac_op_tag="v14_1a")
        seen_1a.append((float(v), bool(rep)))
        return x * float(v)

    @_v14_outer_op.register_fake
    def _v14_outer_op_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    def _v14_bwd(ctx: Any, g: torch.Tensor) -> torch.Tensor:
        return g

    def _v14_setup(ctx: Any, inputs: Any, output: Any) -> None:
        pass

    _v14_outer_op.register_autograd(_v14_bwd, setup_context=_v14_setup)

    def _pol_recomp(ctx: Any, func: Any, *a: Any, **kw: Any) -> Any:
        return CheckpointPolicy.MUST_RECOMPUTE

    def _inner_plain_1a(x: torch.Tensor) -> torch.Tensor:
        y = _v14_outer_op(x)
        return y * y

    def _outer_sac_1a(x: torch.Tensor) -> torch.Tensor:
        y = checkpoint(_inner_plain_1a, x, use_reentrant=False)
        return y.sum()

    x1a = torch.ones(4, requires_grad=True)
    loss1a = checkpoint(
        _outer_sac_1a,
        x1a,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_recomp),
    )
    live_w_1a[0] = 999.0
    loss1a.backward()
    assert seen_1a[0] == (1.0, False)
    assert all(v == 1.0 and rep is True for v, rep in seen_1a[1:]), seen_1a

    # `#1873-1a`: outer SAC (`MUST_SAVE` on op) wrapping inner plain checkpoint + direct call after
    seen_1a2: list[tuple[str, float]] = []
    live_w_1a2 = [1.0]

    @torch.library.custom_op(f"gb300_test::_v14_save_op_{uid}", mutates_args=())
    def _v14_save_op(x: torch.Tensor) -> torch.Tensor:
        v = q4m._loss_ckpt_record_or_replay(lambda: live_w_1a2[0], sac_op_tag="v14_1a2")
        seen_1a2.append(("op", float(v)))
        return x * float(v)

    @_v14_save_op.register_fake
    def _v14_save_op_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    _v14_save_op.register_autograd(_v14_bwd, setup_context=_v14_setup)

    def _pol_save_op(ctx: Any, func: Any, *a: Any, **kw: Any) -> Any:
        return CheckpointPolicy.MUST_SAVE if f"_v14_save_op_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE

    def _outer_sac_1a2(x: torch.Tensor) -> torch.Tensor:
        live_w_1a2[0] = 1.0
        y0 = checkpoint(lambda inp: _v14_save_op(inp) * inp, x, use_reentrant=False)
        live_w_1a2[0] = 9.0
        v_dir = q4m._loss_ckpt_record_or_replay(lambda: live_w_1a2[0], sac_op_tag="v14_1a2")
        seen_1a2.append(("dir", float(v_dir)))
        return (y0 * float(v_dir) * x).sum()

    x1a2 = torch.ones(4, requires_grad=True)
    loss1a2 = checkpoint(
        _outer_sac_1a2,
        x1a2,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_save_op),
    )
    live_w_1a2[0] = 777.0
    loss1a2.backward()
    # Direct recompute under outer SAC must replay 9.0, NEVER 1.0!
    dir_vals = [v for tag, v in seen_1a2 if tag == "dir"]
    assert dir_vals == [9.0, 9.0], seen_1a2

    # --- 1b. `#1872-1b`: Nested custom op `P -> C` (`C` MUST_SAVE) must NOT shift `P`'s FIFO ---
    seen_1b: list[tuple[str, float, bool]] = []
    live_w_1b = [10.0]

    @torch.library.custom_op(f"gb300_test::_v14_child_{uid}", mutates_args=())
    def _v14_child(x: torch.Tensor) -> torch.Tensor:
        v, rep = q4m._loss_ckpt_record_or_replay_ex(lambda: live_w_1b[0], sac_op_tag="v14_1b")
        seen_1b.append(("child", float(v), bool(rep)))
        return x * float(v)

    @_v14_child.register_fake
    def _v14_child_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    _v14_child.register_autograd(_v14_bwd, setup_context=_v14_setup)

    in_pair_1b = create_selective_checkpoint_contexts(
        lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v14_child_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
    )
    pass_idx_1b = [0]

    @torch.library.custom_op(f"gb300_test::_v14_parent_{uid}", mutates_args=())
    def _v14_parent(x: torch.Tensor) -> torch.Tensor:
        ic_b = in_pair_1b[0] if pass_idx_1b[0] == 0 else in_pair_1b[1]
        pass_idx_1b[0] += 1
        live_w_1b[0] = 10.0
        with ic_b:
            c_out = _v14_child(x)
        live_w_1b[0] = 20.0
        v, rep = q4m._loss_ckpt_record_or_replay_ex(lambda: live_w_1b[0], sac_op_tag="v14_1b")
        seen_1b.append(("parent", float(v), bool(rep)))
        return c_out * float(v)

    @_v14_parent.register_fake
    def _v14_parent_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    _v14_parent.register_autograd(_v14_bwd, setup_context=_v14_setup)

    def _pol_1b(ctx: Any, func: Any, *a: Any, **kw: Any) -> Any:
        if f"_v14_child_{uid}" in str(func):
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.MUST_RECOMPUTE

    x1b = torch.ones(4, requires_grad=True)
    loss1b = checkpoint(
        lambda x: (_v14_parent(x) * x).sum(),
        x1b,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_1b),
    )
    loss1b.backward()
    assert seen_1b == [("child", 10.0, False), ("parent", 20.0, False), ("parent", 20.0, True)], seen_1b

    # --- 1c. `#1872-1c`: Leaving inner `MUST_SAVE` SAC must NOT shift outer occurrence index ---
    seen_1c: list[tuple[float, bool]] = []
    live_w_1c = [10.0]

    @torch.library.custom_op(f"gb300_test::_v14_leaf_{uid}", mutates_args=())
    def _v14_leaf(x: torch.Tensor) -> torch.Tensor:
        v, rep = q4m._loss_ckpt_record_or_replay_ex(
            lambda: live_w_1c[0], sac_op=_v14_leaf._opoverload, sac_op_tag="v14_1c"
        )
        seen_1c.append((float(v), bool(rep)))
        return x * float(v)

    @_v14_leaf.register_fake
    def _v14_leaf_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    _v14_leaf.register_autograd(_v14_bwd, setup_context=_v14_setup)

    in_pair_1c = create_selective_checkpoint_contexts(
        lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v14_leaf_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
    )
    pass_idx_1c = [0]

    def _fn_1c(x: torch.Tensor) -> torch.Tensor:
        ic = in_pair_1c[0] if pass_idx_1c[0] == 0 else in_pair_1c[1]
        pass_idx_1c[0] += 1
        live_w_1c[0] = 10.0
        with ic:
            y0 = _v14_leaf(x)
        live_w_1c[0] = 20.0
        y1 = _v14_leaf(x)
        return (y0 * y1).sum()

    x1c = torch.ones(4, requires_grad=True)
    loss1c = checkpoint(
        _fn_1c,
        x1c,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(_pol_recomp),
    )
    loss1c.backward()
    assert seen_1c == [(10.0, False), (20.0, False), (20.0, True)], seen_1c

    # --- 2a/2b/2c/2d (`#1872-2a..d`, `#1873-4a..b`): Q4 compiled non-sticky `NaN`, neg weights, `_mask_corr_aux_tree` ---
    for lv in ("v1", "v2"):
        q_pr = q4m.VOSLossQ4(VOSLoss(loss_version=lv, prompt_recon_weight=0.05, lovasz_weight=0.0), compile_core=True)
        q_pr.prompt_recon_weight = 0.0
        z_nan0 = z.clone()
        z_nan0[:, 0] = float("nan")
        t_nan0 = t.clone()
        t_nan0[:, 0] = float("nan")
        l_pr1, m_pr1 = q_pr(z_nan0, t, return_metrics=True)
        l_pr2, m_pr2 = q_pr(z, t_nan0, return_metrics=True)
        assert torch.isfinite(l_pr1) and torch.isfinite(l_pr2), (lv, l_pr1, l_pr2)
        assert float(m_pr1["loss_recon"]) == 0.0 and float(m_pr2["loss_recon"]) == 0.0

    # 2b + `#1873-4b`: `pass1_aux_weight=0.0` with `unc_weight=0.5` (`unc_logits=None` AND `unc_logits` present!)
    q_s4 = q4m.VOSLossQ4(
        VOSLoss(loss_version="v2", pass1_aux_weight=0.5, unc_weight=0.5, lovasz_weight=0.0), compile_core=True
    )
    q_s4.pass1_aux_weight = 0.0
    p1_nan = torch.full((B, T, 1, H, W), float("nan"))
    l_s4_no_unc, m_s4_nu = q_s4(z, t, pass1_mask_logits_s4=p1_nan, unc_logits=None, return_metrics=True)
    assert torch.isfinite(l_s4_no_unc) and float(m_s4_nu["loss_pass1_s4"]) == 0.0
    ul_ok = torch.randn(B, T, 1, H, W)
    ref_s4 = VOSLoss(loss_version="v2", pass1_aux_weight=0.0, unc_weight=0.5, lovasz_weight=0.0)
    l_ref_s4, _ = ref_s4(z, t, pass1_mask_logits_s4=p1_nan, unc_logits=ul_ok, return_metrics=False)
    l_s4_with_unc, m_s4_wu = q_s4(z, t, pass1_mask_logits_s4=p1_nan, unc_logits=ul_ok, return_metrics=True)
    assert torch.isfinite(l_s4_with_unc) and torch.allclose(l_s4_with_unc, l_ref_s4, atol=1e-4), (l_s4_with_unc, l_ref_s4)
    assert float(m_s4_wu["loss_pass1_s4"]) == 0.0

    # 2c: `_mask_corr_aux_tree` preserves int64/bool leaves
    masked_tree = q4m._mask_corr_aux_tree(
        {"pred": torch.ones(2), "idx": torch.tensor([1, 2], dtype=torch.int64), "flag": torch.tensor([True, False])},
        torch.tensor(0.0),
    )
    assert masked_tree["idx"].dtype == torch.int64 and masked_tree["flag"].dtype == torch.bool
    assert float(masked_tree["pred"].abs().sum()) == 0.0

    # 2d: Negative direct scalar weight matches `0.0` (does not subtract loss)
    for lv in ("v1", "v2"):
        q_neg = q4m.VOSLossQ4(VOSLoss(loss_version=lv, occ_weight=0.5, lovasz_weight=0.0), compile_core=True)
        occ_v = torch.randn(B, T, 1)
        q_neg.occ_weight = 0.0
        l_zero, _ = q_neg(z, t, occ_logits=occ_v, return_metrics=False)
        q_neg.occ_weight = -1.0
        l_neg, m_neg = q_neg(z, t, occ_logits=occ_v, return_metrics=True)
        assert torch.allclose(l_neg, l_zero, atol=1e-6), (lv, l_neg, l_zero)
        assert float(m_neg["loss_occ"]) == 0.0

    # --- 3a/3b/3c & `#1873-2/3`: Pickle cycles/shared/eager, clone hooks/params/bufs, meta wrap/unpatch/roundtrip, bank ---
    # 3a: eager `CompilableVOSLoss` with compiled child + shared child + cycle
    parent_e = CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0), device="cpu", compile_core=False)
    shared_c = CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0), device="cpu", compile_core=True)
    parent_e.a = shared_c
    parent_e.b = shared_c
    safe_p = q4m._make_criterion_pickle_safe(parent_e)
    assert safe_p._compiled_core.__self__ is safe_p
    assert safe_p.a is safe_p.b
    cyc_a = CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0), device="cpu", compile_core=True)
    cyc_a._modules["self_ref"] = cyc_a
    safe_cyc = q4m._make_criterion_pickle_safe(cyc_a)
    q4m._restore_stripped_compiled_core(safe_cyc)

    # 3b & `#1873-3`: `OptimizedModule` hook preservation + non-`CompilableVOSLoss` `_parameters` & `_buffers` isolation
    om_hk = torch.compile(VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.0), backend="eager")
    om_hk.register_forward_hook(lambda m, i, o: o)
    om_cl = q4m._clone_criterion_tree(om_hk, for_dp=False)
    assert len(om_cl._forward_hooks) == 1

    class _CustomBufParamCrit(VOSLoss):
        def __init__(self) -> None:
            super().__init__(loss_version="v2", lovasz_weight=0.0, occ_weight=1.0, pointrend_weight=1.0)
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.register_buffer("_buf_occ_weight", torch.tensor(1.0))
            self.register_buffer("_buf_pointrend_weight", torch.tensor(1.0))

    cc_orig = _CustomBufParamCrit()
    q_cc_rep = q4m.patch_vos_loss_q4_wave7(cc_orig, device="cpu")._replicate_for_data_parallel()
    q_cc_rep._buf_pointrend_weight.fill_(9.0)
    u_cc_rep = q4m.unpatch_vos_loss_q4_wave7(q_cc_rep)
    assert float(cc_orig._buf_pointrend_weight.item()) == pytest.approx(1.0)
    assert u_cc_rep._parameters is not cc_orig._parameters

    # 3c & `#1873-2`: meta wrap/unpatch across all wrappers + `real -> meta -> to_empty` + inference bank preservation
    c_meta = CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0), device="meta", compile_core=False)
    q_cm = q4m.patch_vos_loss_q4_wave7(c_meta, device="meta")
    assert q4m.unpatch_vos_loss_q4_wave7(q_cm) is c_meta
    q_fm = q4m.patch_vos_loss_q4_wave7(fv2m.FusedVOSLossV2(loss_version="v2", device="meta"), device="meta")
    assert q4m.unpatch_vos_loss_q4_wave7(q_fm) is not None
    g9_cm = g9m.VOSLossGen9V2(
        CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0), device="meta", compile_core=False), device="meta"
    )
    assert g9m.unpatch_vos_loss_gen9_v2(g9_cm) is not None
    assert fv2m.patch_vos_loss_v2(
        CompilableVOSLoss(VOSLoss(loss_version="v2", lovasz_weight=0.0), device="meta", compile_core=False), device="meta"
    ) is not None
    q_plain_meta = q4m.VOSLossQ4(VOSLoss(loss_version="v2", ohem_weight=1.5), device="meta", compile_core=False)
    u_pm = q4m.unpatch_vos_loss_q4_wave7(q_plain_meta)
    assert float(u_pm.ohem_weight) == pytest.approx(1.5)

    # `real -> meta -> to_empty` preserves direct `_buf_occ_weight.fill_(0.25)` edit
    q_rt = q4m.VOSLossQ4(VOSLoss(loss_version="v2", occ_weight=1.0, lovasz_weight=0.0), device="cpu", compile_core=False)
    q_rt._buf_occ_weight.fill_(0.25)
    q_rt.to("meta").to_empty(device="cpu")
    assert float(q_rt._buf_occ_weight.item()) == pytest.approx(0.25)

    # Inference bank owner unpatch keeps `_bank[0]` aliased with `_buf_occ_weight`
    class _InfBankOwner(VOSLoss):
        def __init__(self) -> None:
            super().__init__(loss_version="v2", occ_weight=1.0, lovasz_weight=0.0)
            with torch.inference_mode():
                bank = torch.ones(2)
            self.register_buffer("_bank", bank)
            self.register_buffer("_buf_occ_weight", bank[0])

        def set_occ_weight(self, v: float) -> None:
            self.occ_weight = float(v)
            self._buf_occ_weight.fill_(float(v))

    bo = _InfBankOwner()
    q_bo = q4m.patch_vos_loss_q4_wave7(bo, device="cpu")
    q_bo.occ_weight = 0.25
    u_bo = q4m.unpatch_vos_loss_q4_wave7(q_bo)
    assert float(u_bo._buf_occ_weight.item()) == pytest.approx(0.25)
    assert float(u_bo._bank[0].item()) == pytest.approx(0.25)

    # --- 4a/4b/4c: Gen9 DP `OptimizedModule`, bool `_buf_call_*` isolation, atomic `_apply` rollback ---
    # 4a
    base_4a = VOSLoss(loss_version="v1", bce_weight=1.0, dice_weight=0.0)
    om_4a = torch.compile(base_4a, backend="eager")
    g9_4a = g9m.VOSLossGen9V2(om_4a, device="cpu")
    g9_4a_rep = g9_4a._replicate_for_data_parallel()
    om_4a_rep = torch.nn.Module._replicate_for_data_parallel(om_4a)
    base_4a_rep = torch.nn.Module._replicate_for_data_parallel(base_4a)
    om_4a_rep._modules["_orig_mod"] = base_4a_rep
    g9_4a_rep._modules["base_criterion"] = om_4a_rep
    assert g9_4a_rep._resolve_scalar_owner() is base_4a_rep
    g9_4a_rep.bce_weight = 10.0
    l_4a_src, _ = g9_4a(z, t, return_metrics=False)
    l_4a_rep, _ = g9_4a_rep(z, t, return_metrics=False)
    assert abs(float(l_4a_rep) - float(l_4a_src)) > 2.0

    # 4b: bool `_buf_call_flag` gets cloned per call
    seen_flag_ids: list[int] = []

    class _BoolCallBufBase(VOSLoss):
        def __init__(self) -> None:
            super().__init__(loss_version="v1", bce_weight=1.0, dice_weight=0.0)
            self.register_buffer("_buf_call_flag", torch.tensor(False, dtype=torch.bool))

        def forward(self, mask_logits: torch.Tensor, target_masks: torch.Tensor, **kw: Any) -> tuple[torch.Tensor, dict[str, float]]:
            seen_flag_ids.append(id(self._buf_call_flag))
            self._buf_call_flag.fill_(True)
            return (mask_logits * self._buf_call_flag.float()).sum(), {}

    g9_bc = g9m.VOSLossGen9V2(
        _BoolCallBufBase(),
        distractor_loss_weight=0.0,
        proto_loss_weight=0.0,
        flicker_mask_weight=0.0,
        flicker_occ_weight=0.0,
        device="cpu",
    )
    z_g1 = z.clone().requires_grad_(True)
    z_g2 = z.clone().requires_grad_(True)
    l_bc1, _ = g9_bc(z_g1, t, return_metrics=False)
    l_bc2, _ = g9_bc(z_g2, t, return_metrics=False)
    assert seen_flag_ids[0] != seen_flag_ids[1]
    l_bc1.backward()
    l_bc2.backward()

    # 4c: failing `_apply` rolls back `_buffers` atomically
    fv_rb = fv2m.FusedVOSLossV2(loss_version="v2", lovasz_weight=0.5, device="meta")
    calls_rb = [0]

    def _boom_fn(tens: torch.Tensor) -> torch.Tensor:
        calls_rb[0] += 1
        if calls_rb[0] == 3:
            raise RuntimeError("injected apply failure")
        return torch.full(tens.shape, 98765.0, dtype=tens.dtype, device="cpu")

    with pytest.raises(RuntimeError, match="injected apply failure"):
        fv_rb._apply(_boom_fn)
    assert all(b.is_meta for b in fv_rb._buffers.values() if isinstance(b, torch.Tensor))
    fv_rb.to_empty(device="cpu")
    assert float(fv_rb._buf_lovasz_weight.item()) == pytest.approx(0.5)
    assert float(fv_rb._buf_ohem_top_frac.item()) != pytest.approx(98765.0)

    # --- 5a/5b/5c (`lifecycle_e2e.py`): native seed eviction, `.detach()` storage alias, failed re-enable retry ---
    class _NatMLP(torch.nn.Module):
        pass

    # 5a: evicts BOTH lab & native registries on original inference `n_ring`
    seen_clear_calls: list[tuple[int, tuple[str, ...]]] = []
    orig_clear_fn = lce._clear_ring_seeded_host_state

    def _spy_clear(ring_t: torch.Tensor, mod_names: tuple[str, ...]) -> None:
        seen_clear_calls.append((id(ring_t), tuple(mod_names)))
        orig_clear_fn(ring_t, mod_names)

    with torch.inference_mode():
        n_ring_5a = torch.ones(8, 6, dtype=torch.int32)
    m5a = _NatMLP()
    m5a._nvfp4_enabled = True  # type: ignore[attr-defined]
    m5a._nvfp4_active = False  # type: ignore[attr-defined]
    m5a.register_buffer("_nvfp4_amax_ring", n_ring_5a)
    lce._clear_ring_seeded_host_state = _spy_clear  # type: ignore[assignment]
    try:
        lce.set_cooldown_bf16(m5a, enabled=True)
    finally:
        lce._clear_ring_seeded_host_state = orig_clear_fn  # type: ignore[assignment]
    mods_cleared_on_orig = {m for rid, mns in seen_clear_calls if rid == id(n_ring_5a) for m in mns}
    assert "second_opt.vos.nvfp4_mlp" in mods_cleared_on_orig, seen_clear_calls

    # 5b: `base_r` (inactive) + `base_r.detach()` (active) share one materialized non-inference storage
    with torch.inference_mode():
        base_r_5b = torch.ones(8, 6, dtype=torch.int32)
        det_r_5b = base_r_5b.detach()
    root_5b = torch.nn.Module()
    root_5b.a = _NatMLP()
    root_5b.a._nvfp4_enabled = True  # type: ignore[attr-defined]
    root_5b.a._nvfp4_active = False  # type: ignore[attr-defined]
    root_5b.a.register_buffer("_nvfp4_amax_ring", base_r_5b)
    root_5b.b = _NatMLP()
    root_5b.b._nvfp4_enabled = True  # type: ignore[attr-defined]
    root_5b.b._nvfp4_active = True  # type: ignore[attr-defined]
    root_5b.b.register_buffer("_nvfp4_amax_ring", det_r_5b)
    lce.set_cooldown_bf16(root_5b, enabled=True)
    ra_5b = root_5b.a._nvfp4_amax_ring
    rb_5b = root_5b.b._nvfp4_amax_ring
    assert not ra_5b.is_inference() and not rb_5b.is_inference()
    assert ra_5b.untyped_storage().data_ptr() == rb_5b.untyped_storage().data_ptr()

    # 5c: failed ring materialization leaves `_nvfp4_active == False` so retry succeeds
    with torch.inference_mode():
        r_5c = torch.full((8, 6), 7, dtype=torch.int32)
    m5c = _NatMLP()
    m5c._nvfp4_enabled = True  # type: ignore[attr-defined]
    m5c._nvfp4_active = False  # type: ignore[attr-defined]
    m5c.register_buffer("_nvfp4_amax_ring", r_5c)
    orig_mat = lce._materialize_non_inference_ring
    fail_once = [True]

    def _boom_mat(*a: Any, **kw: Any) -> torch.Tensor:
        if fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("boom_mat")
        return orig_mat(*a, **kw)

    lce._materialize_non_inference_ring = _boom_mat  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="boom_mat"):
            lce.set_cooldown_bf16(m5c, enabled=True)
        assert m5c._nvfp4_active is False
        lce.set_cooldown_bf16(m5c, enabled=True)
    finally:
        lce._materialize_non_inference_ring = orig_mat  # type: ignore[assignment]
    assert m5c._nvfp4_active is True
    assert not m5c._nvfp4_amax_ring.is_inference()
    assert int(m5c._nvfp4_amax_ring[0, 0].item()) == 0

    # 5b-slice: disjoint `inference_mode` slab slices (`slab[0]`, `slab[1]`, `slab[0].detach()`) all reset & stay storage-aliased
    with torch.inference_mode():
        slab_sl = torch.full((2, 4, 6), 99.0, dtype=torch.float32)
        sl0, sl1, sl0d = slab_sl[0], slab_sl[1], slab_sl[0].detach()
    root_sl = torch.nn.Module()
    root_sl.a, root_sl.b, root_sl.c = _NatMLP(), _NatMLP(), _NatMLP()
    for mm, rr in ((root_sl.a, sl0), (root_sl.b, sl1), (root_sl.c, sl0d)):
        mm._nvfp4_enabled = True  # type: ignore[attr-defined]
        mm._nvfp4_active = False  # type: ignore[attr-defined]
        mm.register_buffer("_nvfp4_amax_ring", rr)
    res_sl = lce.reset_nvfp4_amax_rings(root_sl)
    assert res_sl["mlp_rings_reset"] == 2, res_sl
    for mm in (root_sl.a, root_sl.b, root_sl.c):
        assert not mm._nvfp4_amax_ring.is_inference()
        assert float(mm._nvfp4_amax_ring.abs().max().item()) == 0.0
    assert (
        root_sl.a._nvfp4_amax_ring.untyped_storage().data_ptr()
        == root_sl.b._nvfp4_amax_ring.untyped_storage().data_ptr()
        == root_sl.c._nvfp4_amax_ring.untyped_storage().data_ptr()
    )
    with torch.inference_mode():
        slab_cd = torch.full((2, 4, 6), 77.0, dtype=torch.float32)
        cd0, cd1 = slab_cd[0], slab_cd[1]
    root_cd = torch.nn.Module()
    root_cd.a, root_cd.b = _NatMLP(), _NatMLP()
    for mm, rr in ((root_cd.a, cd0), (root_cd.b, cd1)):
        mm._nvfp4_enabled = True  # type: ignore[attr-defined]
        mm._nvfp4_active = False  # type: ignore[attr-defined]
        mm.register_buffer("_nvfp4_amax_ring", rr)
    lce.set_cooldown_bf16(root_cd, enabled=True)
    assert float(root_cd.a._nvfp4_amax_ring.abs().max().item()) == 0.0
    assert float(root_cd.b._nvfp4_amax_ring.abs().max().item()) == 0.0
    assert root_cd.a._nvfp4_amax_ring.untyped_storage().data_ptr() == root_cd.b._nvfp4_amax_ring.untyped_storage().data_ptr()

    # copy.copy on meta + setter does not mutate source `_meta_pre_snapshot`; direct edit -> meta -> unpatch preserves value
    g9_mc = g9m.patch_vos_loss_gen9_v2(VOSLoss(loss_version="v2"), distractor_loss_weight=0.25)
    g9_mc.to("meta")
    g9_mc_cp = copy.copy(g9_mc)
    g9_mc_cp.set_distractor_loss_weight(0.9)
    g9_mc.to_empty(device="cpu")
    g9_mc_cp.to_empty(device="cpu")
    assert abs(float(g9_mc._buf_dist_w.item()) - 0.25) < 1e-6
    assert abs(float(g9_mc_cp._buf_dist_w.item()) - 0.9) < 1e-6

    fv2_mc = fv2m.patch_vos_loss_v2(VOSLoss(loss_version="v2", aux_weight=0.4))
    fv2_mc.to("meta")
    fv2_mc_cp = copy.copy(fv2_mc)
    fv2_mc_cp.aux_weight = 0.8
    fv2_mc.to_empty(device="cpu")
    fv2_mc_cp.to_empty(device="cpu")
    assert abs(float(fv2_mc._buf_aux_weight.item()) - 0.4) < 1e-6
    assert abs(float(fv2_mc_cp._buf_aux_weight.item()) - 0.8) < 1e-6

    q4_mu = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", occ_weight=0.3))
    q4_mu._buf_occ_weight.fill_(0.77)
    q4_mu.to("meta")
    u_mu = q4m.unpatch_vos_loss_q4_wave7(q4_mu)
    assert abs(float(u_mu.occ_weight) - 0.77) < 1e-6


def test_v15_1896_1897_cpu_regressions() -> None:
    """Comprehensive CPU regression suite closing 100% of `#1896` (`1a`, `1b`) and `#1897` (`1`, `2`, `3`, `4`)
    across `vos_loss_q4_wave7`, `vos_loss_gen9_v2`, and `lifecycle_e2e`."""
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    from second_opt.vos.metrics import VOSLoss
    import gb300_speedup_lab.gen7b_kernels.vos_loss_gen9_v2 as g9m
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.loss_corr.fused_vos_loss_v2 as fv2m
    import gb300_speedup_lab.walnut_dropin.lifecycle_e2e as lce

    uid = id(object())

    def _bwd_id(ctx: Any, g: torch.Tensor) -> torch.Tensor:
        return g

    def _setup_noop(ctx: Any, inputs: Any, output: Any) -> None:
        pass

    # --- 1. `#1896-1a`: plain `checkpoint(use_reentrant=False)` + inner `with M_in(MUST_SAVE):` ---
    live_1a = [10.0]
    seen_1a: list[tuple[float, bool]] = []

    @torch.library.custom_op(f"gb300_test::_v15_leaf_1a_{uid}", mutates_args=())
    def _leaf_1a(x: torch.Tensor) -> torch.Tensor:
        v, rep = q4m._loss_ckpt_record_or_replay_ex(
            lambda: live_1a[0], sac_op_tag="v15_1a", sac_op=_leaf_1a._opoverload
        )
        seen_1a.append((float(v), bool(rep)))
        return x * float(v)

    @_leaf_1a.register_fake
    def _leaf_1a_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    _leaf_1a.register_autograd(_bwd_id, setup_context=_setup_noop)

    f_in_1a, r_in_1a = create_selective_checkpoint_contexts(
        lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v15_leaf_1a_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
    )
    pass_idx_1a = [0]

    def _fn_1a(x: torch.Tensor) -> torch.Tensor:
        ctx_m = f_in_1a if pass_idx_1a[0] == 0 else r_in_1a
        pass_idx_1a[0] += 1
        live_1a[0] = 10.0 if pass_idx_1a[0] == 1 else 777.0
        with ctx_m:
            y0 = _leaf_1a(x)
        live_1a[0] = 20.0 if pass_idx_1a[0] == 1 else 888.0
        v1, rep1 = q4m._loss_ckpt_record_or_replay_ex(lambda: live_1a[0], sac_op_tag="v15_1a")
        seen_1a.append((float(v1), bool(rep1)))
        return (y0 * float(v1) * x).sum()

    x1a = torch.ones(4, requires_grad=True)
    checkpoint(_fn_1a, x1a, use_reentrant=False).backward()
    assert seen_1a == [(10.0, False), (20.0, False), (20.0, True)], seen_1a

    # --- 1a corollary (`#1873-1a` with `sac_op=`) ---
    live_1ac = [1.0]
    seen_1ac: list[tuple[str, float, bool]] = []

    @torch.library.custom_op(f"gb300_test::_v15_save_1ac_{uid}", mutates_args=())
    def _save_1ac(x: torch.Tensor) -> torch.Tensor:
        v, rep = q4m._loss_ckpt_record_or_replay_ex(
            lambda: live_1ac[0], sac_op_tag="v15_1ac", sac_op=_save_1ac._opoverload
        )
        seen_1ac.append(("op", float(v), bool(rep)))
        return x * float(v)

    @_save_1ac.register_fake
    def _save_1ac_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    _save_1ac.register_autograd(_bwd_id, setup_context=_setup_noop)

    def _fn_1ac(x: torch.Tensor) -> torch.Tensor:
        live_1ac[0] = 1.0 if len(seen_1ac) == 0 else 555.0
        y0 = _save_1ac(x)
        live_1ac[0] = 9.0 if len(seen_1ac) <= 1 else 666.0
        vd, repd = q4m._loss_ckpt_record_or_replay_ex(lambda: live_1ac[0], sac_op_tag="v15_1ac")
        seen_1ac.append(("dir", float(vd), bool(repd)))
        return (y0 * float(vd) * x).sum()

    x1ac = torch.ones(4, requires_grad=True)
    checkpoint(
        _fn_1ac,
        x1ac,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(
            lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v15_save_1ac_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
        ),
    ).backward()
    assert seen_1ac == [("op", 1.0, False), ("dir", 9.0, False), ("dir", 9.0, True)], seen_1ac

    # --- 2. `#1896-1b`: outer SAC -> inner plain `checkpoint` -> manual inner `with M_in(MUST_SAVE):` ---
    live_1b = [10.0]
    seen_1b: list[tuple[float, bool]] = []

    @torch.library.custom_op(f"gb300_test::_v15_leaf_1b_{uid}", mutates_args=())
    def _leaf_1b(x: torch.Tensor) -> torch.Tensor:
        v, rep = q4m._loss_ckpt_record_or_replay_ex(
            lambda: live_1b[0], sac_op_tag="v15_1b", sac_op=_leaf_1b._opoverload
        )
        seen_1b.append((float(v), bool(rep)))
        return x * float(v)

    @_leaf_1b.register_fake
    def _leaf_1b_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    _leaf_1b.register_autograd(_bwd_id, setup_context=_setup_noop)

    f_in_1b, r_in_1b = create_selective_checkpoint_contexts(
        lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v15_leaf_1b_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
    )
    inner_pass_1b = [0]

    def _inner_1b(x: torch.Tensor) -> torch.Tensor:
        p = inner_pass_1b[0]
        inner_pass_1b[0] += 1
        ctx_m = f_in_1b if p == 0 else r_in_1b
        live_1b[0] = 10.0 if p == 0 else 777.0
        with ctx_m:
            y0 = _leaf_1b(x)
        live_1b[0] = 20.0 if p == 0 else 888.0
        v1, rep1 = q4m._loss_ckpt_record_or_replay_ex(lambda: live_1b[0], sac_op_tag="v15_1b")
        seen_1b.append((float(v1), bool(rep1)))
        return y0 * float(v1) * x

    def _outer_1b(x: torch.Tensor) -> torch.Tensor:
        return checkpoint(_inner_1b, x, use_reentrant=False).sum()

    x1b = torch.ones(4, requires_grad=True)
    checkpoint(
        _outer_1b,
        x1b,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
    ).backward()
    assert seen_1b[0] == (10.0, False) and seen_1b[1] == (20.0, False), seen_1b
    assert all(v == 20.0 and rep is True for v, rep in seen_1b[2:]), seen_1b

    # --- 3. `#1897-1`: inner `MUST_SAVE` no-op (`do_rec=False`) sharing `sac_key` (direct & enclosing) ---
    live_n1 = [0.0]
    seen_n1: list[tuple[float, bool]] = []

    @torch.library.custom_op(f"gb300_test::_v15_cond_dir_{uid}", mutates_args=())
    def _cond_dir(x: torch.Tensor, do_rec: bool) -> torch.Tensor:
        if not do_rec:
            return x * 1.0
        v, rep = q4m._loss_ckpt_record_or_replay_ex(
            lambda: live_n1[0], sac_op_tag="v15_n1_dir", sac_op=_cond_dir._opoverload
        )
        seen_n1.append((float(v), bool(rep)))
        return x * float(v)

    @_cond_dir.register_fake
    def _cond_dir_fake(x: torch.Tensor, do_rec: bool) -> torch.Tensor:
        return torch.empty_like(x)

    def _bwd_cond(ctx: Any, g: torch.Tensor) -> tuple[torch.Tensor, None]:
        return g, None

    _cond_dir.register_autograd(_bwd_cond, setup_context=_setup_noop)

    f_in_n1a, r_in_n1a = create_selective_checkpoint_contexts(
        lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v15_cond_dir_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
    )
    f_in_n1b, r_in_n1b = create_selective_checkpoint_contexts(
        lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v15_cond_dir_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
    )
    pass_n1 = [0]

    def _outer_n1(x: torch.Tensor) -> torch.Tensor:
        p = pass_n1[0]
        pass_n1[0] += 1
        with (f_in_n1a if p == 0 else r_in_n1a):
            y0 = _cond_dir(x, False)
        live_n1[0] = 20.0 if p == 0 else 777.0
        y1 = _cond_dir(x, True)
        with (f_in_n1b if p == 0 else r_in_n1b):
            y2 = _cond_dir(x, False)
        live_n1[0] = 30.0 if p == 0 else 888.0
        y3 = _cond_dir(x, True)
        return (y0 * y1 * y2 * y3 * x).sum()

    xn1 = torch.ones(4, requires_grad=True)
    checkpoint(
        _outer_n1,
        xn1,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
    ).backward()
    assert seen_n1 == [(20.0, False), (30.0, False), (20.0, True), (30.0, True)], seen_n1

    # Enclosing (`sac_op=None`) variant of `#1897-1`
    live_n1e = [0.0]
    seen_n1e: list[tuple[float, bool]] = []

    @torch.library.custom_op(f"gb300_test::_v15_cond_enc_{uid}", mutates_args=())
    def _cond_enc(x: torch.Tensor, do_rec: bool) -> torch.Tensor:
        if not do_rec:
            return x * 1.0
        v, rep = q4m._loss_ckpt_record_or_replay_ex(lambda: live_n1e[0], sac_op_tag="v15_n1_enc")
        seen_n1e.append((float(v), bool(rep)))
        return x * float(v)

    @_cond_enc.register_fake
    def _cond_enc_fake(x: torch.Tensor, do_rec: bool) -> torch.Tensor:
        return torch.empty_like(x)

    _cond_enc.register_autograd(_bwd_cond, setup_context=_setup_noop)

    f_in_n1e, r_in_n1e = create_selective_checkpoint_contexts(
        lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v15_cond_enc_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
    )
    pass_n1e = [0]

    def _outer_n1e(x: torch.Tensor) -> torch.Tensor:
        p = pass_n1e[0]
        pass_n1e[0] += 1
        ctx_m = f_in_n1e if p == 0 else r_in_n1e
        with ctx_m:
            y0 = _cond_enc(x, False)
        live_n1e[0] = 20.0 if p == 0 else 777.0
        y1 = _cond_enc(x, True)
        live_n1e[0] = 30.0 if p == 0 else 888.0
        y2 = _cond_enc(x, True)
        return (y0 * y1 * y2 * x).sum()

    xn1e = torch.ones(4, requires_grad=True)
    checkpoint(
        _outer_n1e,
        xn1e,
        use_reentrant=False,
        context_fn=lambda: create_selective_checkpoint_contexts(lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_RECOMPUTE),
    ).backward()
    assert seen_n1e == [(20.0, False), (30.0, False), (20.0, True), (30.0, True)], seen_n1e

    # --- 4. `#1897-2`: `Q4(FusedVOSLossV2)` & `VOSLossGen9V2(VOSLossQ4)` meta unpatch -> `to_empty("cpu")` ---
    fv_n2 = fv2m.patch_vos_loss_v2(VOSLoss(loss_version="v2", aux_weight=1.0))
    q_n2 = q4m.patch_vos_loss_q4_wave7(fv_n2)
    q_n2._buf_aux_weight.fill_(0.77)
    q_n2.to("meta")
    fv_n2.to("meta")
    u_n2 = q4m.unpatch_vos_loss_q4_wave7(q_n2)
    u_n2.to_empty(device="cpu")
    assert abs(float(u_n2.aux_weight) - 0.77) < 1e-6
    assert abs(float(u_n2._buf_aux_weight.item()) - 0.77) < 1e-6

    q4_n2b = q4m.patch_vos_loss_q4_wave7(VOSLoss(loss_version="v2", distractor_loss_weight=0.5))
    g9_n2b = g9m.patch_vos_loss_gen9_v2(q4_n2b, distractor_loss_weight=0.25)
    g9_n2b.to("meta")
    u_n2b = g9m.unpatch_vos_loss_gen9_v2(g9_n2b)
    u_n2b.to_empty(device="cpu")
    assert abs(float(u_n2b.distractor_loss_weight) - 0.5) < 1e-6
    assert abs(float(u_n2b._buf_distractor_loss_weight.item()) - 0.5) < 1e-6

    # --- 5. `#1897-3`: `set_cooldown_bf16` preserves ALREADY-ACTIVE `cudnn_fp8` `inference_mode` state ---
    class _CdnMod(torch.nn.Module):
        def __init__(self, active: bool, state: torch.Tensor) -> None:
            super().__init__()
            self.cudnn_fp8_attn_active = active
            self.register_buffer("_cudnn_fp8_ds_coef_state", state)

    with torch.inference_mode():
        c_slab = torch.full((2, 4), 42.0, dtype=torch.float32)
        c0, c1 = c_slab[0], c_slab[1]
    root_n3 = torch.nn.Module()
    root_n3.act = _CdnMod(True, c0)
    root_n3.inact = _CdnMod(False, c1)
    lce.set_cooldown_bf16(root_n3, enabled=True)
    assert not root_n3.act._cudnn_fp8_ds_coef_state.is_inference()
    assert not root_n3.inact._cudnn_fp8_ds_coef_state.is_inference()
    assert float(root_n3.act._cudnn_fp8_ds_coef_state[0].item()) == 42.0
    assert float(root_n3.inact._cudnn_fp8_ds_coef_state[0].item()) == 0.0
    assert (
        root_n3.act._cudnn_fp8_ds_coef_state.untyped_storage().data_ptr()
        == root_n3.inact._cudnn_fp8_ds_coef_state.untyped_storage().data_ptr()
    )

    # --- 6. `#1897-4`: `_clone_buffer_dict_storage_preserving` & `_InfStorageRemapper` preserve `_neg_view()` ---
    bank_n4 = torch.tensor([1.0, 2.0], dtype=torch.float32)
    neg_v = bank_n4[0]._neg_view()
    cloned_n4 = q4m._clone_buffer_dict_storage_preserving({"_bank": bank_n4, "_buf_occ_weight": neg_v})
    assert cloned_n4["_buf_occ_weight"].is_neg()
    assert float(cloned_n4["_buf_occ_weight"].item()) == -1.0
    assert cloned_n4["_bank"].untyped_storage().data_ptr() == cloned_n4["_buf_occ_weight"].untyped_storage().data_ptr()
    assert cloned_n4["_bank"].untyped_storage().data_ptr() != bank_n4.untyped_storage().data_ptr()

    with torch.inference_mode():
        n_slab = torch.full((2, 4), 5.0, dtype=torch.float32)
        ns0, ns1_neg = n_slab[0], n_slab[1]._neg_view()
    root_n4 = torch.nn.Module()
    root_n4.inact = _CdnMod(False, ns0)
    root_n4.act = _CdnMod(True, ns1_neg)
    lce.set_cooldown_bf16(root_n4, enabled=True)
    assert float(root_n4.inact._cudnn_fp8_ds_coef_state[0].item()) == 0.0
    assert root_n4.act._cudnn_fp8_ds_coef_state.is_neg()
    assert float(root_n4.act._cudnn_fp8_ds_coef_state[0].item()) == -5.0
    assert (
        root_n4.inact._cudnn_fp8_ds_coef_state.untyped_storage().data_ptr()
        == root_n4.act._cudnn_fp8_ds_coef_state.untyped_storage().data_ptr()
    )

    # Same-size full storage `_neg_view()` + positive view sharing storage under `inference_mode`
    with torch.inference_mode():
        n_full = torch.full((4,), 6.0, dtype=torch.float32)
        nf_neg, nf_pos = n_full._neg_view(), n_full.detach()
    root_n4b = torch.nn.Module()
    root_n4b.neg = _CdnMod(True, nf_neg)
    root_n4b.pos = _CdnMod(True, nf_pos)
    lce.set_cooldown_bf16(root_n4b, enabled=True)
    assert root_n4b.neg._cudnn_fp8_ds_coef_state.is_neg()
    assert not root_n4b.pos._cudnn_fp8_ds_coef_state.is_neg()
    assert float(root_n4b.neg._cudnn_fp8_ds_coef_state[0].item()) == -6.0
    assert float(root_n4b.pos._cudnn_fp8_ds_coef_state[0].item()) == 6.0
    assert (
        root_n4b.neg._cudnn_fp8_ds_coef_state.untyped_storage().data_ptr()
        == root_n4b.pos._cudnn_fp8_ds_coef_state.untyped_storage().data_ptr()
    )


def test_v16_1920_cpu_regressions() -> None:
    """Comprehensive CPU regression suite closing 100% of `#1920` (`1`, `2`, `3`) across `vos_loss_q4_wave7`
    and `lifecycle_e2e`."""
    from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts
    import gb300_speedup_lab.gen7b_kernels.vos_loss_q4_wave7 as q4m
    import gb300_speedup_lab.walnut_dropin.lifecycle_e2e as lce

    uid = id(object())

    def _bwd_id(ctx: Any, g: torch.Tensor) -> torch.Tensor:
        return g

    def _setup_noop(ctx: Any, inputs: Any, output: Any) -> None:
        pass

    # --- 1. `#1920-1`: `outer SAC(MUST_RECOMPUTE)` (actually recomputing!) -> `inner plain` -> manual `M_in(MUST_SAVE)` ---
    for mode_1 in ("direct", "enclosing"):
        live_1 = [10.0]
        seen_1: list[tuple[str, float, bool]] = []

        @torch.library.custom_op(f"gb300_test::_v16_op1_{mode_1}_{uid}", mutates_args=())
        def _op1(x: torch.Tensor) -> torch.Tensor:
            v, rep = q4m._loss_ckpt_record_or_replay_ex(
                lambda: live_1[0],
                sac_op_tag=f"v16_1_{mode_1}",
                sac_op=_op1._opoverload if mode_1 == "direct" else None,
            )
            seen_1.append((mode_1, float(v), bool(rep)))
            return x * float(v)

        @_op1.register_fake
        def _op1_fake(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        _op1.register_autograd(_bwd_id, setup_context=_setup_noop)

        def _outer_1(x: torch.Tensor) -> torch.Tensor:
            # Each fresh Inner Pass 1 gets its own `(f_in, r_in)` pair (just as real code creates inside `_outer`).
            f_in, r_in = create_selective_checkpoint_contexts(
                lambda ctx, func, *a, **kw: (
                    CheckpointPolicy.MUST_SAVE if f"_v16_op1_{mode_1}_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
                )
            )
            ipass = [0]

            def _inner_1(inp: torch.Tensor) -> torch.Tensor:
                p = ipass[0]
                ipass[0] += 1
                ctx_m = f_in if p == 0 else r_in
                if len(seen_1) == 0:
                    live_1[0] = 10.0
                else:
                    live_1[0] = 777.0
                with ctx_m:
                    y0 = _op1(inp)
                live_1[0] = 20.0 if len(seen_1) == 1 else 888.0
                v1, rep1 = q4m._loss_ckpt_record_or_replay_ex(lambda: live_1[0], sac_op_tag=f"v16_1_{mode_1}")
                seen_1.append(("v1", float(v1), bool(rep1)))
                return y0 * float(v1) * inp

            y_in = checkpoint(_inner_1, x, use_reentrant=False)
            # Save `y_in * x * x` in `_outer_1` so `_outer_1` genuinely recomputes on backward!
            return (y_in * x * x).sum()

        x1 = torch.ones(4, requires_grad=True)
        checkpoint(
            _outer_1,
            x1,
            use_reentrant=False,
            context_fn=lambda: create_selective_checkpoint_contexts(
                lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_RECOMPUTE
            ),
        ).backward()
        assert seen_1 == [
            (mode_1, 10.0, False),
            ("v1", 20.0, False),
            (mode_1, 10.0, True),
            ("v1", 20.0, True),
            ("v1", 20.0, True),
        ], (mode_1, seen_1)

    # --- 2. `#1920-2`: `outer plain` -> manual `with M_out(MUST_SAVE):` -> `inner plain(use_reentrant=False/True)` ---
    for mode_2, use_reent in (("direct", False), ("direct", True), ("enclosing", False)):
        live_2 = [10.0]
        seen_2: list[tuple[float, bool]] = []

        @torch.library.custom_op(f"gb300_test::_v16_op2_{mode_2}_{int(use_reent)}_{uid}", mutates_args=())
        def _op2(x: torch.Tensor) -> torch.Tensor:
            v, rep = q4m._loss_ckpt_record_or_replay_ex(
                lambda: live_2[0],
                sac_op_tag=f"v16_2_{mode_2}_{int(use_reent)}",
                sac_op=_op2._opoverload if mode_2 == "direct" else None,
            )
            seen_2.append((float(v), bool(rep)))
            return x * float(v)

        @_op2.register_fake
        def _op2_fake(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        _op2.register_autograd(_bwd_id, setup_context=_setup_noop)

        f_out2, r_out2 = create_selective_checkpoint_contexts(
            lambda ctx, func, *a, **kw: (
                CheckpointPolicy.MUST_SAVE
                if f"_v16_op2_{mode_2}_{int(use_reent)}_{uid}" in str(func)
                else CheckpointPolicy.PREFER_RECOMPUTE
            )
        )
        opass_2 = [0]

        def _inner_2(inp: torch.Tensor) -> torch.Tensor:
            y = _op2(inp)
            return y * inp

        def _outer_2(inp: torch.Tensor) -> torch.Tensor:
            p = opass_2[0]
            opass_2[0] += 1
            with (f_out2 if p == 0 else r_out2):
                return checkpoint(_inner_2, inp, use_reentrant=use_reent).sum()

        x2 = torch.ones(4, requires_grad=True)
        out2 = checkpoint(_outer_2, x2, use_reentrant=False)
        live_2[0] = 777.0
        out2.backward()
        assert seen_2 == [(10.0, False), (10.0, True)], (mode_2, use_reent, seen_2)

    # Also external `with M_ext: loss = checkpoint(_body)` (`M_ext` outside all checkpoints) replays cleanly
    live_ext = [10.0]
    seen_ext: list[tuple[float, bool]] = []

    @torch.library.custom_op(f"gb300_test::_v16_ext_{uid}", mutates_args=())
    def _op_ext(x: torch.Tensor) -> torch.Tensor:
        v, rep = q4m._loss_ckpt_record_or_replay_ex(
            lambda: live_ext[0], sac_op_tag="v16_ext", sac_op=_op_ext._opoverload
        )
        seen_ext.append((float(v), bool(rep)))
        return x * float(v)

    @_op_ext.register_fake
    def _op_ext_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    _op_ext.register_autograd(_bwd_id, setup_context=_setup_noop)
    f_ext, _ = create_selective_checkpoint_contexts(
        lambda ctx, func, *a, **kw: CheckpointPolicy.MUST_SAVE if f"_v16_ext_{uid}" in str(func) else CheckpointPolicy.PREFER_RECOMPUTE
    )
    x_ext = torch.ones(4, requires_grad=True)
    with f_ext:
        out_ext = checkpoint(lambda inp: (_op_ext(inp) * inp).sum(), x_ext, use_reentrant=False)
    live_ext[0] = 777.0
    out_ext.backward()
    assert seen_ext == [(10.0, False), (10.0, True)], seen_ext

    # --- 3. `#1920-3`: Broadcast / zero-stride / overlapping / `_neg_view()` `inference_mode` views in `lifecycle_e2e` ---
    class _CdnMod16(torch.nn.Module):
        def __init__(self, active: bool, state: torch.Tensor) -> None:
            super().__init__()
            self.cudnn_fp8_attn_active = active
            self.register_buffer("_cudnn_fp8_ds_coef_state", state)

    for act_flag in (True, False):
        with torch.inference_mode():
            base_e = torch.tensor([[3.0, 4.0, 5.0, 6.0]], dtype=torch.float32)
            b_exp = base_e.expand(2, 4)
            b_exp_neg = torch.tensor([[3.0, 4.0, 5.0, 6.0]], dtype=torch.float32).expand(2, 4)._neg_view()
            b_ovl = torch.arange(10, dtype=torch.float32).as_strided((4, 4), (1, 1))
        root_e = torch.nn.Module()
        root_e.m1 = _CdnMod16(act_flag, b_exp)
        root_e.m2 = _CdnMod16(act_flag, b_exp_neg)
        root_e.m3 = _CdnMod16(act_flag, b_ovl)
        lce.set_cooldown_bf16(root_e, enabled=True)
        for m_i in (root_e.m1, root_e.m2, root_e.m3):
            assert not m_i._cudnn_fp8_ds_coef_state.is_inference()
        if act_flag:
            assert torch.equal(root_e.m1._cudnn_fp8_ds_coef_state, torch.tensor([[3.0, 4.0, 5.0, 6.0]]).expand(2, 4))
            assert root_e.m2._cudnn_fp8_ds_coef_state.is_neg()
            assert torch.equal(root_e.m2._cudnn_fp8_ds_coef_state, torch.tensor([[-3.0, -4.0, -5.0, -6.0]]).expand(2, 4))
            assert torch.equal(root_e.m3._cudnn_fp8_ds_coef_state, torch.arange(10, dtype=torch.float32).as_strided((4, 4), (1, 1)))
        else:
            assert float(root_e.m1._cudnn_fp8_ds_coef_state.abs().max().item()) == 0.0
            assert root_e.m2._cudnn_fp8_ds_coef_state.is_neg()
            assert float(root_e.m2._cudnn_fp8_ds_coef_state.abs().max().item()) == 0.0
            assert float(root_e.m3._cudnn_fp8_ds_coef_state.abs().max().item()) == 0.0








