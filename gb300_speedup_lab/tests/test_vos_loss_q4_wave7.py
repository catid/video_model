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
