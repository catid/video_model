#!/usr/bin/env python3
"""Thorough CPU + optional GPU test suite for Track G24-C (`U1 + U2 + U8`)."""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

_TEST_FILE = Path(__file__).resolve()
_LAB_DIR = _TEST_FILE.parents[1]
_REPO_DIR = _LAB_DIR.parents[1]
for _p in (str(_REPO_DIR), str(_REPO_DIR / "b300_400m_scratch" / "src"), str(_LAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import g24_u2_hyena_temporal_decouple as g24c  # noqa: E402

_CACHE_SCRATCH_ROOT = Path("/home/catid/gb300_runs/alf_128m/cache/tmp_g24c_tests")


def _make_temp_worktree(apply_full_stack: bool) -> Path:
    """Extract a zero-`.git`-touching scratch tree under `/home/.../cache/` via `git archive | tar` and apply patches."""
    _CACHE_SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    wt_dir = _CACHE_SCRATCH_ROOT / f"archive_{'stack' if apply_full_stack else 'solo'}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    wt_dir.mkdir(parents=True, exist_ok=True)
    p_arch = subprocess.Popen(
        ["git", "-C", str(_REPO_DIR), "archive", "HEAD", "b300_400m_scratch"],
        stdout=subprocess.PIPE,
    )
    p_tar = subprocess.Popen(["tar", "-x", "-C", str(wt_dir)], stdin=p_arch.stdout)
    assert p_arch.stdout is not None
    p_arch.stdout.close()
    rc_tar = p_tar.wait()
    rc_arch = p_arch.wait()
    assert rc_tar == 0 and rc_arch == 0, f"git archive | tar failed: arch={rc_arch}, tar={rc_tar}"

    patches = (*g24c.PATCH_STACK, g24c.PATCH_NAME) if apply_full_stack else (g24c.PATCH_NAME,)
    modified: dict[str, None] = {}
    for pname in patches:
        ppath = _LAB_DIR / pname
        assert ppath.is_file(), f"Missing patch file: {ppath}"
        extra = ["--whitespace=error"] if pname == g24c.PATCH_NAME and not apply_full_stack else []
        numstat = subprocess.run(
            ["git", "-C", str(wt_dir), "apply", "--numstat", str(ppath)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for line in numstat.splitlines():
            if "\t" in line:
                modified[line.split("\t", 2)[2]] = None
        subprocess.run(
            ["git", "-C", str(wt_dir), "apply", "--check", *extra, str(ppath)],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "-C", str(wt_dir), "apply", *extra, str(ppath)],
            check=True,
            capture_output=True,
            text=True,
        )
    (wt_dir / ".g24c_modified_files.txt").write_text("\n".join(modified.keys()) + "\n", encoding="utf-8")
    return wt_dir


def _remove_temp_worktree(wt_dir: Path) -> None:
    if wt_dir.exists():
        shutil.rmtree(wt_dir, ignore_errors=True)


def _make_color_coded_t8_batch(
    dev: torch.device,
    *,
    b: int = 2,
    t: int = 8,
    h: int = 32,
    w: int = 32,
    with_aux_masks: bool = True,
) -> Any:
    """Each input frame `t_i` carries distinct RGB values `(t_i + 1) * 10` so any static frame clamp is exact-detectable."""
    from second_opt.vos.data import VOSBatch

    frames = torch.zeros((b, t, 3, h, w), dtype=torch.float32, device=dev)
    masks = torch.zeros((b, t, 1, h, w), dtype=torch.float32, device=dev)
    for ti in range(t):
        frames[:, ti, 0, :, :] = float((ti + 1) * 10)
        frames[:, ti, 1, :, :] = float((ti + 1) * 3)
        frames[:, ti, 2, :, :] = float(100 - ti * 5)
        y0 = 4 + ti
        x0 = 6 + ti
        masks[:, ti, 0, y0 : y0 + 10, x0 : x0 + 10] = 1.0
    valid = torch.ones((b, t), dtype=torch.bool, device=dev)
    present = masks.sum(dim=(2, 3, 4)) > 0.5
    ign = torch.zeros((b, t, 1, h, w), dtype=torch.bool, device=dev) if with_aux_masks else None
    dist = torch.zeros((b, t, 1, h, w), dtype=torch.bool, device=dev) if with_aux_masks else None
    if ign is not None and dist is not None:
        ign[:, :, 0, 0:3, 0:3] = True
        dist[:, :, 0, h - 4 : h, w - 4 : w] = True
    return VOSBatch(
        frames=frames,
        prompt_mask=masks[:, 0].clone(),
        target_masks=masks,
        valid_frame_mask=valid,
        present_mask=present,
        ignore_pixel_mask=ign,
        sample_weights=torch.ones((b,), dtype=torch.float32, device=dev),
        dataset_ids=torch.zeros((b,), dtype=torch.int64, device=dev),
        is_pad=None,
        distractor_mask=dist,
    )


# =============================================================================
# 1. Patch Hygiene & Standalone + Full 6-Patch Stack Compatibility
# =============================================================================


def test_patch_hygiene_and_standalone_plus_6patch_stack_apply() -> None:
    """Verify 0 proprietary deps and clean `git apply` standalone AND stacked after G18->G19->G20->G22->G23."""
    forbidden = (
        "subquadratic_ops_torch",
        "apache_tvm_ffi",
        "tvm_ffi",
        "import warp",
        "from warp",
        "import quack",
        "from quack",
        "import sam3",
        "from sam3",
    )
    shas = g24c.files_sha256()
    assert set(shas.keys()) == set(g24c.TOUCHED)
    for rel in ("g24_u2_hyena_temporal_decouple.py", "g24_u2_hyena_temporal_decouple_upstream.patch"):
        txt = (_LAB_DIR / rel).read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Forbidden token {bad!r} found in {rel}"

    for full_stack in (False, True):
        wt = _make_temp_worktree(apply_full_stack=full_stack)
        try:
            st = (wt / ".g24c_modified_files.txt").read_text(encoding="utf-8").splitlines()
            assert "b300_400m_scratch/src/second_opt/vos/hyena_nd.py" in st
            assert "b300_400m_scratch/src/second_opt/vos/attention_3d.py" in st
            assert "b300_400m_scratch/src/second_opt/vos/data.py" in st
            assert "b300_400m_scratch/src/second_opt/vos/models.py" in st
            assert "b300_400m_scratch/src/second_opt/vos/synthetic_t16.py" in st
            assert "b300_400m_scratch/src/second_opt/vos/train_vos.py" in st
        finally:
            _remove_temp_worktree(wt)


# =============================================================================
# 2. U2 — Temporal SIREN Decoupling & Exact Step-0/Step-1 Fork Parity
# =============================================================================


def test_u2_temporal_siren_spatial_invariance_and_step0_fork_parity() -> None:
    """Verify U2 decouples TemporalKernel1D from spatial HxW and achieves 0.0 step-0 parity across 512->1024 & T=16->24."""
    from second_opt.vos.hyena_nd import HyenaND3D

    # 1. Baseline diagnosis: stock coupled HyenaND3D suffers >100% rel_L2 temporal kernel jump from 512^2 -> 1024^2
    torch.manual_seed(1234)
    h_512_coupled = HyenaND3D(
        d_model=64,
        l_cache=(16, 32, 32),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=16,
        film_mode="none",
        backend="pytorch",
    )
    torch.manual_seed(1234)
    h_1024_coupled = HyenaND3D(
        d_model=64,
        l_cache=(16, 64, 64),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=16,
        film_mode="none",
        backend="pytorch",
    )
    h_1024_coupled.load_state_dict(h_512_coupled.state_dict(), strict=True)
    assert h_512_coupled.temporal_kernel is not None and h_1024_coupled.temporal_kernel is not None
    kt_512_old = h_512_coupled.temporal_kernel(24).detach()
    kt_1024_old = h_1024_coupled.temporal_kernel(24).detach()
    rel_jump_old = float((kt_1024_old - kt_512_old).norm() / kt_512_old.norm())
    assert rel_jump_old > 1.0, f"Expected >100% temporal SIREN jump without U2, got {rel_jump_old:.4f}"

    # 2. With U2 `temporal_decouple=True`: TemporalKernel1D is 100% invariant to spatial (32x32 vs 64x64)!
    g24c.set_hyena_module_base_geometry(
        h_512_coupled, (16, 32, 32), temporal_decouple=True, rescale_fresh_init=True
    )
    torch.manual_seed(1234)
    h_1024_dec = HyenaND3D(
        d_model=64,
        l_cache=(16, 64, 64),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=16,
        film_mode="none",
        backend="pytorch",
    )
    g24c.set_hyena_module_base_geometry(
        h_1024_dec, (16, 64, 64), temporal_decouple=True, rescale_fresh_init=True
    )
    assert h_512_coupled.temporal_kernel.omega_0_max == pytest.approx(12.827586206896552)
    assert h_1024_dec.temporal_kernel.omega_0_max == pytest.approx(12.827586206896552)
    assert h_512_coupled.temporal_kernel.pos_linear.weight._lr_scale == pytest.approx(
        h_1024_dec.temporal_kernel.pos_linear.weight._lr_scale
    )
    for t_eval in (8, 16, 24, 32):
        kt_a = h_512_coupled.temporal_kernel(t_eval)
        kt_b = h_1024_dec.temporal_kernel(t_eval)
        assert float((kt_a - kt_b).abs().max().item()) == 0.0

    # 3. Full spatial + temporal HyenaND3D 0.0 exact step-0 fwd & bwd parity across (16,32,32) -> (24,64,64) resume
    torch.manual_seed(77)
    parent_h = HyenaND3D(
        d_model=32,
        l_cache=(16, 8, 8),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=8,
        film_mode="none",
        backend="pytorch",
    )
    g24c.set_hyena_module_base_geometry(parent_h, (16, 8, 8), temporal_decouple=True, rescale_fresh_init=True)
    # Perturb weights away from init to simulate mid-training fork state
    with torch.no_grad():
        for p in parent_h.parameters():
            p.add_(0.03 * torch.randn_like(p))
    parent_sd = copy.deepcopy(parent_h.state_dict())

    child_h = HyenaND3D(
        d_model=32,
        l_cache=(24, 16, 16),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=8,
        film_mode="none",
        backend="pytorch",
    )
    # Zero new state_dict keys!
    assert set(child_h.state_dict().keys()) == set(parent_sd.keys())
    # Warm eval cache (`torch.no_grad()` required for `use_eval_cache`) before geometry update
    child_h.eval()
    with torch.no_grad():
        _ = child_h(torch.randn(1, 6, 6, 6, 32))
    assert len(child_h._eval_filter_cache) > 0
    g24c.set_hyena_module_base_geometry(child_h, (16, 8, 8), temporal_decouple=True, rescale_fresh_init=False)
    assert len(child_h._eval_filter_cache) == 0
    child_h.load_state_dict(parent_sd, strict=True)
    parent_h.train()
    child_h.train()

    x_hi = torch.randn(2, 24, 16, 16, 32, requires_grad=True)
    x_hi_c = x_hi.detach().clone().requires_grad_(True)
    y_p = parent_h(x_hi)
    y_c = child_h(x_hi_c)
    assert float((y_p - y_c).abs().max().item()) == 0.0

    g_out = torch.randn_like(y_p)
    (y_p * g_out).sum().backward()
    (y_c * g_out).sum().backward()
    assert x_hi.grad is not None and x_hi_c.grad is not None
    assert float((x_hi.grad - x_hi_c.grad).abs().max().item()) == 0.0
    for (n1, p1), (n2, p2) in zip(parent_h.named_parameters(), child_h.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert float((p1.grad - p2.grad).abs().max().item()) == 0.0
        assert getattr(p1, "_lr_scale", None) == getattr(p2, "_lr_scale", None)


# =============================================================================
# 3. U1 — `rope_ref_hw` Persistence on `FlashAttention3D` (AsymKV) & `GDN2`
# =============================================================================


def test_u1_rope_ref_hw_parity_across_fa3d_asym_kv_and_gdn2_2d_rope() -> None:
    """Verify U1 eliminates the 2.03x RoPE jump on BOTH FlashAttention3D (incl. AsymKV) AND GDN2 (`use_2d_rope`)."""
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.gdn2 import FrameChunkGatedDeltaNet2

    with g24c.patch_rope_cache_mixin_2d_refresh():
        # 1. FlashAttention3D with AsymKV pooling: (16, 32, 32) parent vs (24, 64, 64) child
        torch.manual_seed(91)
        fa_parent = FlashAttention3D(
            d_model=64,
            head_dim=32,
            default_grid_thw=(16, 32, 32),
            fov_norm_rope=True,
            rope_ref_hw=(32, 32),
            asym_kv_pool=True,
            asym_kv_min_hw=8,
            backend="pytorch",
        )
        fa_bad = FlashAttention3D(
            d_model=64,
            head_dim=32,
            default_grid_thw=(24, 64, 64),
            fov_norm_rope=True,
            asym_kv_pool=True,
            asym_kv_min_hw=8,
            backend="pytorch",
        )
        fa_bad.load_state_dict(fa_parent.state_dict(), strict=True)

        fa_good = copy.deepcopy(fa_bad)
        fa_good.set_fov_norm_rope(True, ref_hw=(32, 32))

        x_fa = torch.randn(1, 4 + 6 * 16 * 16, 64)
        y_ref = fa_parent(x_fa, grid_thw=(6, 16, 16), n_prefix_tokens=4)
        y_bad = fa_bad(x_fa, grid_thw=(6, 16, 16), n_prefix_tokens=4)
        y_good = fa_good(x_fa, grid_thw=(6, 16, 16), n_prefix_tokens=4)
        assert float((y_ref - y_bad).abs().max().item()) > 1e-2
        assert float((y_ref - y_good).abs().max().item()) == 0.0

        # Also check exact default-grid `_default_rope_cos` refresh at `(24, 64, 64)`!
        cos_p, sin_p = fa_parent._get_rope((24, 64, 64), torch.device("cpu"))
        cos_b, _ = fa_bad._get_rope((24, 64, 64), torch.device("cpu"))
        cos_g, sin_g = fa_good._get_rope((24, 64, 64), torch.device("cpu"))
        assert float((cos_p - cos_b).abs().max().item()) > 1.9
        assert float((cos_p - cos_g).abs().max().item()) == 0.0
        assert float((sin_p - sin_g).abs().max().item()) == 0.0

        # 2. FrameChunkGatedDeltaNet2 (`use_2d_rope=True`, NO `use_3d_rope` attr!):
        # Without our `_RoPECacheMixin.set_fov_norm_rope` fix, `_default_rope_cos` at `default_grid_thw` stayed stale!
        torch.manual_seed(92)
        gdn_parent = FrameChunkGatedDeltaNet2(
            d_model=64,
            head_dim=32,
            default_grid_thw=(4, 8, 8),
            fov_norm_rope=True,
            rope_ref_hw=(8, 8),
            backend="pytorch",
            use_gluon_gdn2=False,
        )
        gdn_child = FrameChunkGatedDeltaNet2(
            d_model=64,
            head_dim=32,
            default_grid_thw=(6, 16, 16),
            fov_norm_rope=True,
            backend="pytorch",
            use_gluon_gdn2=False,
        )
        gdn_child.load_state_dict(gdn_parent.state_dict(), strict=True)
        gdn_child.set_fov_norm_rope(True, ref_hw=(8, 8))
        x_gdn = torch.randn(1, 6, 16, 16, 64)
        yg_ref = gdn_parent(x_gdn)
        yg_child = gdn_child(x_gdn)
        assert float((yg_ref - yg_child).abs().max().item()) == 0.0


# =============================================================================
# 4. Legacy `strict=True` Checkpoint Compatibility & Stacked Worktree E2E Fork
# =============================================================================


def test_legacy_ckpt_strict_load_and_stacked_worktree_fork_resume() -> None:
    """Verify legacy A1/A5/A6 `strict=True` 0.0 drift AND stacked 6-patch worktree 512->1024 + T16->T24 fork resume."""
    from second_opt.vos.models import build_vos_model

    # Part A: Unpatched main-tree drop-in restoring a simulated legacy checkpoint (NO G24-C keys in model_config!)
    torch.manual_seed(404)
    legacy_parent = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
        t_len=4,
        img_size=64,
        hyena_backend="pytorch",
        fov_norm_rope=True,
    )
    with torch.no_grad():
        for p in legacy_parent.parameters():
            p.add_(0.02 * torch.randn_like(p))
    legacy_cfg_dict = legacy_parent.config.to_dict()
    for new_k in ("rope_ref_hw", "hyena_base_l_cache", "hyena_base_omega_0_max", "hyena_temporal_decouple"):
        legacy_cfg_dict.pop(new_k, None)
    legacy_ckpt = {
        "model_config": legacy_cfg_dict,
        "model_state_dict": copy.deepcopy(legacy_parent.state_dict()),
    }

    # Build resumed model at 2x spatial (128 vs 64) and 1.5x temporal (T=6 vs T=4)
    resumed_dropin = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
        t_len=6,
        img_size=128,
        hyena_backend="pytorch",
        fov_norm_rope=True,
    )
    assert set(resumed_dropin.state_dict().keys()) == set(legacy_ckpt["model_state_dict"].keys())
    rep = g24c.restore_checkpoint_strict(resumed_dropin, legacy_ckpt)
    assert rep["hyena_temporal_decouple"] is False  # Legacy shared_omega_0_max preserved!
    assert rep["rope_ref_hw"] == (4, 4)
    assert rep["hyena_base_l_cache"] == (4, 4, 4)

    legacy_parent.eval()
    resumed_dropin.eval()
    frames = torch.randn(1, 6, 3, 128, 128)
    pmask = (torch.rand(1, 1, 128, 128) > 0.5).float()
    with torch.no_grad():
        out_leg = legacy_parent(frames, pmask)
        out_res = resumed_dropin(frames, pmask)
    assert float((out_leg["mask_logits"] - out_res["mask_logits"]).abs().max().item()) == 0.0
    if out_leg.get("occ_logits") is not None and out_res.get("occ_logits") is not None:
        assert float((out_leg["occ_logits"] - out_res["occ_logits"]).abs().max().item()) == 0.0

    # Part B: Execute patched `models.py` + `train_vos.py` inside the FULL 6-patch stacked worktree!
    wt = _make_temp_worktree(apply_full_stack=True)
    try:
        sub_code = r"""
import copy, json, os, sys
from pathlib import Path
import torch

wt = Path(sys.argv[1])
from second_opt.vos.models import (
    apply_checkpoint_coordinate_geometry,
    build_vos_model,
    infer_checkpoint_coordinate_kwargs,
    partition_vos_model,
)
from second_opt.vos.train_vos import build_vos_arg_parser, train_vos

# 1. CLI parser checks (--no-fov-norm-rope, --rope-ref-hw, --hyena-base-l-cache, --hyena-temporal-decouple)
ap = build_vos_arg_parser()
ns = ap.parse_args([
    "--run-name", "cli_check",
    "--no-fov-norm-rope",
    "--rope-ref-hw", "32,32",
    "--hyena-base-l-cache", "16,32,32",
    "--hyena-temporal-decouple",
])
assert ns.fov_norm_rope is False
assert ns.rope_ref_hw == "32,32"
assert ns.hyena_base_l_cache == "16,32,32"
assert ns.hyena_temporal_decouple is True

# 2. Patched build_vos_model with hyena_temporal_decouple=True: 64^2 vs 128^2 -> 0.0 diff temporal SIREN & 0.0 fork drift
torch.manual_seed(515)
m_birth = build_vos_model(
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
    t_len=4,
    img_size=64,
    hyena_backend="pytorch",
    fov_norm_rope=True,
    hyena_temporal_decouple=True,
)
assert m_birth.config.rope_ref_hw == (4, 4)
assert m_birth.config.hyena_base_l_cache == (4, 4, 4)
assert m_birth.config.hyena_temporal_decouple is True
with torch.no_grad():
    for p in m_birth.parameters():
        p.add_(0.015 * torch.randn_like(p))

saved_blob = {
    "model_config": m_birth.config.to_dict(),
    "model_state_dict": copy.deepcopy(m_birth.state_dict()),
}
inferred = infer_checkpoint_coordinate_kwargs(saved_blob)
m_fork = build_vos_model(
    "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
    t_len=6,
    img_size=128,
    hyena_backend="pytorch",
    **inferred,
)
assert set(m_fork.state_dict().keys()) == set(saved_blob["model_state_dict"].keys())
m_fork.load_state_dict(saved_blob["model_state_dict"], strict=True)

# Check partition & aux param groups match 100% (exact _lr_scale parity!)
pg_b = partition_vos_model(m_birth).build_vos_aux_param_groups(lr=1e-3)
pg_f = partition_vos_model(m_fork).build_vos_aux_param_groups(lr=1e-3)
assert len(pg_b) == len(pg_f)
for gb, gf in zip(pg_b, pg_f):
    assert gb["lr"] == gf["lr"] and gb["weight_decay"] == gf["weight_decay"] and len(gb["params"]) == len(gf["params"])

m_birth.train()
m_fork.train()
fr = torch.randn(1, 6, 3, 128, 128, requires_grad=True)
fr2 = fr.detach().clone().requires_grad_(True)
pm = (torch.rand(1, 1, 128, 128) > 0.5).float()
ob = m_birth(fr, pm)
of = m_fork(fr2, pm)
assert float((ob["mask_logits"] - of["mask_logits"]).abs().max().item()) == 0.0
g = torch.randn_like(ob["mask_logits"])
(ob["mask_logits"] * g).sum().backward()
(of["mask_logits"] * g).sum().backward()
assert float((fr.grad - fr2.grad).abs().max().item()) == 0.0
for (n1, p1), (n2, p2) in zip(m_birth.named_parameters(), m_fork.named_parameters()):
    assert n1 == n2
    if p1.grad is not None or p2.grad is not None:
        assert p1.grad is not None and p2.grad is not None
        assert float((p1.grad - p2.grad).abs().max().item()) == 0.0

# 3. End-to-end train_vos --save-fork-frac (64:4) -> --resume-from-fork (128:6) on CPU!
run_out = wt / "tmp_runs"
args_p = ap.parse_args([
    "--run-name", "fork_parent",
    "--synthetic-smoke",
    "--synthetic-h", "64",
    "--synthetic-w", "64",
    "--synthetic-t", "4",
    "--hyena-backend", "pytorch",
    "--dtype", "fp32",
    "--fov-norm-rope",
    "--hyena-temporal-decouple",
    "--micro-batch-size", "1",
    "--val-batch-size", "1",
    "--steps", "4",
    "--warmup-steps", "1",
    "--skip-init-eval",
    "--skip-final-eval",
    "--save-fork-frac", "0.50",
    "--output-dir", str(run_out),
])
args_p.model_preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb"
res_p = train_vos(args_p)
fork_dir = Path(res_p.summary_path).parent / "fork_step2"
assert (fork_dir / "model.pt").is_file()
assert (fork_dir / "fork_meta.json").is_file()
fmeta = json.loads((fork_dir / "fork_meta.json").read_text())
assert fmeta["rope_ref_hw"] == [4, 4]
assert fmeta["hyena_base_l_cache"] == [4, 4, 4]
assert fmeta["hyena_temporal_decouple"] is True

args_c = ap.parse_args([
    "--run-name", "fork_child",
    "--synthetic-smoke",
    "--synthetic-h", "128",
    "--synthetic-w", "128",
    "--synthetic-t", "6",
    "--prog-res-stages", "64:4:0.50,128:6:0.50",
    "--hyena-backend", "pytorch",
    "--dtype", "fp32",
    "--micro-batch-size", "1",
    "--val-batch-size", "1",
    "--steps", "4",
    "--warmup-steps", "1",
    "--skip-init-eval",
    "--skip-final-eval",
    "--resume-from-fork", str(fork_dir),
    "--save-checkpoint",
    "--output-dir", str(run_out),
])
args_c.model_preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb"
res_c = train_vos(args_c)
ckpt_paths = list(Path(res_c.summary_path).parent.glob("*.pt"))
assert len(ckpt_paths) >= 1
ckpt_c = torch.load(ckpt_paths[0], map_location="cpu", weights_only=True)
assert ckpt_c["model_config"]["rope_ref_hw"] == (4, 4) or ckpt_c["model_config"]["rope_ref_hw"] == [4, 4]
assert ckpt_c["model_config"]["hyena_base_l_cache"] == (4, 4, 4) or ckpt_c["model_config"]["hyena_base_l_cache"] == [4, 4, 4]
assert ckpt_c["model_config"]["hyena_temporal_decouple"] is True

# 4. [P1-3] Empty `fork_meta["model_config"] = {}` must fall back cleanly to `fork_dir / "model.pt"`!
fmeta_empty = dict(fmeta)
fmeta_empty["model_config"] = {}
(fork_dir / "fork_meta.json").write_text(json.dumps(fmeta_empty))
args_empty_fm = ap.parse_args([
    "--run-name", "fork_child_empty_fm",
    "--synthetic-smoke",
    "--synthetic-h", "128",
    "--synthetic-w", "128",
    "--synthetic-t", "6",
    "--hyena-backend", "pytorch",
    "--dtype", "fp32",
    "--micro-batch-size", "1",
    "--val-batch-size", "1",
    "--steps", "1",
    "--warmup-steps", "0",
    "--skip-init-eval",
    "--skip-final-eval",
    "--resume-from-fork", str(fork_dir),
    "--save-checkpoint",
    "--output-dir", str(run_out),
])
args_empty_fm.model_preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb"
res_efm = train_vos(args_empty_fm)
ckpt_efm = torch.load(next(Path(res_efm.summary_path).parent.glob("*.pt")), map_location="cpu", weights_only=True)
assert list(ckpt_efm["model_config"]["rope_ref_hw"]) == [4, 4]
assert list(ckpt_efm["model_config"]["hyena_base_l_cache"]) == [4, 4, 4]
assert ckpt_efm["model_config"]["hyena_temporal_decouple"] is True

# 5. [P2-1] FOV CLI override precedence:
#   (a) `--no-fov-norm-rope` overrides `--model-kwargs '{"fov_norm_rope": true}'` + ProgRes + donor `fov=True`
args_nofov = ap.parse_args([
    "--run-name", "fov_cli_wins",
    "--synthetic-smoke",
    "--synthetic-h", "128",
    "--synthetic-w", "128",
    "--synthetic-t", "6",
    "--prog-res-stages", "64:4:0.50,128:6:0.50",
    "--no-fov-norm-rope",
    "--model-kwargs", '{"fov_norm_rope": true}',
    "--resume-from-fork", str(fork_dir),
    "--hyena-backend", "pytorch",
    "--dtype", "fp32",
    "--micro-batch-size", "1",
    "--val-batch-size", "1",
    "--steps", "1",
    "--warmup-steps", "0",
    "--skip-init-eval",
    "--skip-final-eval",
    "--save-checkpoint",
    "--output-dir", str(run_out),
])
args_nofov.model_preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb"
res_nofov = train_vos(args_nofov)
sum_nofov = json.loads(Path(res_nofov.summary_path).read_text())
ckpt_nofov = torch.load(next(Path(res_nofov.summary_path).parent.glob("*.pt")), map_location="cpu", weights_only=True)
assert ckpt_nofov["model_config"]["fov_norm_rope"] is False
assert sum_nofov["training_config"]["fov_norm_rope"] is False

#   (b) Explicit `--model-kwargs '{"fov_norm_rope": false}'` (with `fov_norm_flag is None`) survives donor `fov=True`!
args_kwfov = ap.parse_args([
    "--run-name", "fov_kw_survives_donor",
    "--synthetic-smoke",
    "--synthetic-h", "128",
    "--synthetic-w", "128",
    "--synthetic-t", "6",
    "--model-kwargs", '{"fov_norm_rope": false}',
    "--resume-from-fork", str(fork_dir),
    "--hyena-backend", "pytorch",
    "--dtype", "fp32",
    "--micro-batch-size", "1",
    "--val-batch-size", "1",
    "--steps", "1",
    "--warmup-steps", "0",
    "--skip-init-eval",
    "--skip-final-eval",
    "--save-checkpoint",
    "--output-dir", str(run_out),
])
args_kwfov.model_preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb"
res_kwfov = train_vos(args_kwfov)
ckpt_kwfov = torch.load(next(Path(res_kwfov.summary_path).parent.glob("*.pt")), map_location="cpu", weights_only=True)
assert ckpt_kwfov["model_config"]["fov_norm_rope"] is False

# 6. [P2-2] `--hyena-base-omega-0-max <= 0` or `NaN` raises ValueError cleanly!
for bad_w in ("0.0", "-5.0", "nan"):
    args_badw = ap.parse_args([
        "--run-name", f"bad_omega_{bad_w}",
        "--synthetic-smoke",
        "--synthetic-h", "64",
        "--synthetic-w", "64",
        "--synthetic-t", "4",
        "--hyena-backend", "pytorch",
        "--hyena-base-omega-0-max", bad_w,
        "--steps", "1",
        "--output-dir", str(run_out),
    ])
    args_badw.model_preset = "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb"
    try:
        train_vos(args_badw)
        raise AssertionError(f"Expected ValueError for --hyena-base-omega-0-max={bad_w}")
    except ValueError:
        pass
print("SUBPROCESS_STACKED_E2E_OK")
"""
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = f"{wt / 'b300_400m_scratch' / 'src'}:{wt}:{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(
            [sys.executable, "-B", "-c", sub_code, str(wt)],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "SUBPROCESS_STACKED_E2E_OK" in proc.stdout
    finally:
        _remove_temp_worktree(wt)


# =============================================================================
# 5. U8 — Rank-Uniform `T=24/32` Gate & Non-Clamping `T=24/32` Synthesis
# =============================================================================


class _MockPrefetcher:
    def __init__(self, batch: Any, *, expose_static_t: bool = True) -> None:
        self._batch = batch
        self.calls = 0
        if expose_static_t:
            self.clip_t = int(batch.frames.shape[1])

    def next_batch(self) -> Any:
        self.calls += 1
        return self._batch


def test_u8_rank_uniform_horizon_gate_and_non_clamping_t24_t32() -> None:
    """Verify U8 prevents T=16 real-clip leaks into T=24/32 ranks AND eliminates static frame-7 clamps across all modes."""
    from second_opt.vos.synthetic_t16 import (
        MODE_CLEAN_LONG,
        MODE_CUT_REENTRY,
        MODE_DOUBLE_OCC_REAPPEAR,
        MODE_PINGPONG_CROSSING,
        SyntheticT16BatchAdapter,
        SyntheticT16Config,
        synthesize_long_horizon_clip_gpu,
    )

    dev = torch.device("cpu")
    b_t8 = _make_color_coded_t8_batch(dev, b=2, t=8, h=32, w=32)
    b_t6_donor = _make_color_coded_t8_batch(dev, b=2, t=6, h=32, w=32)
    b_t16_real = _make_color_coded_t8_batch(dev, b=2, t=16, h=32, w=32)
    b_t32_real = _make_color_coded_t8_batch(dev, b=2, t=32, h=32, w=32)

    # Capture stock IS_T16 (`target_t=16`) reference BEFORE installing U8 patch to prove 100% bit-exact T=16 preservation!
    stock_t16_by_mode: dict[int, torch.Tensor] = {}
    for m in (MODE_DOUBLE_OCC_REAPPEAR, MODE_PINGPONG_CROSSING, MODE_CUT_REENTRY, MODE_CLEAN_LONG):
        out_st = synthesize_long_horizon_clip_gpu(
            b_t8,
            config=SyntheticT16Config(force_mode=m),
            target_t=16,
            return_metadata=False,
            generator=torch.Generator(device=dev).manual_seed(900 + m),
        )
        stock_t16_by_mode[m] = out_st.frames.clone()

    with g24c.install_g24c_u8_synthetic_horizon_patch():
        # 1. `IS_T16` (`target_t=16`) stays 100.000% bit-exact!
        for m, ref_f in stock_t16_by_mode.items():
            out_now = synthesize_long_horizon_clip_gpu(
                b_t8,
                config=SyntheticT16Config(force_mode=m),
                target_t=16,
                return_metadata=False,
                generator=torch.Generator(device=dev).manual_seed(900 + m),
            )
            assert torch.equal(out_now.frames, ref_f), f"Mode {m} T=16 drifted from stock!"

        # 2. Rank-uniform T=24 & T=32 gate with T=16 real_t16_prefetcher (static `clip_t=16` probed BEFORE `_mix_gen`!)
        for rank in (0, 1, 2, 3):
            real_pref = _MockPrefetcher(b_t16_real, expose_static_t=True)
            t8_pref = _MockPrefetcher(b_t8, expose_static_t=True)
            adapter = SyntheticT16BatchAdapter(
                config="gen7_safe",
                real_t16_prefetcher=real_pref,
                real_t16_mix_prob=0.70,
                seed=42,
                rank=rank,
            )
            mix_state_before = adapter._mix_gen.get_state().clone()
            for tt in (24, 32):
                out_r = adapter.next_batch(t8_pref, target_hw=32, target_t=tt)
                assert out_r.frames.shape == (2, tt, 3, 32, 32)
                assert out_r.target_masks.shape == (2, tt, 1, 32, 32)
            # Static clip_t=16 < 24/32 gated BEFORE `_mix_gen` draw and BEFORE touching real_pref!
            assert real_pref.calls == 0
            assert torch.equal(adapter._mix_gen.get_state(), mix_state_before)
            # At target_t=16, real_pref IS eligible again!
            out_16 = adapter.next_batch(t8_pref, target_hw=32, target_t=16)
            assert out_16.frames.shape == (2, 16, 3, 32, 32)

        # 3. Dynamic fallback when mock prefetcher omits static `.clip_t`, plus native T=32 real clip truncation to T=24
        dyn_real_pref = _MockPrefetcher(b_t16_real, expose_static_t=False)
        t8_pref2 = _MockPrefetcher(b_t8, expose_static_t=True)
        dyn_adapter = SyntheticT16BatchAdapter(
            config="gen7_safe",
            real_t16_prefetcher=dyn_real_pref,
            real_t16_mix_prob=1.0,
            seed=7,
            rank=0,
        )
        out_dyn = dyn_adapter.next_batch(t8_pref2, target_hw=32, target_t=24)
        assert out_dyn.frames.shape == (2, 24, 3, 32, 32)
        assert dyn_adapter._inferred_real_clip_t == 16
        with pytest.raises(ValueError, match="target_t=24"):
            dyn_adapter.next_batch(None, target_hw=32, target_t=24)

        long_real_pref = _MockPrefetcher(b_t32_real, expose_static_t=True)
        long_adapter = SyntheticT16BatchAdapter(
            config="gen7_safe",
            real_t16_prefetcher=long_real_pref,
            real_t16_mix_prob=1.0,
            seed=7,
            rank=0,
        )
        out_trunc = long_adapter.next_batch(t8_pref2, target_hw=32, target_t=24)
        assert out_trunc.frames.shape == (2, 24, 3, 32, 32)
        assert long_real_pref.calls == 1

        # 4. Non-clamping verification across ALL 4 modes + `T_b=6 != T_in=8` donor at T=24 and T=32!
        # Zero drift (`max_scale_delta=0, max_shift=0, max_lum_delta=0`) makes each frame's R-channel mean
        # uniquely identify its exact source index `(sa + 1) * 10`, proving 0 adjacent clamped static frames!
        for tt in (24, 32):
            for mode in (MODE_DOUBLE_OCC_REAPPEAR, MODE_PINGPONG_CROSSING, MODE_CUT_REENTRY, MODE_CLEAN_LONG):
                cfg_probe = SyntheticT16Config(
                    force_mode=mode,
                    max_scale_delta=0.0,
                    max_shift=0.0,
                    max_lum_delta=0.0,
                    crossing_max_shift=0.0,
                    crossing_scale_min=1.2,
                    crossing_scale_max=1.2,
                )
                out_m, meta_m = synthesize_long_horizon_clip_gpu(
                    b_t8,
                    b_t6_donor,
                    config=cfg_probe,
                    target_t=tt,
                    return_metadata=True,
                    generator=torch.Generator(device=dev).manual_seed(500 + tt + mode),
                )
                assert out_m.frames.shape == (2, tt, 3, 32, 32)
                assert meta_m.mode_ids.tolist() == [mode, mode]
                r_means = out_m.frames[0, :, 0].mean(dim=(-1, -2)).tolist()
                # Check consecutive frames inside every pure-A / pure-cutaway segment never freeze on clamped frame 7!
                for idx_t in range(tt - 1):
                    same_occ = bool(meta_m.is_occluded_frame[0, idx_t] == meta_m.is_occluded_frame[0, idx_t + 1])
                    no_cross = not bool(
                        meta_m.is_distractor_crossing_frame[0, idx_t]
                        or meta_m.is_distractor_crossing_frame[0, idx_t + 1]
                    )
                    if same_occ and no_cross:
                        assert abs(r_means[idx_t + 1] - r_means[idx_t]) > 1.0, (
                            f"Static clamped adjacent frames at T={tt} mode={mode} t={idx_t}->{idx_t+1}: {r_means}"
                        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_gpu_triton_u8_non_clamping_and_u1_u2_cuda_fork_parity() -> None:
    """Verify Triton GPU U8 `T=24/32` non-clamping across all 4 modes + CUDA BF16 U1+U2 fork parity."""
    from second_opt.vos.models import build_vos_model
    from second_opt.vos.synthetic_t16 import (
        MODE_CLEAN_LONG,
        MODE_CUT_REENTRY,
        MODE_DOUBLE_OCC_REAPPEAR,
        MODE_PINGPONG_CROSSING,
        SyntheticT16Config,
        synthesize_long_horizon_clip_gpu,
    )

    dev = torch.device("cuda:0")
    b_t8 = _make_color_coded_t8_batch(dev, b=2, t=8, h=32, w=32)
    b_t6_donor = _make_color_coded_t8_batch(dev, b=2, t=6, h=32, w=32)

    with g24c.install_g24c():
        # 1. Triton GPU U8 `T=24` and `T=32` across all 4 modes: 0 static frame-7 clamps & exact PyTorch parity (`[P2-6]`)!
        for tt in (24, 32):
            for mode in (MODE_DOUBLE_OCC_REAPPEAR, MODE_PINGPONG_CROSSING, MODE_CUT_REENTRY, MODE_CLEAN_LONG):
                cfg_probe = SyntheticT16Config(
                    force_mode=mode,
                    p_gap_cutaway=1.0,
                    p_gap_pan_out=0.0,
                    p_gap_sweeping_occ=0.0,
                    max_scale_delta=0.0,
                    max_shift=0.0,
                    max_lum_delta=0.0,
                    crossing_max_shift=0.0,
                    crossing_scale_min=1.2,
                    crossing_scale_max=1.2,
                )
                out_tr, meta_tr = synthesize_long_horizon_clip_gpu(
                    b_t8,
                    b_t6_donor,
                    config=cfg_probe,
                    target_t=tt,
                    return_metadata=True,
                    use_triton=True,
                    generator=torch.Generator(device=dev).manual_seed(700 + tt + mode),
                )
                out_py, meta_py = synthesize_long_horizon_clip_gpu(
                    b_t8,
                    b_t6_donor,
                    config=cfg_probe,
                    target_t=tt,
                    return_metadata=True,
                    use_triton=False,
                    generator=torch.Generator(device=dev).manual_seed(700 + tt + mode),
                )
                assert out_tr.frames.shape == (2, tt, 3, 32, 32)
                assert torch.equal(meta_tr.is_occluded_frame, meta_py.is_occluded_frame)
                assert torch.equal(meta_tr.is_distractor_crossing_frame, meta_py.is_distractor_crossing_frame)
                assert torch.equal(out_tr.valid_frame_mask, out_py.valid_frame_mask)
                assert torch.equal(out_tr.present_mask, out_py.present_mask)
                if mode in (MODE_DOUBLE_OCC_REAPPEAR, MODE_CUT_REENTRY, MODE_CLEAN_LONG):
                    assert torch.equal(out_tr.frames, out_py.frames)
                    assert torch.equal(out_tr.target_masks, out_py.target_masks)
                else:
                    # Outside the distractor-crossing window `[c_lo:c_hi]`, Mode-1 ping-pong frames/masks match PyTorch 0.0!
                    non_cr = ~meta_tr.is_distractor_crossing_frame[0]
                    assert torch.equal(out_tr.frames[:, non_cr], out_py.frames[:, non_cr])
                    assert torch.equal(out_tr.target_masks[:, non_cr], out_py.target_masks[:, non_cr])
                r_tr = out_tr.frames[0, :, 0].mean(dim=(-1, -2)).tolist()
                for idx_t in range(tt - 1):
                    same_occ = bool(meta_tr.is_occluded_frame[0, idx_t] == meta_tr.is_occluded_frame[0, idx_t + 1])
                    no_cross = not bool(
                        meta_tr.is_distractor_crossing_frame[0, idx_t]
                        or meta_tr.is_distractor_crossing_frame[0, idx_t + 1]
                    )
                    if same_occ and no_cross:
                        assert abs(r_tr[idx_t + 1] - r_tr[idx_t]) > 1.0

        # 2. CUDA BF16 U1 + U2 0.0 exact step-0 parity across 64:4 -> 128:6 fork resume
        torch.manual_seed(808)
        m_p = build_vos_model(
            "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
            t_len=4,
            img_size=64,
            hyena_backend="triton",
            fov_norm_rope=True,
        ).to(dev)
        g24c.decouple_hyena_temporal_omega(m_p, base_l_cache=(4, 4, 4), rope_ref_hw=(4, 4))
        ckpt = {"model_config": m_p.config.to_dict(), "model_state_dict": copy.deepcopy(m_p.state_dict())}
        m_c = build_vos_model(
            "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
            t_len=6,
            img_size=128,
            hyena_backend="triton",
            fov_norm_rope=True,
        ).to(dev)
        g24c.restore_checkpoint_strict(m_c, ckpt)

        fr = torch.randn(1, 6, 3, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        fr_c = fr.detach().clone().requires_grad_(True)
        pm = (torch.rand(1, 1, 128, 128, device=dev) > 0.5).to(torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            op = m_p(fr, pm)
            oc = m_c(fr_c, pm)
        assert float((op["mask_logits"] - oc["mask_logits"]).abs().max().item()) == 0.0
        g = torch.randn_like(op["mask_logits"])
        (op["mask_logits"] * g).sum().backward()
        (oc["mask_logits"] * g).sum().backward()
        assert fr.grad is not None and fr_c.grad is not None
        assert float((fr.grad - fr_c.grad).abs().max().item()) == 0.0


def test_bench_json_stamp_and_evidence_integrity() -> None:
    """When the GB300 benchmark JSON exists, verify SHA-256 stamps (`stale_sections=[]`) and gate invariants."""
    import json

    bench_p = Path("/home/catid/gb300_runs/alf_128m/walnut_h4k4_runs/g24c_u2_hyena_temporal_decouple_gb300_bench.json")
    if not bench_p.is_file():
        pytest.skip(f"{bench_p} not generated yet")
    data = json.loads(bench_p.read_text(encoding="utf-8"))
    cur_shas = g24c.files_sha256()
    assert data["files_sha256"] == cur_shas
    sections = (
        "patch_and_stack_verification",
        "u1_u2_fork_resume_step0_and_legacy_strict_parity_gpu",
        "u8_t24_t32_triton_gpu_and_rank_uniform_gate",
        "live_gb300_1024_t24_h4k4_fp8sdpa_smoke",
    )
    stale = [s for s in sections if data[s].get("files_sha256") != cur_shas]
    assert stale == [], f"Stale benchmark sections: {stale}"
    assert data["patch_and_stack_verification"]["standalone_head"]["ok"] is True
    assert data["patch_and_stack_verification"]["full_6patch_stack"]["ok"] is True
    u12 = data["u1_u2_fork_resume_step0_and_legacy_strict_parity_gpu"]
    assert u12["u2_h4k4_d2048_temporal_siren"]["decoupled_max_abs_diff_T8_16_24_32"] == 0.0
    for arm in ("decoupled_g24c_fork_512x16_to_1024x24", "legacy_strict_ckpt_512x16_to_1024x24"):
        assert u12[arm]["zero_new_state_dict_keys"] is True
        assert u12[arm]["aux_param_group_lr_scale_parity"] is True
        assert u12[arm]["max_abs_diff_mask_logits_fp32_det"] == 0.0
        assert u12[arm]["rel_l2_diff_param_grads_fp32_det"] < 1e-6
        assert u12[arm]["max_abs_diff_mask_logits_bf16"] == 0.0
        assert u12[arm]["max_abs_diff_occ_logits_bf16"] == 0.0
        assert u12[arm]["rel_l2_diff_param_grads_bf16"] < 1e-5
    u8 = data["u8_t24_t32_triton_gpu_and_rank_uniform_gate"]
    assert u8["rank_uniform_horizon_gate_t24_t32"]["zero_t16_leaks"] is True
    assert u8["triton_gpu_non_clamping_t24_t32_all_4_modes"]["static_clamped_adjacent_pairs"] == 0
    assert u8["triton_gpu_non_clamping_t24_t32_all_4_modes"]["triton_vs_pytorch_zero_drift_max_abs_diff"] == 0.0
    assert u8["ptxas_sm103a_recipe_kernel_audit"]["zero_spills_o3_and_ra2"] is True
    assert u8["ptxas_sm103a_recipe_kernel_audit"]["divergent_barriers"] == 0
    sm = data["live_gb300_1024_t24_h4k4_fp8sdpa_smoke"]
    assert sm["g23b_fp8_sdpa_report"]["all_modules_accept"] is True
    assert sm["optimizer_pos_linear_lr_audit"]["verified_pre_opt_decoupled_lrs"] is True
    assert sm["u8_live_1024_t24_step_verification"]["microbatch_horizons"] == [24, 24, 24, 24]
    assert sm["u8_live_1024_t24_step_verification"]["real_t16_prefetcher_calls"] == 0
    assert sm["u8_live_1024_t24_step_verification"]["all_finite"] is True
    assert sm["all_losses_finite"] is True


# =============================================================================
# 6. G24-C v2 Regression Suite (`#2920` P1-1..P1-4, P2-1..P2-5 + `#2919/#2922`)
# =============================================================================


def test_p1_1_and_p2_5_multiscale_fork_idempotency_and_auto_omega_reset() -> None:
    """Verify multiscale 512->1024 `_map_block_hw` accuracy + repeat-call idempotency + auto donor omega reset."""
    from second_opt.vos.attention_3d import _RoPECacheMixin
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import build_vos_model

    def _collect_geoms(m: nn.Module) -> tuple[list[tuple[int, int, int]], list[tuple[int, int] | None]]:
        hy_list: list[tuple[int, int, int]] = []
        rp_list: list[tuple[int, int] | None] = []
        seen: set[int] = set()
        for sub in m.modules():
            orig = getattr(sub, "_orig_mod", sub)
            if id(orig) in seen:
                continue
            seen.add(id(orig))
            if isinstance(orig, HyenaND3D):
                hy_list.append(tuple(int(x) for x in orig.l_cache))  # type: ignore[arg-type]
            elif isinstance(orig, _RoPECacheMixin):
                rp_list.append(getattr(orig, "_rope_ref_hw", None))
        return hy_list, rp_list

    for preset in (
        "debug_delta_v2",
        "debug_corrdelta_v3",
        "debug_corrdelta_v4",
        "debug_dualscale",
        "debug_pyra",
        "debug_delta_grid",
    ):
        donor = build_vos_model(preset, t_len=8, img_size=512, hyena_backend="pytorch", fov_norm_rope=True)
        donor_hy, donor_rp = _collect_geoms(donor)
        donor_ckpt = {"model_config": donor.config.to_dict()}

        child = build_vos_model(preset, t_len=24, img_size=1024, hyena_backend="pytorch", fov_norm_rope=True)
        # 1st, 2nd, and 3rd repeat calls MUST all produce the exact 512 donor per-stage geometry!
        for call_idx in range(3):
            g24c.apply_checkpoint_coordinate_geometry(child, donor_ckpt)
            child_hy, child_rp = _collect_geoms(child)
            assert child_hy == donor_hy, f"{preset} call#{call_idx} hyena mismatch: {child_hy} != {donor_hy}"
            assert child_rp == donor_rp, f"{preset} call#{call_idx} rope mismatch: {child_rp} != {donor_rp}"

    # [P2-5] Explicit recipient `omega_0_max=99.0` MUST reset back to auto omega when donor `hyena_base_omega_0_max=None`!
    m_auto_donor = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
        t_len=4,
        img_size=128,
        hyena_backend="pytorch",
        fov_norm_rope=True,
    )
    auto_omega = next(sub.kernel_gen.omega_0_max for sub in m_auto_donor.modules() if isinstance(sub, HyenaND3D))
    donor_auto_ckpt = {"model_config": m_auto_donor.config.to_dict()}

    m_recip = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
        t_len=4,
        img_size=128,
        hyena_backend="pytorch",
        fov_norm_rope=True,
    )
    g24c.apply_checkpoint_coordinate_geometry(m_recip, hyena_base_omega_0_max=99.0)
    assert next(sub.kernel_gen.omega_0_max for sub in m_recip.modules() if isinstance(sub, HyenaND3D)) == pytest.approx(99.0)
    rep_reset = g24c.apply_checkpoint_coordinate_geometry(m_recip, donor_auto_ckpt)
    assert rep_reset["hyena_base_omega_0_max"] is None
    assert m_recip.config.hyena_base_omega_0_max is None
    for sub in m_recip.modules():
        if isinstance(sub, HyenaND3D):
            assert sub.kernel_gen.omega_0_max == pytest.approx(auto_omega)


def test_p1_2_stream_mem_and_all_families_fresh_build_bitwise_parity() -> None:
    """Verify patched `build_vos_model` is 100% bitwise identical to stock HEAD across all families (incl. `stream_mem`)."""
    wt = _make_temp_worktree(apply_full_stack=True)
    try:
        hash_script = r"""
import hashlib, json, sys
import torch
from second_opt.vos.hyena_nd import HyenaND3D
from second_opt.vos.models import build_vos_model

presets = [
    ("debug_stream", 16, 256),
    ("debug_iso", 8, 128),
    ("debug_pyra", 8, 128),
    ("debug_eomt", 8, 128),
    ("debug_delta_grid", 8, 128),
    ("debug_hymba", 8, 128),
    ("debug_dualscale", 8, 128),
    ("debug_corr4d", 8, 128),
    ("debug_delta_v2", 8, 128),
    ("debug_corr4d_v2", 8, 128),
    ("debug_corrhymba", 8, 128),
    ("debug_corrdelta_v3", 8, 128),
    ("debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb", 8, 128),
    ("debug_corrdelta_v4", 8, 128),
]
out = {}
for p, t_v, s_v in presets:
    torch.manual_seed(20261208)
    m = build_vos_model(p, t_len=t_v, img_size=s_v, hyena_backend="pytorch", fov_norm_rope=True)
    rng_after = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    h_sd = hashlib.sha256()
    for k, v in m.state_dict().items():
        h_sd.update(k.encode())
        h_sd.update(v.detach().cpu().contiguous().numpy().tobytes())
    h_buf = hashlib.sha256()
    for k, b in m.named_buffers():
        h_buf.update(k.encode())
        h_buf.update(b.detach().cpu().contiguous().numpy().tobytes())
    hy_l = [list(sub.l_cache) for sub in m.modules() if isinstance(sub, HyenaND3D)]
    out[p] = {"sd": h_sd.hexdigest(), "buf": h_buf.hexdigest(), "rng": rng_after, "hy_l": hy_l}
print(json.dumps(out))
"""
        env_head = dict(os.environ)
        env_head["PYTHONDONTWRITEBYTECODE"] = "1"
        env_head["PYTHONPATH"] = f"{_REPO_DIR / 'b300_400m_scratch' / 'src'}:{_REPO_DIR}"
        res_head = subprocess.run([sys.executable, "-B", "-c", hash_script], check=True, capture_output=True, text=True, env=env_head)

        env_patched = dict(os.environ)
        env_patched["PYTHONDONTWRITEBYTECODE"] = "1"
        env_patched["PYTHONPATH"] = f"{wt / 'b300_400m_scratch' / 'src'}:{wt}"
        res_patched = subprocess.run([sys.executable, "-B", "-c", hash_script], check=True, capture_output=True, text=True, env=env_patched)

        import json

        d_head = json.loads(res_head.stdout)
        d_patched = json.loads(res_patched.stdout)
        assert d_patched["debug_stream"]["hy_l"] == [[2, 16, 16]] * len(d_patched["debug_stream"]["hy_l"])
        assert d_patched == d_head, f"Fresh-build parity mismatch:\nHEAD={d_head}\nPATCHED={d_patched}"
    finally:
        _remove_temp_worktree(wt)

    # Also verify drop-in `apply_checkpoint_coordinate_geometry` preserves `StreamHyenaMem` `l_cache_t=2` on cross-res fork!
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import build_vos_model

    sm_donor = build_vos_model("debug_stream", t_len=8, img_size=256, hyena_backend="pytorch")
    sm_child = build_vos_model("debug_stream", t_len=24, img_size=512, hyena_backend="pytorch")
    g24c.restore_checkpoint_strict(
        sm_child,
        {"model_config": sm_donor.config.to_dict(), "model_state_dict": copy.deepcopy(sm_donor.state_dict())},
    )
    for sub in sm_child.modules():
        if isinstance(sub, HyenaND3D):
            assert sub.l_cache == (2, 16, 16)


def test_p1_3_bare_state_dict_and_configless_ckpt_preserve_geometry() -> None:
    """Verify bare `state_dict` / `{'ema_state_dict': sd}` / `{'model_config': {}}` never invent (8,32,32)/fov=False."""
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import build_vos_model

    m_dec = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
        t_len=24,
        img_size=256,
        hyena_backend="pytorch",
        fov_norm_rope=True,
    )
    g24c.decouple_hyena_temporal_omega(m_dec, base_l_cache=(24, 16, 16), rope_ref_hw=(16, 16))
    bare_sd = copy.deepcopy(m_dec.state_dict())

    for blob in (bare_sd, {"ema_state_dict": bare_sd, "step": 100}, {"model_config": {}, "model_state_dict": bare_sd}):
        assert g24c.infer_checkpoint_coordinate_kwargs(blob) == {}
        rep = g24c.restore_checkpoint_strict(m_dec, blob)
        assert rep["geometry_unchanged_no_ckpt_config"] is True
        assert m_dec.config.fov_norm_rope is True
        assert getattr(m_dec.config, "rope_ref_hw", None) == (16, 16)
        assert getattr(m_dec.config, "hyena_base_l_cache", None) == (24, 16, 16)
        assert getattr(m_dec.config, "hyena_temporal_decouple", None) is True
        for sub in m_dec.modules():
            if isinstance(sub, HyenaND3D):
                assert sub.l_cache == (24, 16, 16)
                assert sub.temporal_decouple is True


def test_p1_4b_and_p2_3_u8_opaque_loader_rank_uniformity_and_state_dict() -> None:
    """Verify opaque `T=16` prefetcher is probed uniformly across all 4 DDP ranks, `t8=None` raises ValueError on all ranks, and `state_dict` persists `_inferred_real_clip_t`."""
    import io

    from second_opt.vos.data import AsyncVOSBatchPrefetcher
    from second_opt.vos.synthetic_t16 import SyntheticT16BatchAdapter

    dev = torch.device("cpu")
    b_t8 = _make_color_coded_t8_batch(dev, b=2, t=8, h=32, w=32)
    b_t16_real = _make_color_coded_t8_batch(dev, b=2, t=16, h=32, w=32)

    with g24c.install_g24c_u8_synthetic_horizon_patch():
        assert hasattr(AsyncVOSBatchPrefetcher, "clip_t")

        # 1. Opaque `T=16` real prefetcher + `mix_prob=0.5` + `target_t=24` across 4 ranks:
        #    Step 1 probes 1 batch uniformly across ALL 4 ranks BEFORE `_mix_gen`; Step 2 makes 0 further calls!
        real_calls_step1: list[int] = []
        real_calls_step2: list[int] = []
        inferred_ts: list[int | None] = []
        for r_idx in range(4):
            rp = _MockPrefetcher(b_t16_real, expose_static_t=False)
            tp = _MockPrefetcher(b_t8, expose_static_t=False)
            ad = SyntheticT16BatchAdapter(
                config="gen7_safe",
                real_t16_prefetcher=rp,
                real_t16_mix_prob=0.50,
                seed=42,
                rank=r_idx,
            )
            mix_before = ad._mix_gen.get_state().clone()
            out1 = ad.next_batch(tp, target_hw=32, target_t=24)
            assert out1.frames.shape[1] == 24
            real_calls_step1.append(rp.calls)
            assert torch.equal(ad._mix_gen.get_state(), mix_before)
            out2 = ad.next_batch(tp, target_hw=32, target_t=24)
            assert out2.frames.shape[1] == 24
            real_calls_step2.append(rp.calls)
            inferred_ts.append(ad._inferred_real_clip_t)

            # [P2-3] `state_dict()` / `load_state_dict()` round-trip (`weights_only=True` safe!)
            buf = io.BytesIO()
            torch.save(ad.state_dict(), buf)
            buf.seek(0)
            sd_loaded = torch.load(buf, map_location="cpu", weights_only=True)
            assert sd_loaded["inferred_real_clip_t"] == 16
            rp_fresh = _MockPrefetcher(b_t16_real, expose_static_t=False)
            ad_resumed = SyntheticT16BatchAdapter(
                config="gen7_safe",
                real_t16_prefetcher=rp_fresh,
                real_t16_mix_prob=0.50,
                seed=42,
                rank=r_idx,
            )
            assert ad_resumed.load_state_dict(sd_loaded) is True
            assert ad_resumed._inferred_real_clip_t == 16
            out_res = ad_resumed.next_batch(tp, target_hw=32, target_t=24)
            assert out_res.frames.shape[1] == 24
            assert rp_fresh.calls == 0

        assert real_calls_step1 == [1, 1, 1, 1]
        assert real_calls_step2 == [1, 1, 1, 1]
        assert inferred_ts == [16, 16, 16, 16]

        # 2. `t8_prefetcher=None` with `real_t16_mix_prob=0.5` MUST raise `ValueError` (NEVER `AttributeError`!) on ALL 4 ranks!
        for r_idx in range(4):
            rp_none = _MockPrefetcher(b_t16_real, expose_static_t=False)
            ad_none = SyntheticT16BatchAdapter(
                config="gen7_safe",
                real_t16_prefetcher=rp_none,
                real_t16_mix_prob=0.50,
                seed=42,
                rank=r_idx,
            )
            with pytest.raises(ValueError, match="t8_prefetcher"):
                ad_none.next_batch(None, target_hw=32, target_t=24)


def test_p2_2_and_p2_4_omega_validation_and_reversible_install_lifecycle() -> None:
    """Verify `omega <= 0 / NaN / Inf` mutates 0 buffers, and `install_g24c` reverses `VOSModelConfig.to_dict` & rolls back on error."""
    from second_opt.vos.hyena_nd import HyenaND3D
    from second_opt.vos.models import VOSModelConfig, build_vos_model

    h = HyenaND3D(
        d_model=32,
        l_cache=(8, 8, 8),
        spatial_temporal_mode="2d_plus_1d_bidir",
        short_conv_mode="separable",
        kernel_groups=8,
        film_mode="none",
        backend="pytorch",
    )
    orig_lc = h.l_cache
    orig_coord_h = h.kernel_gen.coord_h.clone()
    orig_sp_w = float(h.kernel_gen.omega_0_max)
    orig_sp_const = float(h.kernel_gen.omega_0_const.item())
    assert h.temporal_kernel is not None
    orig_tm_w = float(h.temporal_kernel.omega_0_max)
    for bad_val in (0.0, -2.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            g24c.set_hyena_module_base_geometry(h, (16, 16, 16), spatial_omega_0_max=bad_val)
        with pytest.raises(ValueError):
            g24c.set_hyena_module_base_geometry(h, (16, 16, 16), temporal_omega_0_max=bad_val)
        assert h.l_cache == orig_lc
        assert torch.equal(h.kernel_gen.coord_h, orig_coord_h)
        assert float(h.kernel_gen.omega_0_max) == orig_sp_w
        assert float(h.kernel_gen.omega_0_const.item()) == orig_sp_const
        assert float(h.temporal_kernel.omega_0_max) == orig_tm_w

    # [P2-4] & [P3-1] `VOSModelConfig.to_dict` reversibility & exception-rollback safety in `install_g24c`
    orig_cls_to_dict = VOSModelConfig.to_dict
    m = build_vos_model(
        "debug_corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb",
        t_len=4,
        img_size=64,
        hyena_backend="pytorch",
    )
    with g24c.install_g24c(model=m, hyena_temporal_decouple=True):
        assert m.config.to_dict()["hyena_temporal_decouple"] is True
    assert VOSModelConfig.to_dict is orig_cls_to_dict
    assert "hyena_temporal_decouple" not in VOSModelConfig(family="corr_gdn2_v3").to_dict()
    assert g24c._CFG_PATCH_COUNT == 0
    assert g24c._ROPE_PATCH_COUNT == 0
    assert g24c._U8_PATCH_COUNT == 0

    with pytest.raises(ValueError):
        g24c.install_g24c(model=m, hyena_base_omega_0_max=0.0)
    assert VOSModelConfig.to_dict is orig_cls_to_dict
    assert g24c._CFG_PATCH_COUNT == 0
    assert g24c._ROPE_PATCH_COUNT == 0
    assert g24c._U8_PATCH_COUNT == 0



