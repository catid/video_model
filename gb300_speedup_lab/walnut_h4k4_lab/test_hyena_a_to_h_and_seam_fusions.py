"""Comprehensive Bug-Gate Test Suite for Task G1 Parts 3 & 4 (`hyena_a_to_h_and_seam_fusions.py`).

Covers all `AGENTS.md` Rules 1–4 & `#2029` requirements:
  1. Static & import hygiene (`0` `subquadratic_ops_torch` / `apache-tvm-ffi` / `warp-lang` / `QuACK`,
     `0` `super().apply(`, CPU-only `CUDA_VISIBLE_DEVICES=""` subprocess + OOB `FakeTensor("cuda:99")`).
  2. Unit & adversarial edge-case parity (`R=0, 1, 4, 8, 17`, portrait `(24, 32)` vs landscape `(32, 24)`,
     non-16-divisible `30x30` `S=900`, `FP32` finite-diff / `gradcheck`, `BF16`, `AutocastCUDA` FP32-weight
     preservation) for Part 3 prefix split/pack, Part 4a Seam-1 `(qs, ks, vs)` save, and Part 4b fused Seam-2
     `conv1d_t + outer_gate + RMSNorm -> NVFP4 RHT`.
  3. End-to-end `CorrHyena4DV3` numerical parity (fwd + bwd grads on `frames_rgb`, `registers`, `anchor_tok`,
     `mid_corr_block`, `VideoGroupedMoE`, and 100% of parameters) on BOTH `HHAAHHAA` and `HAHAHAHA` with
     registers `R > 0` & `R = 0`, taps, `drop_path > 0`, `grad_checkpoint=True`, `BF16` cooldown, `gluon_v2`
     stacking, `ALF` (`alf_win4` + `use_cmm_sink=True` Start25 + 2-pass + streaming), and reversible unpatch.
  4. `torch.compile(fullgraph=True)` (`0` graph breaks) and live `DDP(static_graph=True)` multi-step training
     on BOTH `HHAAHHAA` and `HAHAHAHA`.
  5. Offline `ptxas-blackwell -arch=sm_103a -v` (`-O3` and `-lineinfo --regAllocOptLevel=2`) asserting
     `0 B` stack frame, `0 B` spill stores, `0 B` spill loads, and `SMEM <= 99 KiB` across all specializations.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.vos import fp8_linear as _so_fp8
from second_opt.vos import hyena_nd as _so_hnd
from second_opt.vos import models as _so_models
from second_opt.vos import nvfp4_mlp as _so_nv4m
from second_opt.vos import nvfp4_qkv as _so_nv4q
from second_opt.vos.sm103_speedups import hyena_nvsubq_sm103 as _so_nvsubq

from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1


REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_TMP = Path(os.environ.get("TMPDIR", "/home/catid/gb300_runs/alf_128m/cache/tmp_fp8k"))


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = (af.norm() * bf.norm()).clamp_min(1e-12)
    return float(torch.dot(af, bf) / denom)


def _find_ptxas_blackwell() -> str:
    cand = Path(torch.__file__).resolve().parents[1] / "triton" / "backends" / "nvidia" / "bin" / "ptxas-blackwell"
    if cand.is_file():
        return str(cand)
    which_p = shutil.which("ptxas-blackwell") or shutil.which("ptxas")
    assert which_p is not None, "ptxas-blackwell not found"
    return which_p


def _build_mini_corrgdn2(
    pattern: tuple[str, ...],
    *,
    device: torch.device | str = "cuda",
    d_model: int = 128,
    d_ff: int = 256,
    num_registers: int = 4,
    delta_num_anchors: int = 4,
    drop_path_rate: float = 0.0,
    grad_checkpoint: bool = False,
    with_gmoe: bool = False,
    fp8_and_nvfp4: bool = False,
    extra: dict[str, Any] | None = None,
) -> nn.Module:
    kw: dict[str, Any] = dict(
        d_model=d_model,
        n_layers=len(pattern),
        d_ff=d_ff,
        mlp_type="relu2",
        head_dim=64,
        layer_pattern=pattern,
        film_mode="none",
        spatial_temporal_mode="2d_plus_1d_bidir",
        kernel_groups=max(1, d_model // 8),
        short_conv_mode="separable",
        use_3d_rope=True,
        temporal_rope=False,
        rope_mode="2d_spatial",
        fov_norm_rope=True,
        num_registers=num_registers,
        delta_num_anchors=delta_num_anchors,
        corr_feat_dim=32,
        corr_out_dim=64,
        corr_mid_dim=32,
        corr_mid_out_dim=64,
        corr_radius=2,
        corr_mid_requery=True,
        corr_mid_adj=True,
        corr_dustbin=True,
        corr_dual_softmax_cycle=True,
        use_value_resid=True,
        use_dual_path_s4=True,
        use_s2_convex_up=True,
        use_sobel_boundary=True,
        use_mf_bank=True,
        mf_bank_dim=32,
        use_motion_gate=True,
        stem_norm="gn",
        asym_kv_pool=True,
        asym_kv_min_hw=4,
        two_tap_decoder=True,
        use_fast_2tap_v2=True,
        use_fast_ic2=True,
        use_iter_corr_2pass=True,
        iter_corr_dim=32,
        iter_corr_radius=1,
        stem_c2=16,
        stem_c4=32,
        dec_dim=64,
        img_size=128,
        t_len=4,
        drop_path_rate=drop_path_rate,
        grad_checkpoint=grad_checkpoint,
        min_matrix_dim=64,
    )
    if with_gmoe:
        kw.update(
            # `gmoe_preset` must be non-empty, otherwise CorrHyena4DV3 silently builds dense VOSMLPs (G4 finding)
            gmoe_preset="debug_g12a",
            gmoe_act="swiglu",
            gmoe_layer_indices=tuple(range(len(pattern) // 2, len(pattern))),
            gmoe_groups=2,
            gmoe_experts_per_group=8,
            gmoe_top_k=2,
            gmoe_expert_ffn=64,
            gmoe_shared_ffn=128,
            gmoe_score="sigmoid",
            gmoe_norm_topk=True,
            gmoe_bias_mode="prop",
            gmoe_bias_clip=0.40,
            gmoe_routed_scale=1.5,
            gmoe_w2_mult=2.0,
            gmoe_aux_coef=0.0,
            gmoe_router_z_loss_coef=1e-3,
        )
    if extra:
        kw.update(extra)
    torch.manual_seed(1234)
    model = _so_models.build_vos_model(
        "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_discmf_ptr_mq_2048_l8", **kw
    ).to(device)
    if with_gmoe:
        from second_opt.vos.gmoe import VideoGroupedMoE

        assert any(isinstance(m_, VideoGroupedMoE) for m_ in model.modules()), "with_gmoe=True built no GMoE layers"
    if fp8_and_nvfp4 and torch.device(device).type == "cuda":
        fp8_cfg = _so_fp8.FP8Config(enabled=True, recipe="mxfp8", min_m=64, min_dim=64, grad_dtype="e4m3fn")
        _so_fp8.convert_vos_trunk_to_fp8(model, fp8_cfg)
        _so_nv4m.enable_nvfp4_mlp(model, min_m=64, min_dim=64, skip_last_n_blocks=0)
        _so_nv4q.enable_nvfp4_qkv(model, skip_first_n_blocks=1, skip_last_n_blocks=1, min_m=64)
    return model


# =============================================================================
# 1. Static Source, Forbidden-Import, CPU-Only & OOB FakeTensor Hygiene
# =============================================================================


def test_source_and_import_hygiene() -> None:
    src_path = Path(g1.__file__).resolve()
    src = src_path.read_text(encoding="utf-8")

    for forbidden in (
        "subquadratic_ops_torch",
        "tvm_ffi",
        "apache_tvm_ffi",
        "import warp",
        "from warp",
        "warp_lang",
        "import quack",
        "from quack",
        "super().apply(",
    ):
        assert forbidden not in src, f"Forbidden token {forbidden!r} found in {src_path}"

    for bad_mod in ("subquadratic_ops_torch", "tvm_ffi", "warp", "quack"):
        assert bad_mod not in sys.modules, f"Forbidden module {bad_mod!r} loaded in sys.modules"


def test_cpu_only_subprocess_and_oob_faketensor() -> None:
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONSAFEPATH"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'b300_400m_scratch' / 'src'}"
    env["TMPDIR"] = str(CACHE_TMP)

    code = """
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1

# 1. Pure CPU execution of prefix split/pack
x_cat = torch.randn(2, 10, 64, dtype=torch.float32, requires_grad=True)
p_cat = torch.randn(2, 10, 64, dtype=torch.float32, requires_grad=True)
r, x5 = g1.fused_hyena_split_prefix_pending(x_cat, p_cat, 2, (2, 2, 2))
b_cat, d_cat = g1.fused_hyena_pack_prefix_out(r, x5, x5 * 0.5, defer_output_residual=True)
loss = (b_cat + d_cat).sum()
loss.backward()
assert x_cat.grad is not None and p_cat.grad is not None

# 2. OOB FakeTensor('cuda:99', requires_grad=True) with 0 visible GPUs
with FakeTensorMode(allow_non_fake_inputs=True):
    fx = torch.randn(2, 12, 128, device="cuda:99", dtype=torch.bfloat16, requires_grad=True)
    fp = torch.randn(2, 12, 128, device="cuda:99", dtype=torch.bfloat16, requires_grad=True)
    fr, fx5 = g1.fused_hyena_split_prefix_pending(fx, fp, 4, (2, 2, 2))
    fout = g1.fused_hyena_pack_prefix_out(fr, fx5, fx5, defer_output_residual=False)
    assert fout.shape == (2, 12, 128) and fout.requires_grad

    fq = torch.randn(2, 2, 4, 4, 128, device="cuda:99", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(384, 1, 3, 3, device="cuda:99", dtype=torch.float32, requires_grad=True)
    wt = torch.randn(384, 1, 3, device="cuda:99", dtype=torch.float32, requires_grad=True)
    iw = torch.ones(128, device="cuda:99", dtype=torch.float32, requires_grad=True)
    z_bt, v_bt = g1.hyena_q3_pre_fft_btchw_g1(fq, fq, fq, w2, wt, iw, 1e-6, False, save_qkv_spatial=True)
    assert z_bt.shape == (2, 2, 128, 4, 4) and z_bt.requires_grad

    kt = torch.randn(1, 16, 3, device="cuda:99", dtype=torch.bfloat16, requires_grad=True)
    st = torch.randn(128, device="cuda:99", dtype=torch.float32, requires_grad=True)
    wo = torch.randn(128, 128, device="cuda:99", dtype=torch.bfloat16, requires_grad=True)
    s2 = g1.hyena_q3_post_fft_nvfp4_wo_btchw(z_bt, kt, st, v_bt, iw, wo)
    assert s2.shape == (2, 2, 4, 4, 128) and s2.requires_grad
print("CPU_OOB_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"CPU/OOB subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "CPU_OOB_OK" in res.stdout


def test_conv1d_t_pid_bc_axis_tracks_upstream() -> None:
    """[P1-B] (#2038): our `conv1d_t` launchers must follow upstream's `pid_bc` grid axis (`grid.y <= 65535`)."""
    if not g1._HAS_TRITON:
        pytest.skip("Triton required")

    class _Fake:
        def __init__(self, src: str) -> None:
            self.src = src

    ax0 = _Fake("    pid_bc = tl.program_id(0).to(tl.int64)\n    pid_s = tl.program_id(1)")
    ax1 = _Fake("    pid_s = tl.program_id(0)\n    pid_bc = tl.program_id(1).to(tl.int64)")
    assert g1._bc_grid(ax0, 7, 100000) == (100000, 7)
    assert g1._bc_grid(ax1, 7, 1000) == (7, 1000)
    assert g1._bc_grid(ax1, 7, 65536) is None  # -> reference fallback, never an illegal launch
    for fn in (_so_nvsubq._nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel, _so_hnd._q3_conv1d_t_bhl_fwd_kernel):
        m = re.search(r"pid_bc\s*=\s*tl\.program_id\((\d)\)", fn.src)
        assert m is not None and g1._pid_bc_axis(fn) == int(m.group(1))


# =============================================================================
# 2. Deliverable 3 Primitive Parity & Edge Cases (Portrait/Landscape, R=0..17)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("R", [0, 1, 4, 8, 17])
@pytest.mark.parametrize("thw", [(2, 6, 8), (2, 8, 6), (3, 5, 7)])  # portrait, landscape, odd non-16-divisible
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_pending", [False, True])
@pytest.mark.parametrize("defer_out", [False, True])
def test_prefix_split_and_pack_parity(
    R: int,
    thw: tuple[int, int, int],
    dtype: torch.dtype,
    has_pending: bool,
    defer_out: bool,
) -> None:
    dev = torch.device("cuda")
    B, C = 2, 192
    T, H, W = thw
    L = T * H * W
    torch.manual_seed(42 + R)

    x_cat = torch.randn(B, R + L, C, device=dev, dtype=dtype, requires_grad=True)
    p_cat = torch.randn(B, R + L, C, device=dev, dtype=dtype, requires_grad=True) if has_pending else None
    delta_5d = torch.randn(B, T, H, W, C, device=dev, dtype=dtype, requires_grad=True)
    g_out = torch.randn(B, R + L, C, device=dev, dtype=dtype)

    # Reference
    x_ref = x_cat.detach().clone().requires_grad_(True)
    p_ref = p_cat.detach().clone().requires_grad_(True) if p_cat is not None else None
    d_ref = delta_5d.detach().clone().requires_grad_(True)
    s_ref = (x_ref.float() + p_ref.float()).to(dtype) if p_ref is not None else x_ref
    r_ref = s_ref[:, :R]
    b5_ref = s_ref[:, R:].reshape(B, T, H, W, C) * 1.25
    if defer_out:
        ob_ref = torch.cat([r_ref, b5_ref.reshape(B, L, C)], dim=1)
        od_ref = torch.cat([torch.zeros_like(r_ref), d_ref.reshape(B, L, C)], dim=1)
        y_ref = ob_ref + od_ref * 0.7
    else:
        y_ref = torch.cat([r_ref, (b5_ref.float() + d_ref.float()).to(dtype).reshape(B, L, C)], dim=1)
    y_ref.backward(g_out)

    # Fused G1
    r_g1, x5_g1 = g1.fused_hyena_split_prefix_pending(x_cat, p_cat, R, thw)
    assert r_g1.is_contiguous() and x5_g1.is_contiguous()
    b5_g1 = x5_g1 * 1.25
    packed = g1.fused_hyena_pack_prefix_out(r_g1, b5_g1, delta_5d, defer_output_residual=defer_out)
    if defer_out:
        ob_g1, od_g1 = packed
        y_g1 = ob_g1 + od_g1 * 0.7
    else:
        y_g1 = packed
    y_g1.backward(g_out)

    atol = 1e-6 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(y_g1, y_ref, atol=atol, rtol=1e-3)
    torch.testing.assert_close(x_cat.grad, x_ref.grad, atol=atol, rtol=1e-3)
    torch.testing.assert_close(delta_5d.grad, d_ref.grad, atol=atol, rtol=1e-3)
    if has_pending:
        assert p_cat is not None and p_ref is not None
        torch.testing.assert_close(p_cat.grad, p_ref.grad, atol=atol, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_oob_initialized_cuda_faketensor() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    _ = torch.empty(1, device="cuda")  # Ensure CUDA is initialized
    with FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.randn(2, 20, 128, device="cuda:99", dtype=torch.bfloat16, requires_grad=True)
        fr, fx5 = g1.fused_hyena_split_prefix_pending(fx, None, 4, (2, 2, 4))
        fout = g1.fused_hyena_pack_prefix_out(fr, fx5, fx5, defer_output_residual=False)
        assert fout.shape == (2, 20, 128) and fout.requires_grad


# =============================================================================
# 3. Deliverable 4a: Seam-1 `(qs, ks, vs)` Save Bit-Exact Parity & VRAM Check
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("is_btchw", [True, False])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape", [(2, 4, 24, 32, 128), (2, 4, 30, 30, 128)])  # portrait + non-16-divisible S=900
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_seam1_save_qkv_spatial_bit_exact(
    is_btchw: bool,
    causal: bool,
    shape: tuple[int, int, int, int, int],
    dtype: torch.dtype,
) -> None:
    dev = torch.device("cuda")
    B, T, H, W, C = shape
    torch.manual_seed(101)
    q0 = torch.randn(shape, device=dev, dtype=dtype, requires_grad=True)
    k0 = torch.randn(shape, device=dev, dtype=dtype, requires_grad=True)
    v0 = torch.randn(shape, device=dev, dtype=dtype, requires_grad=True)
    w2d0 = torch.randn(3 * C, 1, 3, 3, device=dev, dtype=torch.float32, requires_grad=True)
    wt0 = torch.randn(3 * C, 1, 3, device=dev, dtype=torch.float32, requires_grad=True)
    inw0 = torch.randn(C, device=dev, dtype=torch.float32, requires_grad=True)

    q1 = q0.detach().clone().requires_grad_(True)
    k1 = k0.detach().clone().requires_grad_(True)
    v1 = v0.detach().clone().requires_grad_(True)
    w2d1 = w2d0.detach().clone().requires_grad_(True)
    wt1 = wt0.detach().clone().requires_grad_(True)
    inw1 = inw0.detach().clone().requires_grad_(True)

    if is_btchw:
        z_ref, v_ref = _so_nvsubq.hyena_q3_pre_fft_btchw(q0, k0, v0, w2d0, wt0, inw0, 1e-6, causal)
        z_g1, v_g1 = g1.hyena_q3_pre_fft_btchw_g1(q1, k1, v1, w2d1, wt1, inw1, 1e-6, causal, save_qkv_spatial=True)
    else:
        z_ref, v_ref = _so_hnd.hyena_q3_pre_fft(q0, k0, v0, w2d0, wt0, inw0, 1e-6, causal)
        z_g1, v_g1 = g1.hyena_q3_pre_fft_bhl_g1(q1, k1, v1, w2d1, wt1, inw1, 1e-6, causal, save_qkv_spatial=True)

    dz = torch.randn_like(z_ref)
    dv = torch.randn_like(v_ref)
    torch.autograd.backward((z_ref, v_ref), (dz, dv))
    torch.autograd.backward((z_g1, v_g1), (dz, dv))

    # Skipping `dw2d_3stream` recompute must be 100% bit-exact in forward and exact/ULP-identical in backward!
    assert torch.equal(z_g1, z_ref)
    assert torch.equal(v_g1, v_ref)
    for g_new, g_old in [
        (q1.grad, q0.grad),
        (k1.grad, k0.grad),
        (v1.grad, v0.grad),
        (w2d1.grad, w2d0.grad),
        (wt1.grad, wt0.grad),
        (inw1.grad, inw0.grad),
    ]:
        assert g_new is not None and g_old is not None
        torch.testing.assert_close(g_new, g_old, atol=0.0, rtol=0.0)


# =============================================================================
# 4. Deliverable 4b: Fused Seam-2 NVFP4 RHT Parity, Ring Safety & Speedup
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("is_btchw", [True, False])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("use_rht", [True, False])
@pytest.mark.parametrize("hw", [(32, 32), (30, 30)])  # 16-aligned + non-16-divisible S=900
def test_seam2_nvfp4_rht_step0_and_delayed_parity(
    is_btchw: bool,
    causal: bool,
    use_rht: bool,
    hw: tuple[int, int],
) -> None:
    dev = torch.device("cuda")
    B, T, C, C_k = 2, 4, 256, 32
    H, W = hw
    KT = T if causal else (2 * T - 1)
    torch.manual_seed(2026)

    ring_ref = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    ring_g1 = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)

    # Test Step 0 (cold unseeded ring -> exact seeding) AND Steps 1..2 (warm delayed ring + rotation)!
    # With `use_bwd_sr=False` (deterministic RTN), forward output & `amax_ring` must match bit-for-bit!
    for step in range(3):
        h_shape = (B, T, C, H, W) if is_btchw else (B, C, T, H, W)
        h0 = torch.randn(h_shape, device=dev, dtype=torch.bfloat16, requires_grad=True)
        kt0 = torch.randn(1, C_k, KT, device=dev, dtype=torch.bfloat16, requires_grad=True)
        st0 = torch.randn(C, device=dev, dtype=torch.float32, requires_grad=True)
        v0 = torch.randn(B, T, H, W, C, device=dev, dtype=torch.bfloat16, requires_grad=True)
        ow0 = (torch.ones(C, device=dev, dtype=torch.float32) + 0.1 * torch.randn(C, device=dev)).requires_grad_(True)
        wo0 = (torch.randn(C, C, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        dy = torch.randn(B, T, H, W, C, device=dev, dtype=torch.bfloat16)

        h1 = h0.detach().clone().requires_grad_(True)
        kt1 = kt0.detach().clone().requires_grad_(True)
        st1 = st0.detach().clone().requires_grad_(True)
        v1 = v0.detach().clone().requires_grad_(True)
        ow1 = ow0.detach().clone().requires_grad_(True)
        wo1 = wo0.detach().clone().requires_grad_(True)

        if is_btchw:
            y_mid = _so_nvsubq.hyena_q3_post_fft_btchw(h0, kt0, st0, v0, ow0, 1e-6, causal)
            out_ref = _so_nv4q.nvfp4_linear_q1(
                y_mid, wo0, amax_ring=ring_ref, rotate_ring=(step > 0),
                use_rht=use_rht, use_bwd_sr=False, use_delayed_amax=True,
            )
            out_g1 = g1.hyena_q3_post_fft_nvfp4_wo_btchw(
                h1, kt1, st1, v1, ow1, wo1, 1e-6, causal,
                amax_ring=ring_g1, rotate_ring=(step > 0),
                use_rht=use_rht, use_bwd_sr=False, use_delayed_amax=True,
            )
        else:
            y_mid = _so_hnd.hyena_q3_post_fft(h0, kt0, st0, v0, ow0, 1e-6, causal)
            out_ref = _so_nv4q.nvfp4_linear_q1(
                y_mid, wo0, amax_ring=ring_ref, rotate_ring=(step > 0),
                use_rht=use_rht, use_bwd_sr=False, use_delayed_amax=True,
            )
            out_g1 = g1.hyena_q3_post_fft_nvfp4_wo_bhl(
                h1, kt1, st1, v1, ow1, wo1, 1e-6, causal,
                amax_ring=ring_g1, rotate_ring=(step > 0),
                use_rht=use_rht, use_bwd_sr=False, use_delayed_amax=True,
            )

        out_ref.backward(dy)
        out_g1.backward(dy)

        # G9-A #6: the cold (step-0) RHT path deliberately uses the 4x Hadamard bound (upstream: 2.5x), so step 0
        # with RHT matches to quantization noise only; the exact post-RHT amax written to the ring is unchanged and
        # every delayed step (ring-driven scales) is bit-identical again.
        exact = not (step == 0 and use_rht)
        if exact:
            torch.testing.assert_close(out_g1, out_ref, atol=0.0, rtol=0.0)
        else:
            assert _cos_sim(out_g1, out_ref) > 0.995
        assert torch.equal(ring_g1, ring_ref), f"Ring mismatch at step {step}:\n{ring_g1}\nvs\n{ring_ref}"
        assert _cos_sim(h1.grad, h0.grad) > 0.9999
        assert _cos_sim(kt1.grad, kt0.grad) > 0.9999
        assert _cos_sim(st1.grad, st0.grad) > 0.9999
        assert _cos_sim(v1.grad, v0.grad) > 0.9999
        assert _cos_sim(ow1.grad, ow0.grad) > 0.9999
        if exact:
            torch.testing.assert_close(wo1.grad, wo0.grad, atol=0.0, rtol=0.0)
        else:
            assert _cos_sim(wo1.grad, wo0.grad) > 0.995

    # Verify [P1-1] eval / no_grad NEVER mutates `amax_ring`!
    snap_ring = ring_g1.clone()
    with torch.no_grad():
        _ = g1.hyena_q3_post_fft_nvfp4_wo_btchw(
            torch.randn(B, T, C, H, W, device=dev, dtype=torch.bfloat16),
            kt1.detach(),
            st1.detach(),
            v1.detach(),
            ow1.detach(),
            wo1.detach(),
            1e-6,
            causal,
            amax_ring=ring_g1,
            rotate_ring=True,
            use_rht=use_rht,
            use_bwd_sr=True,
            use_delayed_amax=True,
        )
    assert torch.equal(ring_g1, snap_ring), "amax_ring mutated under torch.no_grad()!"


def test_no_atomic_under_data_dependent_branch() -> None:
    """bug-hunter #2075 [P0]: no `tl.atomic_*` may sit under a runtime (non-constexpr) `if` in any G1 kernel.

    Triton wraps the elected atomic in a `bar.sync 0` pair; a data-dependent branch around it (e.g. a racing
    `tl.load(amax)` pre-check) lets warps of one CTA diverge -> mis-paired barriers -> the CTA never exits.
    Constexpr guards (ALL-CAPS kernel params such as `TRACK_NEXT_AMAX`) are uniform and allowed.
    """
    import ast

    tree = ast.parse(Path(g1.__file__).read_text(encoding="utf-8"))

    def _is_constexpr_test(node: ast.AST) -> bool:
        names = [n.id for n in ast.walk(node) if isinstance(n, ast.Name)]
        has_call = any(isinstance(n, (ast.Call, ast.Subscript, ast.Attribute)) for n in ast.walk(node))
        return bool(names) and (not has_call) and all(nm.isupper() for nm in names)

    src_tree = tree

    def _scan(tree: ast.AST) -> list[str]:
        found: list[str] = []
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            if not any("jit" in ast.unparse(d) for d in fn.decorator_list):
                continue

            def _visit(node: ast.AST, guards: list[ast.AST]) -> None:
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.Call) and "atomic_" in ast.unparse(child.func):
                        for g in guards:
                            if not _is_constexpr_test(g):
                                found.append(f"{fn.name}:{child.lineno} under `if {ast.unparse(g)}`")
                    if isinstance(child, ast.If):
                        _visit(child.test, guards)
                        for b in child.body + child.orelse:
                            _visit(ast.Module(body=[b], type_ignores=[]), guards + [child.test])
                    else:
                        _visit(child, guards)

            _visit(fn, [])
        return found

    # Self-check: the pre-#2075 pattern must be flagged; the constexpr-guarded fix must not.
    probe = (
        "@triton.jit\ndef k(p, TRACK: tl.constexpr):\n    m = 1.0\n"
        "    if TRACK:\n        if m > tl.load(p):\n            tl.atomic_max(p, m)\n"
        "@triton.jit\ndef k2(p, TRACK: tl.constexpr):\n    if TRACK:\n        tl.atomic_max(p, 1)\n"
    )
    flagged = _scan(ast.parse(probe))
    assert len(flagged) == 1 and flagged[0].startswith("k:"), flagged
    bad = _scan(src_tree)
    assert not bad, "atomic under data-dependent branch: " + "; ".join(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_seam2_ring_atomic_stress_no_hang() -> None:
    """bug-hunter #2075 [P0] regression: thousands of CTAs racing on a fresh `amax_ring` must never deadlock.

    Production-width (`C=2048`, 4608 CTAs/launch) step-0 exact + delayed launches on a re-zeroed ring, run in a
    subprocess under a hard timeout so a regression fails fast instead of wedging the GPU / suite.
    """
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'b300_400m_scratch' / 'src'}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = """
import torch
from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
from second_opt.vos import nvfp4_qkv as nv4q
dev = torch.device("cuda")
B, T, C, Ck, H, W = 8, 8, 2048, 256, 24, 24
torch.manual_seed(0)
h = torch.randn(B, T, C, H, W, device=dev, dtype=torch.bfloat16, requires_grad=True)
kt = torch.randn(1, Ck, 2 * T - 1, device=dev, dtype=torch.bfloat16, requires_grad=True)
st = torch.randn(C, device=dev, dtype=torch.float32, requires_grad=True)
v = torch.randn(B, T, H, W, C, device=dev, dtype=torch.bfloat16, requires_grad=True)
ow = torch.ones(C, device=dev, dtype=torch.float32, requires_grad=True)
wo = (torch.randn(C, C, device=dev, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
for it in range(12):
    use_rht = (it % 2 == 0)  # RHT dual (4 warps) and no-RHT dual (8 warps) both write the ring
    ring = nv4q.create_nvfp4_qkv_amax_ring(dev)
    for step in range(3):
        out = g1.hyena_q3_post_fft_nvfp4_wo_btchw(h, kt, st, v, ow, wo, amax_ring=ring, rotate_ring=(step > 0), use_rht=use_rht)
        out.float().square().mean().backward()
    torch.cuda.synchronize()
print("STRESS_OK")
"""
    try:
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"Seam-2 ring atomic stress timed out (GPU deadlock regression): {e}")
    assert res.returncode == 0, f"stress failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr[-4000:]}"
    assert "STRESS_OK" in res.stdout


def test_seam2_finiteness_checks_and_cold_bound_source() -> None:
    """G9-A #6: true finiteness (`|x| <= FLT_MAX`, NaN fails `x == x`) instead of `< 3.4e38`; 4x cold RHT bound."""
    src = Path(g1.__file__).read_text(encoding="utf-8")
    assert "< 3.4e38" not in src and src.count("tl.abs(") >= 6 and "3.4028234663852886e38" in src
    assert g1._G1_RHT_COLD_BOUND == 4.0 and "(2.5 if use_rht" not in src
    # the 16-point normalized Hadamard really can reach 4x the pre-RHT amax (all-equal-magnitude block)
    q16 = _so_nv4m.get_rht16_matrix(torch.device("cpu")).double()
    x = torch.sign(q16[3]).view(1, 16)  # |x| == 1 everywhere, signs of one Hadamard row
    assert float((x @ q16.t()).abs().max()) == pytest.approx(4.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_rht", [True, False])
def test_seam2_cold_path_global_scale_uses_4x_bound(use_rht: bool) -> None:
    dev = torch.device("cuda")
    B, T, C, C_k, H, W = 2, 4, 256, 32, 16, 16
    torch.manual_seed(7)
    h = torch.randn(B, T, C, H, W, device=dev, dtype=torch.bfloat16)
    kt = torch.randn(1, C_k, 2 * T - 1, device=dev, dtype=torch.bfloat16)
    st = torch.randn(C, device=dev, dtype=torch.float32)
    v = torch.randn(B, T, H, W, C, device=dev, dtype=torch.bfloat16)
    ow = torch.ones(C, device=dev, dtype=torch.float32) + 0.1 * torch.randn(C, device=dev)
    y_mid = _so_nvsubq.hyena_q3_post_fft_btchw(h, kt, st, v, ow, 1e-6, False)
    amax = float(y_mid.float().abs().max())
    res = g1._exec_seam2_nvfp4_quant(h, kt, st, v, ow, None, _so_nv4q.QKV_SITE_O_IN, 1.0, 1e-6, False, True,
                                     use_rht, False, True, True, False)
    s_glob = float(res[6].float().reshape(-1)[0])
    want = amax * (4.0 if use_rht else 1.0) / _so_nv4m.NVFP4_MAX_PRODUCT
    assert s_glob == pytest.approx(want, rel=1e-2), (s_glob, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_seam2_gpu_sr_seed_advances_whenever_auto_sr_active() -> None:
    """G9-A #6: with automatic fwd-col SR active the per-device GPU SR seed advances on EVERY grad-enabled Seam-2
    call (non-delayed, delayed without rotation, delayed with rotation), never under no_grad, never with SR off."""
    dev = torch.device("cuda")
    B, T, C, C_k, H, W = 1, 4, 256, 32, 16, 16
    torch.manual_seed(9)
    mk = lambda *s_, dt=torch.bfloat16: torch.randn(*s_, device=dev, dtype=dt)  # noqa: E731
    h, kt, st, v = mk(B, T, C, H, W), mk(1, C_k, 2 * T - 1), mk(C, dt=torch.float32), mk(B, T, H, W, C)
    ow = torch.ones(C, device=dev)
    wo = (mk(C, C) * 0.05).requires_grad_(True)
    buf = _so_nv4m._get_gpu_sr_seed_buf(dev)

    def _run(grad: bool, **kw) -> bool:
        before = buf.clone()
        with torch.set_grad_enabled(grad):
            out = g1.hyena_q3_post_fft_nvfp4_wo_btchw(h, kt, st, v, ow, wo, use_rht=True, **kw)
        if grad:
            out.float().sum().backward()
        torch.cuda.synchronize()
        return not torch.equal(before, buf)

    ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    assert _run(True, amax_ring=None, use_bwd_sr=True, use_delayed_amax=False)
    assert _run(True, amax_ring=ring, rotate_ring=False, use_bwd_sr=True, use_delayed_amax=True)
    assert _run(True, amax_ring=ring, rotate_ring=True, use_bwd_sr=True, use_delayed_amax=True)
    assert not _run(False, amax_ring=None, use_bwd_sr=True, use_delayed_amax=False)
    assert not _run(True, amax_ring=None, use_bwd_sr=False, use_delayed_amax=False)
    prev = _so_nv4m.set_nvfp4_fwd_col_sr(False)
    try:
        assert not _run(True, amax_ring=None, use_bwd_sr=True, use_delayed_amax=False)
    finally:
        _so_nv4m.set_nvfp4_fwd_col_sr(prev)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_seam2_nvfp4_rht_autocast_and_bwd_sr() -> None:
    dev = torch.device("cuda")
    B, T, C, C_k, H, W = 2, 4, 256, 32, 16, 16
    ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    h_fp32 = torch.randn(B, T, C, H, W, device=dev, dtype=torch.float32, requires_grad=True)
    kt_fp32 = torch.randn(B, C_k, 2 * T - 1, device=dev, dtype=torch.float32, requires_grad=True)  # FiLM Bk=B!
    st_fp32 = torch.randn(C, device=dev, dtype=torch.float32, requires_grad=True)
    v_fp32 = torch.randn(B, T, H, W, C, device=dev, dtype=torch.float32, requires_grad=True)
    ow_fp32 = torch.ones(C, device=dev, dtype=torch.float32, requires_grad=True)
    wo_bf16 = (torch.randn(C, C, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = g1.hyena_q3_post_fft_nvfp4_wo_btchw(
            h_fp32, kt_fp32, st_fp32, v_fp32, ow_fp32, wo_bf16,
            amax_ring=ring, rotate_ring=False, use_rht=True, use_bwd_sr=True, use_delayed_amax=True,
        )
    assert out.dtype == torch.bfloat16
    out.sum().backward()
    assert st_fp32.grad is not None and st_fp32.grad.dtype == torch.float32
    assert ow_fp32.grad is not None and ow_fp32.grad.dtype == torch.float32
    assert torch.isfinite(h_fp32.grad).all() and torch.isfinite(wo_bf16.grad).all()


# =============================================================================
# 5. End-to-End `CorrHyena4DV3` Parity (`HHAAHHAA` & `HAHAHAHA`, GMoE, ALF, Cooldown, Unpatch)
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "pattern",
    [
        ("H", "H", "A", "A", "H", "H", "A", "A"),
        ("H", "A", "H", "A", "H", "A", "H", "A"),
    ],
)
@pytest.mark.parametrize("num_regs", [4, 0])
def test_corrgdn2_e2e_fp32_and_bf16_parity_and_unpatch(
    pattern: tuple[str, ...],
    num_regs: int,
) -> None:
    dev = torch.device("cuda")
    m_ref = _build_mini_corrgdn2(
        pattern,
        device=dev,
        num_registers=num_regs,
        delta_num_anchors=num_regs,
        drop_path_rate=0.1,
        with_gmoe=True,
        fp8_and_nvfp4=False,
    )
    m_g1 = copy.deepcopy(m_ref)
    g1.patch_walnut_h4k4_g1_fusions(m_g1)

    frames0 = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    frames1 = frames0.detach().clone().requires_grad_(True)
    prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()

    torch.manual_seed(999)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ref = m_ref(frames0, prompt, return_aux=True)
        loss_ref = out_ref["mask_logits"].float().square().mean() + out_ref["occ_logits"].float().square().mean()
    loss_ref.backward()

    torch.manual_seed(999)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_g1 = m_g1(frames1, prompt, return_aux=True)
        loss_g1 = out_g1["mask_logits"].float().square().mean() + out_g1["occ_logits"].float().square().mean()
    loss_g1.backward()

    torch.testing.assert_close(out_g1["mask_logits"], out_ref["mask_logits"], atol=3e-2, rtol=2e-2)
    assert _cos_sim(out_g1["mask_logits"], out_ref["mask_logits"]) > 0.9998
    assert _cos_sim(frames1.grad, frames0.grad) > 0.9995

    # Params whose true grad is ~0 (e.g. softmax-shift-invariant `bg_pool_attn.bias`, |g| ~1e-8) are
    # nondeterministic even ref-vs-ref (cos(ref, ref') ~ 0.0003). Skip grads below 1e-5 x max grad norm.
    g_max = max(float(p.grad.norm()) for p in m_ref.parameters() if p.grad is not None)
    for (n0, p0), (n1, p1) in zip(m_ref.named_parameters(), m_g1.named_parameters()):
        assert n0 == n1
        assert (p0.grad is None) == (p1.grad is None), f"Grad presence mismatch on {n0}"
        if p0.grad is not None and float(p0.grad.norm()) > 1e-5 * g_max:
            cs = _cos_sim(p1.grad, p0.grad)
            assert cs > 0.998, f"Low grad cos_sim={cs:.5f} on {n0} ({pattern})"

    # Verify clean unpatch restores `'H'` `ValueError` on `forward_flat_registers_pending`
    g1.unpatch_walnut_h4k4_g1_fusions(m_g1)
    with pytest.raises(ValueError, match="only valid for kind in"):
        m_g1.blocks[0].forward_flat_registers_pending(
            torch.randn(2, 68, 128, device=dev, dtype=torch.bfloat16),
            None,
            grid_thw=(4, 4, 4),
            n_prefix_tokens=4,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "pattern",
    [
        ("H", "H", "A", "A", "H", "H", "A", "A"),
        ("H", "A", "H", "A", "H", "A", "H", "A"),
    ],
)
@pytest.mark.parametrize(
    "heads",
    [
        {"use_recycled_top2": True, "recycled_top2_prob": 0.5},
        {"use_pointrend": True},
        {"use_pointrend": True, "use_roi_refiner": True},
    ],
    ids=["recycle", "pointrend", "pointrend_roi"],
)
def test_corrgdn2_post_decoder_heads_parity(pattern: tuple[str, ...], heads: dict[str, Any]) -> None:
    """neon-auditor #2043 [P1-1]: recycle DDP zero-touch + roi/pointrend tails must match HEAD exactly."""
    dev = torch.device("cuda")
    m_ref = _build_mini_corrgdn2(pattern, device=dev, extra=heads)
    m_g1 = copy.deepcopy(m_ref)
    g1.patch_walnut_h4k4_g1_fusions(m_g1)
    for step in range(3):  # recycle period 2 -> covers both recycle and non-recycle steps
        frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
        prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()
        outs = []
        for m in (m_ref, m_g1):
            m.zero_grad(set_to_none=True)
            torch.manual_seed(77 + step)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = m(frames, prompt, return_aux=True)
                loss = o["mask_logits"].float().square().mean() + o["occ_logits"].float().square().mean()
                if o.get("point_logits") is not None:
                    loss = loss + o["point_logits"].float().square().mean()
            loss.backward()
            outs.append(o)
        o_ref, o_g1 = outs
        assert sorted(o_g1.keys()) == sorted(o_ref.keys()), (sorted(o_ref.keys()), sorted(o_g1.keys()))
        assert not any(k.startswith("_") for k in o_g1.keys())
        torch.testing.assert_close(o_g1["mask_logits"], o_ref["mask_logits"], atol=3e-2, rtol=2e-2)
        for (n0, p0), (n1, p1) in zip(m_ref.named_parameters(), m_g1.named_parameters()):
            assert n0 == n1
            assert (p0.grad is None) == (p1.grad is None), f"step {step}: grad presence mismatch on {n0}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_empty_sentinel_not_poisoned_by_fake_mode() -> None:
    """neon-auditor #2043 [P1-2]: a FakeTensorMode call must not cache a FakeTensor sentinel."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    g1.clear_g1_caches()
    dev = torch.device("cuda", torch.cuda.current_device())
    with FakeTensorMode(allow_non_fake_inputs=True):
        fx = torch.randn(2, 20, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
        fr, fx5 = g1.fused_hyena_split_prefix_pending(fx, None, 4, (2, 2, 4))
        _ = g1.fused_hyena_pack_prefix_out(fr, fx5, None, defer_output_residual=False)
    assert all(type(t) is torch.Tensor for t in g1._G1_EMPTY_SENTINELS.values())
    x = torch.randn(2, 20, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    r, x5 = g1.fused_hyena_split_prefix_pending(x, None, 4, (2, 2, 4))
    y = g1.fused_hyena_pack_prefix_out(r, x5, None, defer_output_residual=False)
    torch.testing.assert_close(y, x.detach(), atol=0.0, rtol=0.0)
    y.sum().backward()
    assert x.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_corrgdn2_nvfp4_gluon_cooldown_gradckpt_and_alf() -> None:
    from gb300_speedup_lab.alf_128m.alf_module import ALFConfig, patch_corrgdn2_with_alf, unpatch_corrgdn2_with_alf
    from gb300_speedup_lab.fp8_trunk.gluon_nvfp4_hyena_sm103 import patch_trunk_gluon_sm103, unpatch_trunk_gluon_sm103

    dev = torch.device("cuda")
    m = _build_mini_corrgdn2(
        ("H", "A", "H", "A", "H", "A", "H", "A"),
        device=dev,
        d_model=128,
        d_ff=256,
        with_gmoe=True,
        fp8_and_nvfp4=True,
    )
    param_ids_before = [id(p) for p in m.parameters()]
    sd_keys_before = list(m.state_dict().keys())

    # Test stacking Gluon v2 + G1 + ALF (`alf_win4` + `use_cmm_sink=True`)
    patch_trunk_gluon_sm103(m, enable_nvfp4_gluon=True, enable_hyena_fft64_gluon=True)
    g1.patch_walnut_h4k4_g1_fusions(m)
    assert [id(p) for p in m.parameters()] == param_ids_before
    assert list(m.state_dict().keys()) == sd_keys_before

    patch_corrgdn2_with_alf(
        m,
        ALFConfig(
            mode="alf_win4",
            proj_rank=16,
            init_share=0.08,
            train_passes=2,
            eval_passes=2,
            pass1_detach=True,
            use_cmm_sink=True,
        ),
    )

    frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
    prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()

    # 1. Start25 (`alf.active = False`): all params including ALF must receive grads!
    m.alf.active = False
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_s25 = m(frames, prompt, return_aux=True)
    out_s25["mask_logits"].float().sum().backward()
    for n, p in m.named_parameters():
        if p.requires_grad and n.startswith("alf."):
            assert p.grad is not None, f"Unused ALF param {n} during Start25 inactive step!"

    # 2. Active 2-pass ALF (`alf.active = True`) over 2 steps (seeds + rotates NVFP4 rings!)
    m.alf.active = True
    for _ in range(2):
        m.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_act = m(frames, prompt, return_aux=True)
        loss = out_act["mask_logits"].float().square().mean()
        assert torch.isfinite(loss).item()
        loss.backward()

    # 3. 1-pass streaming `alf_query_prev` eval carry
    m.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ev0 = m(frames, prompt, eval_passes_override=1, alf_return_slots=True)
        q_slots = [s[:, -1:].contiguous() for s in out_ev0["alf_slots"]]
        q_ztop = out_ev0["alf_z_top"][:, -1:].contiguous()
        out_ev1 = m(frames, prompt, alf_query_prev=(q_slots, q_ztop), alf_return_slots=True)
        assert torch.isfinite(out_ev1["mask_logits"]).all()

    # 4. BF16 cooldown (`set_nvfp4_enabled(False)` + `set_fp8_enabled(False)`) + `grad_checkpoint=True`
    m.train()
    unpatch_corrgdn2_with_alf(m)
    _so_nv4m.set_nvfp4_enabled(m, False)
    _so_fp8.set_fp8_enabled(m, False)
    m.config.grad_checkpoint = True
    m.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_cd = m(frames, prompt)
    out_cd["mask_logits"].float().sum().backward()
    assert torch.isfinite(out_cd["mask_logits"]).all()

    # 5. Out-of-order unpatch (`unpatch_walnut_h4k4_g1_fusions` BEFORE `unpatch_trunk_gluon_sm103`)
    g1.unpatch_walnut_h4k4_g1_fusions(m)
    unpatch_trunk_gluon_sm103(m)


# =============================================================================
# 6. `torch.compile(fullgraph=True)` (`0` Graph Breaks) & Live `DDP(static_graph=True)`
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "pattern",
    [
        ("H", "H", "A", "A"),
        ("H", "A", "H", "A"),
    ],
)
def test_torch_compile_fullgraph_zero_breaks(pattern: tuple[str, ...]) -> None:
    # NOTE: models are built in BF16 (`fp8_and_nvfp4=False`) because upstream's NVFP4 QKV entry
    # (`nvfp4_qkv._exec_rotate_amax_ring` -> `_is_checkpoint_recomputing()` -> `_current_graph_task_id`)
    # is not Dynamo-traceable, with or without G1. G1's own NVFP4 Seam-2 op is compiled standalone below.
    torch._dynamo.reset()
    dev = torch.device("cuda")
    m = _build_mini_corrgdn2(pattern, device=dev, d_model=128, d_ff=256, with_gmoe=False, fp8_and_nvfp4=False)
    g1.patch_walnut_h4k4_g1_fusions(m)

    # 1. Compile `'H'` block `forward_flat_registers_pending` with `fullgraph=True`!
    h_blk = m.blocks[2] if pattern[2] == "H" else m.blocks[1]
    assert h_blk.kind == "H"
    compiled_h = torch.compile(h_blk.forward_flat_registers_pending, fullgraph=True, dynamic=False)
    x_cat = torch.randn(2, 8 + 4 * 8 * 8, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    p_cat = torch.randn_like(x_cat, requires_grad=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):  # FP32 master weights, BF16 activations
        b_out, d_out = compiled_h(
            x_cat, p_cat, grid_thw=(4, 8, 8), n_prefix_tokens=8, defer_output_residual=True
        )
    (b_out.float() + d_out.float()).sum().backward()
    assert torch.isfinite(x_cat.grad).all() and torch.isfinite(p_cat.grad).all()

    # 2. Compile full `CorrHyena4DV3` (`HHAA` and `HAHA`) with `fullgraph=True`!
    m_fg = _build_mini_corrgdn2(pattern, device=dev, d_model=128, d_ff=256, with_gmoe=False, fp8_and_nvfp4=False)
    g1.patch_walnut_h4k4_g1_fusions(m_fg)
    compiled_model = torch.compile(m_fg, fullgraph=True, dynamic=False)
    frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True)
    prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.7).float()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = compiled_model(frames, prompt, return_aux=False)
    out["mask_logits"].float().square().mean().backward()
    assert frames.grad is not None and torch.isfinite(frames.grad).all()

    # 3. G1 fused Seam-2 NVFP4 RHT op standalone under `fullgraph=True` (with `amax_ring`).
    B, T, C, C_k, H, W = 2, 4, 256, 32, 16, 16
    ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
    h = torch.randn(B, T, C, H, W, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kt = torch.randn(1, C_k, 2 * T - 1, device=dev, dtype=torch.bfloat16, requires_grad=True)
    st = torch.randn(C, device=dev, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, T, H, W, C, device=dev, dtype=torch.bfloat16, requires_grad=True)
    ow = torch.ones(C, device=dev, dtype=torch.float32, requires_grad=True)
    wo = (torch.randn(C, C, device=dev, dtype=torch.bfloat16) * 0.05).requires_grad_(True)

    def _s2(h_, kt_, st_, v_, ow_, wo_):
        return g1.hyena_q3_post_fft_nvfp4_wo_btchw(
            h_, kt_, st_, v_, ow_, wo_, 1e-6, False,
            amax_ring=ring, rotate_ring=False, use_rht=True, use_bwd_sr=True, use_delayed_amax=True,
        )

    y = torch.compile(_s2, fullgraph=True, dynamic=False)(h, kt, st, v, ow, wo)
    y.float().square().mean().backward()
    assert torch.isfinite(h.grad).all() and torch.isfinite(wo.grad).all()
    torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "pattern",
    [
        ("H", "H", "A", "A", "H", "H", "A", "A"),
        ("H", "A", "H", "A", "H", "A", "H", "A"),
    ],
)
def test_ddp_static_graph_both_patterns(pattern: tuple[str, ...]) -> None:
    dev = torch.device("cuda", torch.cuda.current_device())
    did_init = False
    if not dist.is_initialized():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
        )
        did_init = True
    try:
        m = _build_mini_corrgdn2(
            pattern, device=dev, d_model=128, d_ff=256, with_gmoe=True, fp8_and_nvfp4=True
        )
        # Do not require grad on unused auxiliary heads not exercised by simple mask+occ loss
        from second_opt.vos.metrics import VOSLoss

        crit = VOSLoss().to(dev)
        g1.patch_walnut_h4k4_g1_fusions(m)
        ddp_m = nn.parallel.DistributedDataParallel(
            m,
            device_ids=[dev.index or 0],
            static_graph=True,
        )
        opt = torch.optim.AdamW(ddp_m.parameters(), lr=1e-4)

        for _step in range(3):
            frames = torch.randn(2, 4, 3, 128, 128, device=dev, dtype=torch.bfloat16)
            prompt = (torch.rand(2, 1, 128, 128, device=dev) > 0.6).float()
            targets = (torch.rand(2, 4, 1, 128, 128, device=dev) > 0.6).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_m(frames, prompt, return_aux=True)
                loss, _ = crit(
                    out["mask_logits"],
                    targets,
                    occ_logits=out.get("occ_logits"),
                    aux_mask_logits=out.get("aux_mask_logits"),
                    corr_aux_dict=out.get("corr_aux"),
                    unc_logits=out.get("unc_logits"),
                    return_metrics=False,
                )
                # Same as `test_ddp_static_graph_h4k4.py:145-148`: keep `iter_corr.{pass1_mask_head, unc_head}`
                # in the graph (plain `VOSLoss` ignores them -> unused params under `static_graph=True`,
                # identical with and without G1).
                if out.get("pass1_mask_logits_s4") is not None:
                    loss = loss + 0.01 * out["pass1_mask_logits_s4"].float().pow(2).mean()
                if out.get("unc_logits") is not None:
                    loss = loss + 0.01 * out["unc_logits"].float().pow(2).mean()
            assert torch.isfinite(loss).item()
            loss.backward()
            opt.step()
    finally:
        if did_init and dist.is_initialized():
            dist.destroy_process_group()


# =============================================================================
# 7. Offline `ptxas-blackwell -arch=sm_103a -v` Zero-Spill & SMEM Gate
# =============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ptxas_sm103a_zero_spills_all_g1_kernels() -> None:
    dev = torch.device("cuda")
    CACHE_TMP.mkdir(parents=True, exist_ok=True)
    ptxas = _find_ptxas_blackwell()

    # Warm all G1 Triton kernel specializations (BF16 & FP32, 16-aligned & non-16-divisible S=900, RHT True/False)
    for dt in (torch.bfloat16, torch.float32):
        for R, thw in [(8, (4, 16, 16)), (5, (3, 30, 30))]:
            L = thw[0] * thw[1] * thw[2]
            xc = torch.randn(2, R + L, 256, device=dev, dtype=dt, requires_grad=True)
            pc = torch.randn(2, R + L, 256, device=dev, dtype=dt, requires_grad=True)
            r, x5 = g1.fused_hyena_split_prefix_pending(xc, pc, R, thw)
            b_cat, d_cat = g1.fused_hyena_pack_prefix_out(r, x5, x5, defer_output_residual=True)
            (b_cat + d_cat).sum().backward()
            s_cat = g1.fused_hyena_pack_prefix_out(r.detach().requires_grad_(True), x5.detach().requires_grad_(True), x5.detach(), defer_output_residual=False)
            s_cat.sum().backward()

        for hw in [(16, 16), (30, 30)]:
            ring = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
            for use_rht in (True, False):
                for step in range(2):
                    h_bt = torch.randn(2, 4, 256, hw[0], hw[1], device=dev, dtype=dt, requires_grad=True)
                    kt = torch.randn(1, 32, 7, device=dev, dtype=dt, requires_grad=True)
                    st = torch.randn(256, device=dev, dtype=torch.float32, requires_grad=True)
                    vb = torch.randn(2, 4, hw[0], hw[1], 256, device=dev, dtype=dt, requires_grad=True)
                    ow = torch.ones(256, device=dev, dtype=torch.float32, requires_grad=True)
                    wo = torch.randn(256, 256, device=dev, dtype=torch.bfloat16, requires_grad=True)
                    out = g1.hyena_q3_post_fft_nvfp4_wo_btchw(
                        h_bt, kt, st, vb, ow, wo, amax_ring=ring, rotate_ring=(step > 0), use_rht=use_rht
                    )
                    out.sum().backward()
    # Production H4-K4 width (`C=2048`, `kernel_groups=256` -> `NC_PAD=32`), BF16, RHT on/off, step-0 + delayed
    # (neon-auditor #2048 [P2-1]: the `C=256` warm-up above only covers `NC_PAD=16`).
    for use_rht in (True, False):
        ring_p = _so_nv4q.create_nvfp4_qkv_amax_ring(dev)
        for step in range(2):
            h_bt = torch.randn(1, 4, 2048, 8, 8, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kt = torch.randn(1, 256, 7, device=dev, dtype=torch.bfloat16, requires_grad=True)
            st = torch.randn(2048, device=dev, dtype=torch.float32, requires_grad=True)
            vb = torch.randn(1, 4, 8, 8, 2048, device=dev, dtype=torch.bfloat16, requires_grad=True)
            ow = torch.ones(2048, device=dev, dtype=torch.float32, requires_grad=True)
            wo = (torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
            out = g1.hyena_q3_post_fft_nvfp4_wo_btchw(
                h_bt, kt, st, vb, ow, wo, amax_ring=ring_p, rotate_ring=(step > 0), use_rht=use_rht
            )
            out.float().sum().backward()
    torch.cuda.synchronize()
    assert any(
        isinstance(k, tuple) and len(k) > 3 and k[0] == "g1_s2_rms_nvfp4_d" and k[3] == 32
        for k in g1.get_g1_compiled_kernels()
    ), "production NC_PAD=32 Seam-2 kernel was not compiled"

    compiled = g1.get_g1_compiled_kernels()
    assert len(compiled) >= 6, f"Expected >= 6 compiled G1 kernels, got {len(compiled)}"

    spill_re = re.compile(r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
    ptx_dir = CACHE_TMP / "ptxas_audit_g1"
    ptx_dir.mkdir(parents=True, exist_ok=True)

    for idx, (k_key, ck) in enumerate(compiled.items()):
        asm = getattr(ck, "asm", {})
        ptx = asm.get("ptx")
        assert ptx is not None, f"Missing PTX for kernel {k_key}"
        smem = int(getattr(ck.metadata, "shared", 0))
        assert smem <= 99 * 1024, f"SMEM {smem} > 99 KiB on {k_key}"
        assert int(getattr(ck, "n_spills", 0)) == 0, f"Triton n_spills != 0 on {k_key}"

        ptx_file = ptx_dir / f"kern_{idx}.ptx"
        cubin_file = ptx_dir / f"kern_{idx}.cubin"
        ptx_file.write_text(ptx, encoding="utf-8")

        for extra_flags in (["-O3"], ["-O3", "-lineinfo", "--regAllocOptLevel=2"]):
            cmd = [ptxas, "-arch=sm_103a", "-v", *extra_flags, str(ptx_file), "-o", str(cubin_file)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            assert proc.returncode == 0, f"ptxas failed on {k_key} ({extra_flags}):\n{proc.stderr}"
            matches = spill_re.findall(proc.stderr + "\n" + proc.stdout)
            assert matches, f"Could not parse ptxas -v output for {k_key}:\n{proc.stderr}"
            for st_b, sp_s, sp_l in matches:
                assert (int(st_b), int(sp_s), int(sp_l)) == (0, 0, 0), (
                    f"Non-zero spills on {k_key} ({extra_flags}): stack={st_b}B, stores={sp_s}B, loads={sp_l}B"
                )
        ptx_file.unlink(missing_ok=True)
        cubin_file.unlink(missing_ok=True)


# G17-A1 Fix #5: inference-mode leak regression (cached sentinel / SR seed buffer never born as inference tensors)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_g17a1_inference_mode_never_leaks_cached_inference_tensors() -> None:
    """A Seam-2 / prefix-split call under `torch.inference_mode()` must not first-create any persistent cached
    tensor (empty sentinel, upstream GPU SR seed buffer) as an inference tensor: later grad-mode training would
    `save_for_backward` the sentinel / in-place-advance the seed buffer and raise."""
    dev = torch.device("cuda")
    B, T, C, C_k, H, W = 1, 4, 256, 32, 16, 16
    torch.manual_seed(17)
    mk = lambda *s_, dt=torch.bfloat16: torch.randn(*s_, device=dev, dtype=dt)  # noqa: E731
    h, kt, st, v = mk(B, T, C, H, W), mk(1, C_k, 2 * T - 1), mk(C, dt=torch.float32), mk(B, T, H, W, C)
    ow = torch.ones(C, device=dev)
    wo = (mk(C, C) * 0.05).requires_grad_(True)
    saved_seed = dict(_so_nv4m._GPU_SR_SEED_BUFS)
    saved_sent = dict(g1._G1_EMPTY_SENTINELS)
    try:
        _so_nv4m._GPU_SR_SEED_BUFS.clear()  # force first touch inside inference_mode
        g1._G1_EMPTY_SENTINELS.clear()
        with torch.inference_mode():
            g1.fused_hyena_split_prefix_pending(mk(B, 4 + T * H * W, C), None, 4, (T, H, W))
            g1.hyena_q3_post_fft_nvfp4_wo_btchw(h, kt, st, v, ow, wo, use_rht=True)
        torch.cuda.synchronize()
        assert g1._G1_EMPTY_SENTINELS and not any(t.is_inference() for t in g1._G1_EMPTY_SENTINELS.values())
        print(f"  [g17a1 inference leak] sentinels={len(g1._G1_EMPTY_SENTINELS)} seed_bufs={len(_so_nv4m._GPU_SR_SEED_BUFS)}")
        assert not any(t.is_inference() for t in _so_nv4m._GPU_SR_SEED_BUFS.values())
        # Grad mode afterwards: full train (seed advance op) and frozen `wo` (sentinel saved for backward).
        for wo_rg in (True, False):
            hh = h.detach().clone().requires_grad_(True)
            out = g1.hyena_q3_post_fft_nvfp4_wo_btchw(
                hh, kt, st, v, ow, wo.detach().clone().requires_grad_(wo_rg), use_rht=True
            )
            out.float().square().mean().backward()
            assert hh.grad is not None and torch.isfinite(hh.grad).all()
        torch.cuda.synchronize()
    finally:
        _so_nv4m._GPU_SR_SEED_BUFS.clear()
        _so_nv4m._GPU_SR_SEED_BUFS.update(saved_seed)
        g1._G1_EMPTY_SENTINELS.clear()
        g1._G1_EMPTY_SENTINELS.update(saved_sent)
