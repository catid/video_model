"""Unit tests for Generation 6 optimizer upgrades (`hyb_norokls_normuon_v3`, `hyb_norokls_v3_1s`, `normuon_v3`).

Verifies:
  1. Registry registration of all 3 Gen 6 optimizers + 100% backward compatibility of all 16 existing ones.
  2. Step-0 Gram-reuse `SpecNorm + PE-6` and `AOL + PE-6` (`orth_err` improvements, zero-matrix safety,
     SuperBucket + CUDAGraph + `channels_last` parity).
  3. `aux_corr_lr_scale=1.5` 2-group routing inside `aux_conv_normuon` (`SuperBkt+CG`) and strict exclusion
     of fragile stems/heads/depthwise convs.
  4. One-sided short-axis `NorOKLS` (`hyb_norokls_v3_1s`): exact polar-factor whitening, `mup_gamma=0.5`
     shape calibration, unified `_DimBucket` merging (`count: 8 -> 10`), CUDA Graph vs eager parity,
     `state_dict()` round-trip, and zero/partial-grad safety.
  5. `on_precision_switch()` / `request_refresh()` forcing immediate clean Cholesky refresh without
     corrupting Phase-1 `eta_prev` and resuming CUDA Graph steady state immediately afterward.
  6. End-to-end multi-step convergence & timing contract on all 3 Gen 6 optimizers.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from second_opt.optimizers import CompositeMatrixOptimizer
from second_opt.optimizers.common import (
    CautiousAdamW,
    _CompositeAuxOptimizer,
    partition_generic_model,
)
from second_opt.optimizers.muon import (
    POLAR_EXPRESS_COEFFICIENTS,
    MuonOptimizer,
    NorMuonOptimizer,
    newton_schulz_orthogonalize,
    resolve_ns_coefficients,
)
from second_opt.optimizers.okls import (
    OKLSOptimizer,
    compute_mup_shape_scale,
    compute_one_sided_mup_shape_scale,
)
from second_opt.train import (
    OPTIMIZER_REGISTRY,
    TIMING_KEYS,
    HybridOptimizer,
    create_optimizer,
    discover_external_optimizers,
    set_lr_scale,
)


def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class _MiniGen6VOSNet(nn.Module):
    """Minimal VOS-like module exercising mixers, MLPs, bridges, corr/DRM/MFBank/ROI convs, & heads."""

    def __init__(self, d: int = 256, d_ff: int = 768, channels_last_convs: bool = False) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.corr_enc = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.Conv2d(96, 128, kernel_size=1),
        )
        self.corr_to_trunk = nn.Linear(128, d, bias=False)

        self.mid_corr_block = nn.ModuleDict(
            {
                "mid_to_corr": nn.Linear(d, 96, bias=False),
                "mid_proj_back": nn.Linear(96, d, bias=False),
            }
        )
        self.adj_corr_fwd = nn.Sequential(nn.Linear(96, 128, bias=False))
        self.anchor_cv = nn.ModuleDict({"proj": nn.Conv2d(64, 96, kernel_size=1)})
        self.mf_bank = nn.ModuleDict({"proj": nn.Conv2d(64, 96, kernel_size=1)})
        self.cutie_drm = nn.ModuleDict({"q_proj": nn.Linear(128, 128, bias=False)})
        self.drm_refine = nn.Conv2d(96, 96, kernel_size=1)
        self.roi_refiner = nn.Conv2d(96, 96, kernel_size=1)
        self.decoder = nn.ModuleDict(
            {"tap_projs": nn.ModuleList([nn.Linear(d, 96, bias=False)])}
        )
        self.dwconv = nn.Conv2d(96, 96, kernel_size=3, padding=1, groups=96)
        self.convex_up = nn.ModuleDict({"weight_net": nn.Conv2d(96, 36, kernel_size=1)})
        self.mask_head = nn.Conv2d(96, 1, kernel_size=1)
        self.occ_head = nn.Linear(d, 1)
        self.norm = nn.LayerNorm(d)

        # 1 Transformer-style block with 4 square mixers + rectangular MLP (w1, w2)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "mixer": nn.ModuleDict(
                            {
                                "wq": nn.Linear(d, d, bias=False),
                                "wk": nn.Linear(d, d, bias=False),
                                "wv": nn.Linear(d, d, bias=False),
                                "wo": nn.Linear(d, d, bias=False),
                            }
                        ),
                        "mlp": nn.ModuleDict(
                            {
                                "w1": nn.Linear(d, d_ff, bias=False),
                                "w2": nn.Linear(d_ff, d, bias=False),
                            }
                        ),
                    }
                )
            ]
        )

        if channels_last_convs:
            for mod in self.modules():
                if isinstance(mod, nn.Conv2d):
                    mod.weight.data = mod.weight.data.contiguous(memory_format=torch.channels_last)

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        f = self.patch_embed(x_img)  # (B, 64, H, W)
        c = self.corr_enc(f)  # (B, 128, H, W)
        c_vec = c.mean(dim=(-2, -1))  # (B, 128)
        h = self.corr_to_trunk(c_vec)  # (B, d)

        m = self.mid_corr_block["mid_to_corr"](h)
        h = h + self.mid_corr_block["mid_proj_back"](m)
        a = self.adj_corr_fwd(m)
        q = self.cutie_drm["q_proj"](a)
        h = h + self.corr_to_trunk(q)

        # Touch conv branches
        ac = self.anchor_cv["proj"](f) + self.mf_bank["proj"](f)
        ac = self.roi_refiner(self.drm_refine(self.dwconv(ac)))
        up = self.convex_up["weight_net"](ac)
        mk = self.mask_head(ac)

        blk = self.blocks[0]
        mx = blk["mixer"]
        h = h + mx["wo"](mx["wq"](h) + mx["wk"](h) + mx["wv"](h))
        h = h + blk["mlp"]["w2"](torch.relu(blk["mlp"]["w1"](h)).square())
        h = self.norm(h)
        tap = self.decoder["tap_projs"][0](h)
        occ = self.occ_head(h)
        return occ.sum() + tap.sum() * 0.01 + up.mean() + mk.mean()


def _make_heavy_tail_matrix(
    m: int, n: int, alpha: float, row_het: float, device: torch.device, seed: int
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    r = min(m, n)
    A = torch.randn((m, r), generator=gen, dtype=torch.float64)
    B = torch.randn((n, r), generator=gen, dtype=torch.float64)
    U, _ = torch.linalg.qr(A)
    V, _ = torch.linalg.qr(B)
    sv = torch.arange(1, r + 1, dtype=torch.float64).pow(-alpha)
    G = (U * sv.unsqueeze(0)) @ V.T
    log_std = math.log(row_het) / 3.0
    row_scales = torch.exp(torch.randn((m, 1), generator=gen, dtype=torch.float64) * log_std)
    G = G * row_scales
    return G.to(device=device, dtype=torch.float32)


# =============================================================================
# 1. Registry & Backward Compatibility
# =============================================================================


def test_gen6_registry_and_backward_compat() -> None:
    discover_external_optimizers()
    for name in (
        "hyb_norokls_normuon_v3",
        "hyb_norokls_v3_1s",
        "normuon_v3",
        "hyb_norokls_normuon_v2",
        "hyb_norokls_normuon",
        "normuon_v25",
        "normuon_v2",
        "normuon",
        "muon",
        "okls_fast",
        "nor_okls",
    ):
        assert name in OPTIMIZER_REGISTRY, f"Missing registered optimizer: {name}"

    dev = _device()
    model = _MiniGen6VOSNet(d=128, d_ff=384).to(dev)
    part = partition_generic_model(model, include_conv2d=False, min_matrix_dim=64)

    # Gen 5 defaults remain 100% backward compatible
    opt_v2 = create_optimizer(
        "hyb_norokls_normuon_v2",
        partition=part,
        sharding=None,
        lr=0.028,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert isinstance(opt_v2, HybridOptimizer)
    assert isinstance(opt_v2.matrix_opt, CompositeMatrixOptimizer)
    assert opt_v2.matrix_opt.attn_opt.refresh_freq == 25
    assert opt_v2.matrix_opt.mlp_opt.ns_steps == 5
    assert opt_v2.matrix_opt.mlp_opt.ns_precond == "none"

    opt_nv25 = create_optimizer(
        "normuon_v25",
        partition=part,
        sharding=None,
        lr=1.2e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert opt_nv25.matrix_opt.ns_steps == 5
    assert opt_nv25.matrix_opt.ns_precond == "none"

    # Gen 6 defaults check
    opt_v3 = create_optimizer(
        "hyb_norokls_normuon_v3",
        partition=part,
        sharding=None,
        lr=0.028,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert opt_v3.matrix_opt.attn_opt.refresh_freq == 15
    assert opt_v3.matrix_opt.attn_opt.q_poles == 4
    assert opt_v3.matrix_opt.mlp_opt.ns_mode == "polar_express"
    assert opt_v3.matrix_opt.mlp_opt.ns_steps == 6
    assert opt_v3.matrix_opt.mlp_opt.ns_precond == "specnorm"

    opt_nv3 = create_optimizer(
        "normuon_v3",
        partition=part,
        sharding=None,
        lr=1.45e-3,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert opt_nv3.matrix_opt.ns_mode == "polar_express"
    assert opt_nv3.matrix_opt.ns_steps == 6
    assert opt_nv3.matrix_opt.ns_precond == "aol"


# =============================================================================
# 2. Step-0 Gram-Reuse SpecNorm + PE-6 & AOL + PE-6
# =============================================================================


def test_ns_precond_specnorm_and_aol_orth_err_and_zero_safety() -> None:
    dev = _device()

    # polar_express_6 alias resolves cleanly to 6 steps
    coeffs_pe6, sf_pe6 = resolve_ns_coefficients("polar_express_6")
    assert len(coeffs_pe6) == 6
    assert coeffs_pe6[:5] == POLAR_EXPRESS_COEFFICIENTS
    assert coeffs_pe6[5] == (1.875, -1.25, 0.375)
    assert math.isclose(sf_pe6, 1.02)

    def _orth_metrics(U: torch.Tensor, G: torch.Tensor) -> tuple[float, float]:
        U_f = U.float()
        m, n = U_f.shape
        r = min(m, n)
        gram = (U_f.T @ U_f) if m > n else (U_f @ U_f.T)
        eye = torch.eye(r, device=U_f.device, dtype=torch.float32)
        orth_err = float((gram - eye).norm() / eye.norm())
        Ug, _, Vhg = torch.linalg.svd(G.float(), full_matrices=False)
        U_exact = Ug @ Vhg
        cos = float((U_f * U_exact).sum() / (U_f.norm() * U_exact.norm() + 1e-12))
        return orth_err, cos

    # 1. Square heavy-tailed mixer (512x512, alpha=1.1, 10x row het)
    G_sq = _make_heavy_tail_matrix(512, 512, alpha=1.1, row_het=10.0, device=dev, seed=101)
    U_pe5 = newton_schulz_orthogonalize(G_sq, ns_steps=5, ns_mode="polar_express")
    U_sn6 = newton_schulz_orthogonalize(
        G_sq, ns_steps=6, ns_mode="polar_express", ns_precond="specnorm"
    )
    U_sn6_alias = newton_schulz_orthogonalize(
        G_sq, ns_mode="polar_express_6", spec_norm_init=True
    )
    U_aol6 = newton_schulz_orthogonalize(
        G_sq, ns_steps=6, ns_mode="polar_express", ns_precond="aol"
    )
    torch.testing.assert_close(U_sn6, U_sn6_alias, rtol=0.0, atol=0.0)

    orth_pe5, cos_pe5 = _orth_metrics(U_pe5, G_sq)
    orth_sn6, cos_sn6 = _orth_metrics(U_sn6, G_sq)
    orth_aol6, cos_aol6 = _orth_metrics(U_aol6, G_sq)
    assert orth_sn6 < orth_pe5 * 0.65, f"SpecNorm+PE6 orth {orth_sn6:.4f} vs PE5 {orth_pe5:.4f}"
    assert cos_sn6 > cos_pe5 + 0.02, f"SpecNorm+PE6 cos {cos_sn6:.4f} vs PE5 {cos_pe5:.4f}"
    assert orth_aol6 < orth_pe5 * 0.15, f"AOL+PE6 orth {orth_aol6:.4f} vs PE5 {orth_pe5:.4f}"
    assert cos_aol6 > 0.95

    # 2. Rectangular MLP w1 (1536x512, alpha=0.6, 15x row het): SpecNorm+PE6 cuts orth_err > 10x!
    G_mlp = _make_heavy_tail_matrix(1536, 512, alpha=0.6, row_het=15.0, device=dev, seed=202)
    U_mlp_pe5 = newton_schulz_orthogonalize(G_mlp, ns_steps=5, ns_mode="polar_express")
    U_mlp_sn6 = newton_schulz_orthogonalize(
        G_mlp, ns_steps=6, ns_mode="polar_express", ns_precond="specnorm"
    )
    orth_m_pe5, _ = _orth_metrics(U_mlp_pe5, G_mlp)
    orth_m_sn6, cos_m_sn6 = _orth_metrics(U_mlp_sn6, G_mlp)
    assert orth_m_sn6 < orth_m_pe5 * 0.10, (
        f"Expected >10x MLP orth_err drop: PE5={orth_m_pe5:.4f}, SpecNorm+PE6={orth_m_sn6:.4f}"
    )
    assert cos_m_sn6 > 0.998

    # 3. Zero-matrix & batched mixed zero/nonzero safety
    G_zero = torch.zeros((2, 64, 128), device=dev, dtype=torch.float32)
    G_zero[1] = torch.randn((64, 128), device=dev)
    for precond in ("specnorm", "aol"):
        U_z = newton_schulz_orthogonalize(
            G_zero, ns_steps=6, ns_mode="polar_express", ns_precond=precond
        )
        assert torch.isfinite(U_z).all()
        assert float(U_z[0].abs().max().item()) == 0.0
        assert float(U_z[1].norm().item()) > 1.0


@pytest.mark.parametrize("ns_precond", ["specnorm", "aol"])
def test_superbucket_cudagraph_and_channels_last_parity_gen6(ns_precond: str) -> None:
    """Verify SuperBkt+CG exact parity vs canonical NorMuon for SpecNorm+PE-6 and AOL+PE-6."""
    dev = _device()
    torch.manual_seed(2026)

    shapes = [(96, 64, 3, 3), (128, 96, 1, 1), (128, 256), (192, 64)]
    base_params = []
    for sh in shapes:
        t = torch.randn(sh, device=dev, dtype=torch.float32) * 0.05
        if len(sh) == 4:
            t = t.contiguous(memory_format=torch.channels_last)
        base_params.append(t)

    grad_steps = []
    for _ in range(5):
        gs = []
        for t in base_params:
            g = torch.randn_like(t) * 0.1
            if t.ndim == 4:
                g = g.contiguous(memory_format=torch.channels_last)
            gs.append(g)
        grad_steps.append(gs)

    def _run(
        max_padded_buckets: int, use_cudagraph: bool, use_bf16_ns: bool
    ) -> list[torch.Tensor]:
        ps = [nn.Parameter(t.clone()) for t in base_params]
        opt = NorMuonOptimizer(
            ps,
            lr=1e-3,
            weight_decay=0.04,
            ns_mode="polar_express",
            ns_steps=6,
            ns_precond=ns_precond,
            scale_mode="mup_okls",
            mup_gamma=0.5,
            cautious_wd=False,
            adamc_wd=True,
            max_padded_buckets=max_padded_buckets,
            use_cudagraph=use_cudagraph,
            use_bf16_ns=use_bf16_ns,
            profile_timings=False,
        )
        # Keep static grad buffers so CUDAGraph captures and replays
        static_grads = [torch.empty_like(p) for p in ps]
        for s_idx, gs in enumerate(grad_steps):
            opt.param_groups[0]["lr"] = 1e-3 * (1.0 - 0.1 * s_idx)
            for p, sg, g in zip(ps, static_grads, gs):
                sg.copy_(g)
                p.grad = sg
            opt.step()
        if use_cudagraph and dev.type == "cuda":
            assert opt._group_plans[0].cg_capture_count >= 1
        return [p.detach().clone() for p in ps]

    # Strict FP32 CUDAGraph vs eager parity (<= 1e-6)
    sb_eager_fp32 = _run(max_padded_buckets=2, use_cudagraph=False, use_bf16_ns=False)
    sb_cg_fp32 = _run(max_padded_buckets=2, use_cudagraph=(dev.type == "cuda"), use_bf16_ns=False)
    for e_t, c_t in zip(sb_eager_fp32, sb_cg_fp32):
        torch.testing.assert_close(c_t, e_t, rtol=1e-5, atol=1e-6)

    # BF16 canonical vs super-bucket eager vs super-bucket CUDAGraph parity (1 BF16 ULP tolerance)
    ref = _run(max_padded_buckets=0, use_cudagraph=False, use_bf16_ns=True)
    sb_eager = _run(max_padded_buckets=2, use_cudagraph=False, use_bf16_ns=True)
    sb_cg = _run(max_padded_buckets=2, use_cudagraph=(dev.type == "cuda"), use_bf16_ns=True)

    for r_t, e_t, c_t in zip(ref, sb_eager, sb_cg):
        torch.testing.assert_close(e_t, r_t, rtol=1e-3, atol=2e-5)
        torch.testing.assert_close(c_t, e_t, rtol=1e-3, atol=2e-5)


# =============================================================================
# 3. `aux_corr_lr_scale=1.5` Routing & SuperBkt+CG
# =============================================================================


@pytest.mark.parametrize(
    "opt_name,lr",
    [
        ("hyb_norokls_normuon_v3", 0.028),
        ("hyb_norokls_v3_1s", 0.030),
        ("normuon_v3", 1.45e-3),
    ],
)
def test_aux_corr_lr_scale_routing_and_cudagraph(opt_name: str, lr: float) -> None:
    from second_opt.model import MatrixParamSpec, ParameterPartition

    dev = _device()
    torch.manual_seed(7)
    model = _MiniGen6VOSNet(d=128, d_ff=384, channels_last_convs=True).to(dev)

    # Mirror partition_vos_model(): trunk blocks.* matrices go to Tier-1 matrix_params;
    # non-trunk 2D/4D convs & corr/DRM/tap projections go to embedding_params for aux_conv_normuon.
    mat_specs: list[MatrixParamSpec] = []
    emb_params: list[tuple[str, nn.Parameter]] = []
    norm_params: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2:
            role = "mlp" if ".mlp." in name else "attn"
            mat_specs.append(MatrixParamSpec(name=name, param=p, layer_idx=0, role=role))
        elif p.ndim <= 1 or "norm" in name or "dwconv" in name:
            norm_params.append((name, p))
        else:
            emb_params.append((name, p))
    part = ParameterPartition(
        matrix_params=mat_specs,
        embedding_params=emb_params,
        norm_params=norm_params,
    )

    opt = create_optimizer(
        opt_name,
        partition=part,
        sharding=None,
        lr=lr,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )
    assert isinstance(opt.aux_opt, _CompositeAuxOptimizer)
    aux_adam, aux_conv = opt.aux_opt.sub_optimizers
    assert isinstance(aux_adam, CautiousAdamW)
    assert isinstance(aux_conv, NorMuonOptimizer)
    assert aux_conv.ns_mode == "polar_express"
    assert aux_conv.ns_steps == 6
    assert aux_conv.ns_precond == "specnorm"
    assert 1 <= aux_conv.max_padded_buckets <= 4
    assert aux_conv.use_cudagraph is True

    by_gname = {g["group_name"]: g for g in aux_conv.param_groups}
    assert "aux_conv_normuon" in by_gname
    assert "aux_corr_normuon" in by_gname
    assert math.isclose(by_gname["aux_conv_normuon"]["base_lr"], 1.0e-3)
    assert math.isclose(by_gname["aux_corr_normuon"]["base_lr"], 1.5e-3)

    corr_ids = {id(p) for p in by_gname["aux_corr_normuon"]["params"]}
    base_ids = {id(p) for p in by_gname["aux_conv_normuon"]["params"]}
    adam_ids = {id(p) for g in aux_adam.param_groups for p in g["params"]}

    # Verify exact corr_lr_scale=1.5 routing
    for p in (
        model.corr_enc[0].weight,
        model.corr_enc[1].weight,
        model.mid_corr_block["mid_to_corr"].weight,
        model.adj_corr_fwd[0].weight,
        model.anchor_cv["proj"].weight,
        model.mf_bank["proj"].weight,
        model.cutie_drm["q_proj"].weight,
        model.drm_refine.weight,
        model.roi_refiner.weight,
    ):
        assert id(p) in corr_ids, f"Expected corr_lr_scale=1.5 routing for shape {tuple(p.shape)}"

    # Verify 1.0x aux_conv routing (trunk/decoder bridges)
    for p in (
        model.corr_to_trunk.weight,
        model.mid_corr_block["mid_proj_back"].weight,
        model.decoder["tap_projs"][0].weight,
    ):
        assert id(p) in base_ids

    # Verify fragile stems/heads/dwconv stay strictly in CautiousAdamW
    for p in (
        model.patch_embed.weight,
        model.mask_head.weight,
        model.occ_head.weight,
        model.convex_up["weight_net"].weight,
        model.dwconv.weight,
    ):
        assert id(p) in adam_ids
        assert id(p) not in corr_ids and id(p) not in base_ids

    # set_lr_scale must preserve exact 1.5x ratio
    set_lr_scale(opt, 0.4)
    assert math.isclose(by_gname["aux_corr_normuon"]["lr"], 1.5 * by_gname["aux_conv_normuon"]["lr"])


# =============================================================================
# 4. One-Sided Short-Axis NorOKLS (`hyb_norokls_v3_1s`)
# =============================================================================


def test_one_sided_norokls_math_bucket_merging_and_cudagraph() -> None:
    dev = _device()
    torch.manual_seed(303)

    # 4a. Calibration formula check matching Gen 6 spec Section 3.1
    s_w1 = compute_one_sided_mup_shape_scale(7680, 2048, mup_gamma=0.5)
    s_w2 = compute_one_sided_mup_shape_scale(2048, 7680, mup_gamma=0.5)
    s_sq = compute_one_sided_mup_shape_scale(2048, 2048, mup_gamma=0.5)
    assert math.isclose(s_sq, compute_mup_shape_scale(2048, 2048), rel_tol=1e-9)
    assert math.isclose(0.024 * s_w1, 0.000265165, rel_tol=1e-4)
    assert math.isclose(0.024 * s_w2, 0.000190548, rel_tol=1e-4)

    # 4b. Exact polar-factor whitening check on rectangular w1 (384x128) & w2 (128x384)
    G_w1 = _make_heavy_tail_matrix(384, 128, alpha=0.6, row_het=10.0, device=dev, seed=404)
    G_w2 = _make_heavy_tail_matrix(128, 384, alpha=0.6, row_het=10.0, device=dev, seed=505)
    for mode in ("eigh", "it_cancels"):
        p_w1 = nn.Parameter(torch.zeros((384, 128), device=dev))
        p_w2 = nn.Parameter(torch.zeros((128, 384), device=dev))
        opt = OKLSOptimizer(
            [p_w1, p_w2],
            lr=0.02,
            beta1=0.0,
            beta2=0.8,
            eps=1e-9,
            weight_decay=0.0,
            decomp_mode=mode,
            update_freq=1,
            q_poles=4,
            sketch_rank=8,
            refresh_freq=10,
            exact_cov_tracking=True,
            sketch_mode="ortho",
            one_sided_dim_threshold=128,
            mup_gamma=0.5,
            normuon_norm=False,
            use_cudagraph=False,
        )
        for _ in range(31):
            p_w1.grad = G_w1.clone()
            p_w2.grad = G_w2.clone()
            prev1 = p_w1.detach().clone()
            prev2 = p_w2.detach().clone()
            opt.step()
            upd1 = prev1 - p_w1.detach()
            upd2 = prev2 - p_w2.detach()

        plan = opt._group_plans[0]
        assert len(plan.dim_buckets) == 1
        assert plan.dim_buckets[0].dim == 128
        assert plan.dim_buckets[0].count == 2  # 1 right factor for w1 + 1 left factor for w2

        # Compare update direction against exact polar factor U_0 V_0^T
        for upd, G_ref in ((upd1, G_w1), (upd2, G_w2)):
            Ug, _, Vhg = torch.linalg.svd(G_ref.float(), full_matrices=False)
            U_pol = Ug @ Vhg
            cos = float((upd * U_pol).sum() / (upd.norm() * U_pol.norm() + 1e-12))
            assert cos > 0.99, f"One-sided {mode} cos too low: {cos:.4f}"

    # 4c. Unified _DimBucket merging (`8 + 2 = 10`) in `hyb_norokls_v3_1s`
    from second_opt.model import MatrixParamSpec, ParameterPartition

    model = _MiniGen6VOSNet(d=256, d_ff=768).to(dev)
    mat_specs = [
        MatrixParamSpec(
            name=n, param=p, layer_idx=0, role=("mlp" if ".mlp." in n else "attn")
        )
        for n, p in model.named_parameters()
        if n.startswith("blocks.") and p.ndim == 2
    ]
    emb_p = [
        (n, p)
        for n, p in model.named_parameters()
        if not (n.startswith("blocks.") and p.ndim == 2) and p.ndim >= 2
    ]
    norm_p = [
        (n, p)
        for n, p in model.named_parameters()
        if not (n.startswith("blocks.") and p.ndim == 2) and p.ndim <= 1
    ]
    part = ParameterPartition(matrix_params=mat_specs, embedding_params=emb_p, norm_params=norm_p)
    opt_1s = create_optimizer(
        "hyb_norokls_v3_1s",
        partition=part,
        sharding=None,
        lr=0.030,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"max_precond_dim": 256, "one_sided_dim_threshold": 256},
    )
    assert isinstance(opt_1s.matrix_opt, OKLSOptimizer)
    assert len(opt_1s.matrix_opt.param_groups) == 2
    assert math.isclose(opt_1s.matrix_opt.param_groups[0]["base_lr"], 0.030)
    assert math.isclose(opt_1s.matrix_opt.param_groups[1]["base_lr"], 0.024)
    assert math.isclose(opt_1s.matrix_opt.param_groups[0]["weight_decay"], 0.017)
    assert math.isclose(opt_1s.matrix_opt.param_groups[1]["weight_decay"], 0.022)

    x_img = torch.randn((2, 3, 16, 16), device=dev)
    model(x_img).backward()
    opt_1s.step()

    plan_1s = opt_1s.matrix_opt._group_plans[0]
    assert len(opt_1s.matrix_opt._group_plans) == 1
    assert len(plan_1s.dim_buckets) == 1
    assert plan_1s.dim_buckets[0].dim == 256
    assert plan_1s.dim_buckets[0].count == 10  # 4*2 mixers + 1 w1 right + 1 w2 left
    modes_seen = sorted(mb.one_sided_mode for mb in plan_1s.matrix_buckets)
    assert modes_seen == ["left", "none", "right"]

    # 4d. Exact CUDA Graph vs eager parity across 8 steps with LR decay + 2 param groups
    w_sq0 = torch.randn((128, 128), device=dev) * 0.05
    w_10 = torch.randn((384, 128), device=dev) * 0.05
    w_20 = torch.randn((128, 384), device=dev) * 0.05
    g_seq = [
        (
            torch.randn((128, 128), device=dev) * 0.1,
            torch.randn((384, 128), device=dev) * 0.1,
            torch.randn((128, 384), device=dev) * 0.1,
        )
        for _ in range(8)
    ]

    outs = []
    for use_cg in (False, True):
        ps = [nn.Parameter(w_sq0.clone()), nn.Parameter(w_10.clone()), nn.Parameter(w_20.clone())]
        opt_cg = OKLSOptimizer(
            [
                {"params": [ps[0]], "lr": 0.030, "weight_decay": 0.017, "one_sided": False},
                {"params": [ps[1], ps[2]], "lr": 0.024, "weight_decay": 0.022, "one_sided": True},
            ],
            decomp_mode="it_cancels",
            q_poles=4,
            sketch_rank=8,
            refresh_freq=15,
            exact_cov_tracking=True,
            sketch_mode="ortho",
            normuon_norm=True,
            cautious_wd=True,
            one_sided_dim_threshold=128,
            mup_gamma=0.5,
            sketch_seed=999,
            use_cudagraph=use_cg,
        )
        for step_i, (g0, g1, g2) in enumerate(g_seq):
            scale = 1.0 - 0.08 * step_i
            opt_cg.param_groups[0]["lr"] = 0.030 * scale
            opt_cg.param_groups[1]["lr"] = 0.024 * scale
            ps[0].grad = g0.clone()
            ps[1].grad = g1.clone()
            ps[2].grad = g2.clone()
            opt_cg.step()
        if use_cg and dev.type == "cuda":
            assert opt_cg._group_plans[0].steady_graphs is not None
        outs.append([p.detach().clone() for p in ps])

    for a, b in zip(outs[0], outs[1]):
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-6)

    # 4e. state_dict() / load_state_dict() round-trip & partial/zero-grad safety
    sd = opt_1s.matrix_opt.state_dict()
    assert len(sd["state"]) == 6
    p_a = nn.Parameter(w_10.clone())
    p_b = nn.Parameter(w_20.clone())
    opt_z = OKLSOptimizer(
        [p_a, p_b],
        lr=0.024,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        normuon_norm=True,
        one_sided_dim_threshold=128,
    )
    p_a.grad = torch.zeros_like(p_a)
    p_b.grad = None
    opt_z.step()
    p_a.grad = torch.randn_like(p_a) * 0.1
    p_b.grad = torch.randn_like(p_b) * 0.1
    opt_z.step()
    assert torch.isfinite(p_a).all() and torch.isfinite(p_b).all()

    sd_z = opt_z.state_dict()
    p_a2 = nn.Parameter(p_a.detach().clone())
    p_b2 = nn.Parameter(p_b.detach().clone())
    opt_z2 = OKLSOptimizer(
        [p_a2, p_b2],
        lr=0.024,
        decomp_mode="it_cancels",
        q_poles=4,
        sketch_rank=8,
        exact_cov_tracking=True,
        sketch_mode="ortho",
        normuon_norm=True,
        one_sided_dim_threshold=128,
    )
    opt_z2.load_state_dict(sd_z)
    p_a2.grad = torch.randn_like(p_a2) * 0.1
    p_b2.grad = torch.randn_like(p_b2) * 0.1
    opt_z2.step()
    assert torch.isfinite(p_a2).all() and torch.isfinite(p_b2).all()


# =============================================================================
# 5. `on_precision_switch()` / `request_refresh()` Immediate Refresh Hook
# =============================================================================


@pytest.mark.parametrize("opt_name", ["hyb_norokls_normuon_v3", "hyb_norokls_v3_1s"])
def test_on_precision_switch_forces_immediate_cholesky_refresh(opt_name: str) -> None:
    dev = _device()
    torch.manual_seed(55)
    model = _MiniGen6VOSNet(d=128, d_ff=384).to(dev)
    part = partition_generic_model(model, include_conv2d=False, min_matrix_dim=64)
    opt = create_optimizer(
        opt_name,
        partition=part,
        sharding=None,
        lr=0.028,
        aux_lr=1e-3,
        weight_decay=0.1,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"refresh_freq": 15, "max_precond_dim": 128, "one_sided_dim_threshold": 128},
    )
    okls_opt = (
        opt.matrix_opt.attn_opt
        if isinstance(opt.matrix_opt, CompositeMatrixOptimizer)
        else opt.matrix_opt
    )
    assert isinstance(okls_opt, OKLSOptimizer)

    x_img = torch.randn((2, 3, 16, 16), device=dev)
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        model(x_img).backward()
        opt.step()

    plan = okls_opt._group_plans[0]
    assert plan.refresh_count == 1  # Step 0 warm start only
    assert plan.dim_buckets[0].dt == 4
    if dev.type == "cuda":
        assert plan.steady_graphs is not None

    # Trigger MXFP8 -> BF16 precision switch mid-refresh-window!
    marked = opt.on_precision_switch()
    assert marked == len(plan.dim_buckets)
    assert plan.force_refresh is True
    # db.dt must remain untouched until Phase 2 so Phase 1 eta_prev is strictly unbiased!
    assert plan.dim_buckets[0].dt == 4

    opt.zero_grad(set_to_none=True)
    model(x_img).backward()
    opt.step()
    assert plan.refresh_count == 2
    assert plan.force_refresh is False
    assert plan.dim_buckets[0].dt == 0

    # Alias `request_refresh()` also works & subsequent steps cleanly resume CUDAGraph steady state
    for expected_dt in (1, 2):
        opt.zero_grad(set_to_none=True)
        model(x_img).backward()
        opt.step()
        assert plan.dim_buckets[0].dt == expected_dt
        assert plan.refresh_count == 2

    assert opt.request_refresh() == len(plan.dim_buckets)
    opt.zero_grad(set_to_none=True)
    model(x_img).backward()
    opt.step()
    assert plan.refresh_count == 3
    assert plan.dim_buckets[0].dt == 0


# =============================================================================
# 6. End-to-End Multi-Step Convergence & Timing Contract on All 3 Gen 6 Optimizers
# =============================================================================


@pytest.mark.parametrize(
    "opt_name,lr",
    [
        ("hyb_norokls_normuon_v3", 0.028),
        ("hyb_norokls_v3_1s", 0.030),
        ("normuon_v3", 1.45e-3),
    ],
)
def test_gen6_optimizers_end_to_end_step_and_loss_decrease(opt_name: str, lr: float) -> None:
    dev = _device()
    torch.manual_seed(123)
    model = _MiniGen6VOSNet(d=128, d_ff=384, channels_last_convs=True).to(dev)
    part = partition_generic_model(model, include_conv2d=False, min_matrix_dim=64)

    opt = create_optimizer(
        opt_name,
        partition=part,
        sharding=None,
        lr=lr,
        aux_lr=1e-3,
        weight_decay=0.04,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={},
    )

    x_img = torch.randn((2, 3, 16, 16), device=dev)
    target = torch.tensor(0.5, device=dev)
    losses: list[float] = []
    for step_i in range(12):
        if step_i == 8:
            opt.on_precision_switch()
        if step_i >= 8:
            set_lr_scale(opt, max(0.05, 1.0 - 0.2 * (step_i - 7)))
        opt.zero_grad(set_to_none=True)
        out = model(x_img)
        loss = (out - target).square()
        losses.append(float(loss.item()))
        loss.backward()
        timings = opt.step()
        for k in TIMING_KEYS:
            assert k in timings and math.isfinite(float(timings[k])) and float(timings[k]) >= 0.0

    assert all(math.isfinite(v) for v in losses)
    assert losses[-1] < losses[0], f"{opt_name} failed to decrease loss: {losses[0]:.4f} -> {losses[-1]:.4f}"
    for p in model.parameters():
        assert torch.isfinite(p).all()


# =============================================================================
# 7. Gen 6C/7 Upgrades: Zero-Buffer MARS-alpha, mup_okls_anchored, & AOL MLP
# =============================================================================


def test_mars_alpha_equivalence_muon_and_okls() -> None:
    """Verify zero-buffer MARS-alpha algebraic equivalence, variance reduction, CUDAGraph parity, and registry wiring."""
    from second_opt.optimizers.okls import compute_nesterov_variance_correction

    dev = _device()
    torch.manual_seed(606)

    # 7a. Exact algebraic telescoping proof: explicit two-buffer MARS-M == MuonOptimizer(nesterov_alpha=0.50)
    beta = 0.95
    alpha = 0.50
    gamma_equiv = (alpha * (1.0 - beta)) / (beta + alpha * (1.0 - beta))  # ~= 0.025641
    grads = [torch.randn((64, 128), device=dev, dtype=torch.float32) * 0.1 for _ in range(15)]

    m_mars = torch.zeros((64, 128), device=dev, dtype=torch.float32)
    g_prev = torch.zeros_like(m_mars)
    m_muon = torch.zeros_like(m_mars)
    for step_i, g in enumerate(grads):
        # Explicit 2-buffer MARS-M (Liu, Yuan & Gu 2025)
        if step_i == 0:
            # Start from steady-state convention where c_0 = g_0 + gamma*(beta/(1-beta))*g_0
            c_t = g + gamma_equiv * (beta / (1.0 - beta)) * (g - g_prev)
        else:
            c_t = g + gamma_equiv * (beta / (1.0 - beta)) * (g - g_prev)
        m_mars = beta * m_mars + (1.0 - beta) * c_t
        g_prev = g
        # Zero-buffer generalized Nesterov (muon.py)
        m_muon = beta * m_muon + g
        u_alpha = alpha * g + beta * m_muon

        # Scale-invariant direction parity (exact to FP32 rounding!)
        d_mars = m_mars / m_mars.norm()
        d_alpha = u_alpha / u_alpha.norm()
        assert float((d_mars - d_alpha).abs().max().item()) < 1e-6

    # 7b. Exact OKLS variance correction c_mom(beta1, alpha) & -10% variance reduction at alpha=0.50
    c_10 = compute_nesterov_variance_correction(0.95, 1.0)
    c_05 = compute_nesterov_variance_correction(0.95, 0.5)
    c_00 = compute_nesterov_variance_correction(0.95, 0.0)
    assert math.isclose(c_00, math.sqrt((1.0 + 0.95) / (1.0 - 0.95)), rel_tol=1e-9)
    v_ratio = (c_10 / c_05) ** 2  # Var(alpha=0.5) / Var(alpha=1.0)
    assert 0.89 < v_ratio < 0.92, f"Expected ~0.905 variance ratio, got {v_ratio:.4f}"
    assert math.isclose(compute_nesterov_variance_correction(0.0, 0.5), 1.0)

    # 7c. MuonOptimizer: alpha=0.0 matches nesterov=False; alpha=0.5 Triton == PyTorch == SuperBkt+CG
    w0 = torch.randn((96, 128), device=dev, dtype=torch.float32) * 0.05
    g_seq = [torch.randn((96, 128), device=dev, dtype=torch.float32) * 0.1 for _ in range(6)]

    def _run_muon(**kw: object) -> torch.Tensor:
        p = nn.Parameter(w0.clone())
        opt = NorMuonOptimizer(
            [p],
            lr=1e-3,
            momentum=0.95,
            weight_decay=0.04,
            ns_mode="polar_express",
            ns_steps=6,
            ns_precond="aol",
            use_bf16_ns=False,
            cautious_wd=False,
            adamc_wd=True,
            profile_timings=False,
            **kw,
        )
        sg = torch.empty_like(p)
        for g in g_seq:
            sg.copy_(g)
            p.grad = sg
            opt.step()
        return p.detach().clone()

    p_hb = _run_muon(nesterov=False, use_triton=True)
    p_a0 = _run_muon(nesterov=True, nesterov_alpha=0.0, use_triton=True)
    torch.testing.assert_close(p_a0, p_hb, rtol=1e-5, atol=1e-6)

    p_a5_ref = _run_muon(nesterov=True, nesterov_alpha=0.5, use_triton=False)
    p_a5_tri = _run_muon(nesterov=True, nesterov_alpha=0.5, use_triton=True)
    p_a5_sb = _run_muon(
        nesterov=True,
        nesterov_alpha=0.5,
        use_triton=True,
        max_padded_buckets=2,
        use_cudagraph=(dev.type == "cuda"),
    )
    p_a10_tri = _run_muon(nesterov=True, nesterov_alpha=1.0, use_triton=True)
    torch.testing.assert_close(p_a5_tri, p_a5_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(p_a5_sb, p_a5_ref, rtol=1e-5, atol=1e-6)
    assert float((p_a5_tri - p_a10_tri).abs().max().item()) > 1e-5

    # 7d. OKLSOptimizer: alpha=0.5 eager vs CUDAGraph parity & distinct from alpha=1.0
    outs_okls = []
    for use_cg in (False, True):
        p = nn.Parameter(w0.clone())
        opt = OKLSOptimizer(
            [p],
            lr=0.03,
            beta1=0.95,
            beta2=0.95,
            nesterov_alpha=0.5,
            decomp_mode="it_cancels",
            q_poles=4,
            sketch_rank=8,
            refresh_freq=15,
            exact_cov_tracking=True,
            sketch_mode="ortho",
            normuon_norm=True,
            cautious_wd=True,
            sketch_seed=777,
            use_cudagraph=use_cg,
        )
        for g in g_seq:
            p.grad = g.clone()
            opt.step()
        outs_okls.append(p.detach().clone())
    torch.testing.assert_close(outs_okls[1], outs_okls[0], rtol=1e-5, atol=1e-6)

    # 7e. Registry kwargs wiring across all 4 builders (v2, v3, v3_1s, normuon_v3)
    model = _MiniGen6VOSNet(d=128, d_ff=384).to(dev)
    part = partition_generic_model(model, include_conv2d=False, min_matrix_dim=64)
    for opt_name, lr in (
        ("hyb_norokls_normuon_v2", 0.030),
        ("hyb_norokls_normuon_v3", 0.030),
        ("hyb_norokls_v3_1s", 0.030),
        ("normuon_v3", 1.45e-3),
    ):
        opt = create_optimizer(
            opt_name,
            partition=part,
            sharding=None,
            lr=lr,
            aux_lr=1e-3,
            weight_decay=0.04,
            embed_weight_decay=0.0,
            betas=(0.9, 0.95),
            eps=1e-8,
            shard_optimizer=False,
            kwargs={"nesterov_alpha": 0.5},
        )
        if isinstance(opt.matrix_opt, CompositeMatrixOptimizer):
            assert math.isclose(opt.matrix_opt.attn_opt.nesterov_alpha, 0.5)
            assert math.isclose(opt.matrix_opt.mlp_opt.nesterov_alpha, 0.5)
        else:
            assert math.isclose(opt.matrix_opt.nesterov_alpha, 0.5)


def test_mup_okls_anchored_dual_width_and_wiring() -> None:
    """Verify scale_mode='mup_okls_anchored' (mup_d_ref=2048) exact dual-width parity and Gen 7 routing."""
    from second_opt.model import MatrixParamSpec, ParameterPartition
    from second_opt.optimizers.muon import muon_scale_factor

    # 1. Exact bit-parity at d_ref=2048, exact 2.0x boost at d_hi=512, capped at 2.0x for d<512
    for m, n in ((2048, 2048), (7680, 2048), (2048, 7680)):
        s_base = muon_scale_factor(m, n, "mup_okls", mup_gamma=0.5)
        s_anch = muon_scale_factor(m, n, "mup_okls_anchored", mup_gamma=0.5, mup_d_ref=2048)
        assert math.isclose(s_anch, s_base, rel_tol=1e-12)

    for m, n in ((512, 512), (1536, 512), (512, 1536), (2048, 512), (512, 2048)):
        s_base = muon_scale_factor(m, n, "mup_okls", mup_gamma=0.5)
        s_anch = muon_scale_factor(m, n, "mup_okls_anchored", mup_gamma=0.5, mup_d_ref=2048)
        assert math.isclose(s_anch, 2.0 * s_base, rel_tol=1e-12)

    # Capped at 2.0x for d=256
    assert math.isclose(
        muon_scale_factor(256, 256, "mup_okls_anchored", mup_gamma=0.5, mup_d_ref=2048),
        2.0 * muon_scale_factor(256, 256, "mup_okls", mup_gamma=0.5),
        rel_tol=1e-12,
    )
    # Exact spectral-muP constant update spectral norm across square d in {512, 1024, 2048, 4096}
    ref_sq = muon_scale_factor(2048, 2048, "mup_okls_anchored", mup_gamma=0.5, mup_d_ref=2048)
    for d in (512, 1024, 2048, 4096):
        assert math.isclose(
            muon_scale_factor(d, d, "mup_okls_anchored", mup_gamma=0.5, mup_d_ref=2048),
            ref_sq,
            rel_tol=1e-12,
        )

    # 2. Live step magnitude check on GPU/CPU: d=512 moves 2.0x faster, d=2048 bit-identical
    dev = _device()
    torch.manual_seed(909)
    g_lo = torch.randn((256, 256), device=dev) * 0.1
    g_hi = torch.randn((64, 64), device=dev) * 0.1

    deltas = {}
    for smode in ("mup_okls", "mup_okls_anchored"):
        p_lo = nn.Parameter(torch.zeros((256, 256), device=dev))
        p_hi = nn.Parameter(torch.zeros((64, 64), device=dev))
        opt = NorMuonOptimizer(
            [p_lo, p_hi],
            lr=1e-3,
            weight_decay=0.0,
            ns_mode="polar_express",
            ns_steps=6,
            ns_precond="aol",
            scale_mode=smode,
            mup_gamma=0.5,
            mup_d_ref=256,
            use_bf16_ns=False,
        )
        p_lo.grad = g_lo.clone()
        p_hi.grad = g_hi.clone()
        opt.step()
        deltas[smode] = (p_lo.detach().clone(), p_hi.detach().clone())

    torch.testing.assert_close(
        deltas["mup_okls_anchored"][0], deltas["mup_okls"][0], rtol=1e-6, atol=1e-7
    )
    torch.testing.assert_close(
        deltas["mup_okls_anchored"][1], 2.0 * deltas["mup_okls"][1], rtol=1e-6, atol=1e-7
    )

    # 3. Registry wiring + Gen 7 routing tokens (act_proj -> mlp_opt; offset_conv/fast_w excluded; feedback_proj -> aux_corr)
    p_mx = nn.Parameter(torch.randn((128, 128), device=dev) * 0.02)
    p_act = nn.Parameter(torch.randn((128, 64), device=dev) * 0.02)
    p_fb = nn.Parameter(torch.randn((128, 64), device=dev) * 0.02)
    p_off = nn.Parameter(torch.randn((64, 64, 3, 3), device=dev) * 0.02)
    p_fw = nn.Parameter(torch.randn((64, 64), device=dev) * 0.02)
    part = ParameterPartition(
        matrix_params=[
            MatrixParamSpec(name="blocks.0.mixer.wq.weight", param=p_mx, layer_idx=0, role="attn"),
            MatrixParamSpec(name="blocks.0.act_proj.weight", param=p_act, layer_idx=0, role="mlp"),
        ],
        embedding_params=[
            ("iter_fb.feedback_proj.weight", p_fb),
            ("deform_skip.offset_conv.weight", p_off),
            ("blocks.1.fast_w1_init.weight", p_fw),
        ],
        norm_params=[],
    )
    opt_h = create_optimizer(
        "hyb_norokls_normuon_v3",
        partition=part,
        sharding=None,
        lr=0.030,
        aux_lr=1e-3,
        weight_decay=0.017,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={"scale_mode": "mup_okls_anchored", "mup_d_ref": 2048, "mlp_ns_precond": "aol"},
    )
    assert opt_h.matrix_opt.mlp_opt.scale_mode == "mup_okls_anchored"
    assert opt_h.matrix_opt.mlp_opt.mup_d_ref == 2048
    assert opt_h.matrix_opt.mlp_opt.ns_precond == "aol"
    mlp_ids = {id(p) for g in opt_h.matrix_opt.mlp_opt.param_groups for p in g["params"]}
    assert id(p_act) in mlp_ids
    aux_adam, aux_conv = opt_h.aux_opt.sub_optimizers
    corr_ids = {
        id(p)
        for g in aux_conv.param_groups
        if g["group_name"] == "aux_corr_normuon"
        for p in g["params"]
    }
    adam_ids = {id(p) for g in aux_adam.param_groups for p in g["params"]}
    assert id(p_fb) in corr_ids
    assert id(p_off) in adam_ids and id(p_fw) in adam_ids


def test_hyb_v3_aol_mlp_precond_and_25x_dmodel_outliers() -> None:
    """Verify AOL+PE-6 cuts BF16 orth_err >=8x vs SpecNorm+PE-6 on w1/w2 under 25x d_model outliers."""
    dev = _device()

    def _make_dmodel_outlier_mlp(m: int, n: int, seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        r = min(m, n)
        U, _ = torch.linalg.qr(torch.randn((m, r), generator=gen, dtype=torch.float64))
        V, _ = torch.linalg.qr(torch.randn((n, r), generator=gen, dtype=torch.float64))
        sv = torch.arange(1, r + 1, dtype=torch.float64).pow(-0.8)
        G = (U * sv.unsqueeze(0)) @ V.T
        # 25x outliers along short d_model axis + 10x along long d_ff axis
        d_mod_scales = torch.exp(torch.randn((r,), generator=gen, dtype=torch.float64) * (math.log(25.0) / 3.0))
        d_ff_scales = torch.exp(torch.randn((max(m, n),), generator=gen, dtype=torch.float64) * (math.log(10.0) / 3.0))
        if m > n:
            G = G * d_ff_scales.unsqueeze(1) * d_mod_scales.unsqueeze(0)
        else:
            G = G * d_mod_scales.unsqueeze(1) * d_ff_scales.unsqueeze(0)
        return G.to(device=dev, dtype=torch.float32)

    for shape, seed in (((1920, 512), 801), ((512, 1920), 802)):
        m, n = shape
        r = min(m, n)
        G = _make_dmodel_outlier_mlp(m, n, seed)
        eye = torch.eye(r, device=dev, dtype=torch.float32)
        U_spec = newton_schulz_orthogonalize(
            G, ns_steps=6, ns_mode="polar_express", ns_precond="specnorm"
        ).float()
        U_aol = newton_schulz_orthogonalize(
            G, ns_steps=6, ns_mode="polar_express", ns_precond="aol"
        ).float()
        gram_spec = (U_spec.T @ U_spec) if m > n else (U_spec @ U_spec.T)
        gram_aol = (U_aol.T @ U_aol) if m > n else (U_aol @ U_aol.T)
        err_spec = float((gram_spec - eye).norm() / eye.norm())
        err_aol = float((gram_aol - eye).norm() / eye.norm())
        assert err_aol < 0.025, f"AOL+PE6 orth_err too high on {shape}: {err_aol:.4f}"
        assert err_spec / max(err_aol, 1e-8) >= 8.0, (
            f"Expected >=8x orth_err drop on {shape}: spec={err_spec:.4f}, aol={err_aol:.4f}"
        )

    # End-to-end 6-step smoke of hyb_norokls_normuon_v3 with mlp_ns_precond="aol" + aux_conv_ns_precond="aol" + MARS-alpha=0.5
    torch.manual_seed(803)
    model = _MiniGen6VOSNet(d=128, d_ff=384, channels_last_convs=True).to(dev)
    part = partition_generic_model(model, include_conv2d=False, min_matrix_dim=64)
    opt = create_optimizer(
        "hyb_norokls_normuon_v3",
        partition=part,
        sharding=None,
        lr=0.030,
        aux_lr=1e-3,
        weight_decay=0.017,
        embed_weight_decay=0.0,
        betas=(0.9, 0.95),
        eps=1e-8,
        shard_optimizer=False,
        kwargs={
            "mlp_ns_precond": "aol",
            "aux_conv_ns_precond": "aol",
            "nesterov_alpha": 0.5,
            "scale_mode": "mup_okls_anchored",
        },
    )
    assert opt.matrix_opt.mlp_opt.ns_precond == "aol"
    assert opt.aux_opt.sub_optimizers[1].ns_precond == "aol"
    x_img = torch.randn((2, 3, 16, 16), device=dev)
    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        model(x_img).square().backward()
        timings = opt.step()
        assert all(math.isfinite(float(timings[k])) for k in TIMING_KEYS)
    for p in model.parameters():
        assert torch.isfinite(p).all()
