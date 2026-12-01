"""CPU-only tests: references, routing invariants, module semantics, fake/meta + dispatch registration."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from moe_bench.kernels import expert_ops  # noqa: E402  (registers moe_sm103::* ops)
from moe_bench.kernels.reference import expert_swiglu_dense_reference, expert_swiglu_reference  # noqa: E402
from moe_bench.layers.moe_layers import GroupedMoE, LatentMoE  # noqa: E402
from moe_bench.layers.routing import (grouped_topk_route, load_balance_aux_loss, topk_route,  # noqa: E402
                                      update_lossfree_bias)


def _rand_problem(s, din, dout, f, e, k, dtype=torch.float64, seed=0, skew=None):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(s, din, generator=g, dtype=dtype)
    if skew == "one":
        idx = torch.zeros(s, k, dtype=torch.int32)
        idx += torch.arange(k, dtype=torch.int32)  # all rows hit experts 0..k-1 -> others empty
    else:
        idx = torch.stack([torch.randperm(e, generator=g)[:k] for _ in range(s)]).to(torch.int32) if s else \
            torch.zeros(0, k, dtype=torch.int32)
    gate = torch.rand(s, k, generator=g, dtype=dtype)
    w1 = torch.randn(e, 2 * f, din, generator=g, dtype=dtype) / math.sqrt(din)
    w2 = torch.randn(e, dout, f, generator=g, dtype=dtype) / math.sqrt(f)
    return x, idx, gate, w1, w2


@pytest.mark.parametrize("skew", [None, "one"])
@pytest.mark.parametrize("s,k,e", [(37, 3, 8), (1, 1, 1), (64, 4, 16)])
def test_reference_vs_dense(s, k, e, skew):
    x, idx, gate, w1, w2 = _rand_problem(s, 24, 16, 20, e, k, skew=skew)
    a = expert_swiglu_reference(x, idx, gate, w1, w2)
    b = expert_swiglu_dense_reference(x, idx, gate, w1, w2)
    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_reference_zero_rows():
    x, idx, gate, w1, w2 = _rand_problem(0, 8, 8, 8, 4, 2)
    assert expert_swiglu_reference(x, idx, gate, w1, w2).shape == (0, 8)


def test_reference_gradcheck_cpu():
    x, idx, gate, w1, w2 = _rand_problem(9, 6, 5, 4, 4, 2)
    for t in (x, gate, w1, w2):
        t.requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b, c, d: expert_swiglu_reference(a, idx, b, c, d), (x, gate, w1, w2))


def test_topk_route_bias_selection_only():
    torch.manual_seed(0)
    logits = torch.randn(50, 16, requires_grad=True)
    bias = torch.zeros(16)
    bias[3] = 10.0
    idx, gate, probs = topk_route(logits, 2, bias)
    assert (idx == 3).any(1).all()  # bias forces selection
    torch.testing.assert_close(gate, probs.gather(1, idx.long()))  # gate is the unbiased prob
    gate.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_grouped_route_flat_ids_in_group_range():
    torch.manual_seed(0)
    t, g, n, k = 33, 4, 16, 3
    logits = torch.randn(t, g, n)
    flat, gate, probs = grouped_topk_route(logits, k)
    assert flat.shape == (t * g, k) and flat.dtype == torch.int32
    grp = (torch.arange(t * g) % g).view(-1, 1)
    assert ((flat // n) == grp).all()
    loc = (flat % n).long().view(t, g, k)
    torch.testing.assert_close(gate.view(t, g, k), probs.gather(-1, loc))


def test_aux_loss_uniform_equals_k():
    s, n, k = 64, 8, 2
    probs = torch.full((s, n), 1.0 / n)
    idx = torch.stack([torch.arange(k) + 2 * (i % 4) for i in range(s)]).int()
    assert abs(load_balance_aux_loss(probs, idx, n).item() - k) < 1e-6


def test_lossfree_bias_update_direction():
    b = torch.zeros(2, 4)
    counts = torch.tensor([[10, 0, 5, 5], [1, 1, 1, 1]])
    update_lossfree_bias(b, counts, 0.1)
    assert b[0, 0] < 0 and b[0, 1] > 0 and b[0, 2] == 0 and (b[1] == 0).all()


def _gmoe(**kw):
    base = dict(d_model=64, groups=4, experts_per_group=8, top_k=2, expert_ffn=32, shared_ffn=32)
    base.update(kw)
    return GroupedMoE(**base).double()


def test_gmoe_matches_manual_formula():
    torch.manual_seed(0)
    m = _gmoe()
    x = torch.randn(2, 5, 64, dtype=torch.float64)
    y = m(x)
    # manual
    flat = x.reshape(-1, 64)
    z = m.inner_norm(flat @ m.proj.weight.t()) * 2.0
    out = torch.zeros_like(flat)
    ys = []
    for gi in range(4):
        zg = z[:, gi * 16:(gi + 1) * 16]
        p = torch.softmax(zg @ m.router_w[gi].t(), -1)
        top = p.topk(2, -1).indices
        yg = torch.zeros_like(zg)
        for t in range(flat.shape[0]):
            for i in top[t].tolist():
                e = gi * 8 + i
                h = m.experts.w1[e] @ zg[t]
                a = torch.nn.functional.silu(h[:32]) * h[32:]
                yg[t] += p[t, i] * (m.experts.w2[e] @ a)
        ys.append(yg)
    out = torch.cat(ys, -1) @ m.merge.weight.t() + m.shared(flat)
    torch.testing.assert_close(y.reshape(-1, 64), out, rtol=1e-9, atol=1e-9)
    assert m.aux_loss.ndim == 0 and m.last_counts.shape == (4, 8)
    assert int(m.last_counts.sum()) == flat.shape[0] * 4 * 2


def test_gmoe_param_alignment():
    m = _gmoe(groups=4, aux_coef_base=1e-3)
    assert abs(m.aux_coef - 1e-3 / 2) < 1e-12
    assert abs(m.merge.weight.std().item() - 64 ** -0.5) < 0.02
    assert m.scale == 2.0
    m2 = _gmoe(forward_scale=False)
    assert m2.scale == 1.0


def test_gmoe_router_logit_scale_invariant_to_G():
    """sqrt(G) forward scaling restores FG router-logit RMS at init (paper Sec 3.2)."""
    torch.manual_seed(0)
    d = 512
    x = torch.randn(4096, d, dtype=torch.float64)
    rms = {}
    for G in (1, 4, 8):
        m = GroupedMoE(d, G, 16, 2, 32, init_std=0.02).double()
        z = m.inner_norm(m.proj(x)) * m.scale
        lg = torch.einsum("tgd,gnd->tgn", z.view(-1, G, d // G), m.router_w)
        rms[G] = lg.pow(2).mean().sqrt().item()
    assert abs(rms[4] / rms[1] - 1) < 0.1 and abs(rms[8] / rms[1] - 1) < 0.1


def test_latent_moe_forward_backward_and_fg_reduction():
    torch.manual_seed(0)
    m = LatentMoE(64, 16, 32, 4, 24, shared_ffn=32).double()
    x = torch.randn(3, 7, 64, dtype=torch.float64, requires_grad=True)
    y = m(x)
    (y.square().mean() + m.aux_loss).backward()
    assert x.grad is not None and m.experts.w1.grad is not None and m.router.weight.grad is not None
    assert m.down.weight.grad is not None and m.up.weight.grad is not None
    fg = LatentMoE(64, 64, 8, 2, 24)
    assert not fg.has_latent and not hasattr(fg, "down")


def test_custom_op_meta_shapes_non_aliasing():
    s, k, e, din, dout, f = 13, 3, 8, 32, 24, 16
    x = torch.empty(s, din, device="meta", dtype=torch.bfloat16)
    idx = torch.empty(s, k, device="meta", dtype=torch.int32)
    gate = torch.empty(s, k, device="meta", dtype=torch.float32)
    w1 = torch.empty(e, 2 * f, din, device="meta", dtype=torch.bfloat16)
    w2 = torch.empty(e, dout, f, device="meta", dtype=torch.bfloat16)
    out, h, perm, inv, offs, te, ts = torch.ops.moe_sm103.expert_ffn_fwd(x, idx, gate, w1, w2, 0)
    assert te.shape == ts.shape == ((s * k + 127) // 128 + e,) and te.dtype == torch.int32
    assert out.shape == (s, dout) and out.dtype == torch.bfloat16
    assert h.shape == (s * k, 2 * f) and perm.dtype == torch.int64 and inv.dtype == torch.int32
    assert offs.shape == (e,) and offs.dtype == torch.int32
    dx, dg, dw1, dw2 = torch.ops.moe_sm103.expert_ffn_bwd(out, x, gate, w1, w2, h, perm, inv, offs, te, ts, k, 0)
    assert dx.shape == x.shape and dg.shape == gate.shape and dw1.shape == w1.shape and dw2.shape == w2.shape
    assert dg.dtype == torch.float32


def test_autocast_cuda_registered():
    for op in ("moe_sm103::expert_ffn_fwd", "moe_sm103::expert_ffn_bwd"):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(op, "AutocastCUDA"), op


def test_no_atomics_in_kernels():
    src = open(expert_ops.__file__).read()
    assert "atomic_add" not in src and "tl.atomic" not in src


def test_router_fp32_under_autocast_cpu():
    """Router logits must stay FP32 even under (CPU) bf16 autocast."""
    torch.manual_seed(0)
    m = GroupedMoE(64, 4, 8, 2, 32)
    seen = {}
    orig = torch.einsum

    def spy(eq, *ops):
        out = orig(eq, *ops)
        if eq == "tgd,gnd->tgn":
            seen["dtype"] = out.dtype
        return out
    torch.einsum = spy
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            m(torch.randn(2, 3, 64))
    finally:
        torch.einsum = orig
    assert seen["dtype"] == torch.float32


def test_aux_loss_empty_is_zero():
    assert load_balance_aux_loss(torch.empty(0, 8), torch.empty(0, 2, dtype=torch.int32), 8).item() == 0.0


def test_gmoe_vectorized_aux_equals_per_group_sum():
    torch.manual_seed(0)
    m = _gmoe(aux_coef_base=1.0, groups=4)
    x = torch.randn(3, 11, 64, dtype=torch.float64)
    m(x)
    flat = x.reshape(-1, 64)
    z = m.inner_norm(m.proj(flat)) * m.scale
    zg = z.view(-1, 4, 16)
    lg = torch.einsum("tgd,gnd->tgn", zg, m.router_w)
    fidx, gate, probs = grouped_topk_route(lg, 2)
    loc = (fidx.view(-1, 4, 2) % 8)
    ref = sum(load_balance_aux_loss(probs[:, g], loc[:, g], 8) for g in range(4)) * m.aux_coef
    torch.testing.assert_close(m.aux_loss, ref.float() if m.aux_loss.dtype == torch.float32 else ref)


def test_relu2_reference_and_modules():
    from moe_bench.kernels.reference import expert_ffn_dense_reference, expert_relu2_reference
    x, idx, gate, w1, w2 = _rand_problem(29, 16, 16, 12, 6, 2)
    w1r = w1[:, :12].contiguous()
    torch.testing.assert_close(expert_relu2_reference(x, idx, gate, w1r, w2),
                               expert_ffn_dense_reference(x, idx, gate, w1r, w2, 1), rtol=1e-10, atol=1e-10)
    for t in (x, gate, w1r, w2):
        t.requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b, c, d: expert_relu2_reference(a, idx, b, c, d), (x, gate, w1r, w2))
    m = GroupedMoE(64, 4, 8, 2, 32, shared_ffn=32, act="relu2").double()
    assert m.experts.w1.shape == (32, 32, 16) and m.shared.fc1.weight.shape == (32, 64)
    y = m(torch.randn(2, 3, 64, dtype=torch.float64))
    assert y.shape == (2, 3, 64)


def test_meta_relu2_shapes():
    s, k, e, din, f = 7, 2, 4, 16, 8
    x = torch.empty(s, din, device="meta", dtype=torch.bfloat16)
    idx = torch.empty(s, k, device="meta", dtype=torch.int32)
    gate = torch.empty(s, k, device="meta", dtype=torch.float32)
    w1 = torch.empty(e, f, din, device="meta", dtype=torch.bfloat16)
    w2 = torch.empty(e, din, f, device="meta", dtype=torch.bfloat16)
    out, h, *_ = torch.ops.moe_sm103.expert_ffn_fwd(x, idx, gate, w1, w2, 1)
    assert h.shape == (s * k, f) and out.shape == (s, din)


def _write_shard(path, toks):  # modded-nanogpt header + uint16 tokens
    import struct
    hdr = [0] * 256
    hdr[0], hdr[1], hdr[2] = 20240520, 1, len(toks)
    with open(path, "wb") as f:
        f.write(struct.pack("<256i", *hdr))
        f.write(b"".join(int(t).to_bytes(2, "little") for t in toks))


def test_tokenstream_no_replacement_and_rank_disjoint(tmp_path):
    from moe_bench.data import TokenStream
    toks = list(range(1, 64 * 16 + 2))
    _write_shard(tmp_path / "fineweb_train_000001.bin", toks)
    seen = []
    for rank in range(2):
        ts = TokenStream(str(tmp_path), "train", 1, 16, 4, seed=3, rank=rank, world=2, device="cpu")
        for step in range(8):  # 2 ranks x 8 steps x 4 = 64 windows = exactly one epoch
            x, y = ts.batch(step)
            assert torch.equal(x[:, 1:], y[:, :-1])
            seen += (x[:, 0] // 16).tolist()
    assert sorted(seen) == list(range(64))  # every window exactly once, no cross-rank collision


def test_wsd_lr_frac_continuous():
    from moe_bench.train import wsd_lr_frac, wsd_lr
    assert abs(wsd_lr_frac(0.5, 1.0) - 1.0) < 1e-12 and wsd_lr_frac(1.0, 1.0) == 0.0
    assert abs(wsd_lr_frac(0.9, 1.0) - 0.5) < 1e-9
    for st in (0, 10, 500, 900, 999):
        assert abs(wsd_lr(st, 1000, 1.0) - wsd_lr_frac((st + 1) / 1000, 1.0)) < 2e-2


def test_topk_select_cpu_tie_order_and_guard():
    from moe_bench.kernels.topk_select import topk_select
    sc = torch.zeros(2, 16)
    sc[:, 5] = 1.0
    assert topk_select(sc, 4).tolist() == [[5, 0, 1, 2]] * 2
    with pytest.raises(ValueError):
        topk_select(sc, 17)


def test_router_param_groups_wd_and_lr():
    from moe_bench.train import param_groups, is_router_param
    m = torch.nn.ModuleDict(dict(a=GroupedMoE(64, 4, 8, 2, 32, shared_ffn=32), b=LatentMoE(64, 16, 8, 2, 16,
                                                                                               shared_ffn=32)))
    names = [n for n, _ in m.named_parameters() if is_router_param(n)]
    assert sorted(names) == ["a.router_w", "b.router.weight"]
    g = param_groups(m, 0.1)
    assert len(g) == 2  # legacy: routers decayed with the matrices
    g = param_groups(m, 0.1, router_wd=0.0, router_lr_mult=2.0)
    assert len(g) == 3 and g[2]["weight_decay"] == 0.0 and g[2]["lr_mult"] == 2.0 and len(g[2]["params"]) == 2
    total = sum(p.numel() for grp in g for p in grp["params"])
    assert total == sum(p.numel() for p in m.parameters())


def test_gmoe_per_group_norm_unit_rms_per_chunk():
    torch.manual_seed(0)
    m = GroupedMoE(64, 4, 8, 2, 32, norm_mode="per_group").double()
    x = torch.randn(50, 64, dtype=torch.float64)
    z = m.proj(x)
    zc = torch.nn.functional.rms_norm(z.view(-1, 4, 16), (16,), eps=1e-6)
    assert torch.allclose(zc.pow(2).mean(-1), torch.ones(50, 4, dtype=torch.float64), atol=1e-6)
    m.collect_stats = True
    m(x)
    assert m.last_zrms_groups.shape == (4,) and torch.allclose(m.last_zrms_groups.double(),
                                                               torch.full((4,), 2.0, dtype=torch.float64), atol=1e-3)


def test_gmoe_fixed_gain_freezes_norm_weight():
    m = GroupedMoE(64, 4, 8, 2, 32, norm_affine=False)
    assert not m.inner_norm.weight.requires_grad and torch.all(m.inner_norm.weight == 1)
    from moe_bench.train import param_groups
    total = sum(p.numel() for g in param_groups(m, 0.1) for p in g["params"])
    assert total == sum(p.numel() for p in m.parameters() if p.requires_grad)
    m.collect_stats = True
    m(torch.randn(40, 64))
    # global RMSNorm pins the RMS over all G groups (not each group) at sqrt(G)
    assert abs(float(m.last_zrms_groups.pow(2).mean().sqrt()) - 2.0) < 1e-3


def test_latent_fixed_gain_freezes_norm_weight():
    m = LatentMoE(64, 16, 8, 2, 16, latent_norm=True, latent_scale=2.0, latent_norm_affine=False)
    assert not m.latent_norm.weight.requires_grad
    m.collect_stats = True
    m(torch.randn(30, 64))
    assert abs(float(m.last_latent_rms) - 2.0) < 1e-2


def test_reference_all_sentinel_keeps_graph():
    from moe_bench.kernels.expert_ops import expert_ffn
    x, idx, gate, w1, w2 = _rand_problem(5, 8, 8, 4, 3, 2)
    for t in (x, gate, w1, w2):
        t.requires_grad_()
    y = expert_ffn(x, torch.full_like(idx, 3), gate, w1, w2)
    y.sum().backward()
    assert (y == 0).all() and (x.grad == 0).all() and (w1.grad == 0).all()


def test_bias_clip_rel():
    from moe_bench.model import GPT, ModelConfig
    cfg = ModelConfig(vocab_size=64, d_model=64, n_layers=1, n_heads=1, n_kv_heads=1, head_dim=64, seq_len=8,
                      moe="gmoe", groups=4, num_experts=8, top_k=2, expert_ffn=16, shared_ffn=0,
                      bias_rate=1.0, bias_clip_rel=0.5, first_moe_layer=0)
    m = GPT(cfg)
    moe = m.moe_layers()[0]
    assert abs(moe.bias_clip - 0.5 / 8) < 1e-12
    moe.last_counts = torch.tensor([[10, 0, 0, 0, 0, 0, 0, 0]] * 4)
    for _ in range(5):
        moe.update_bias()
    assert float(moe.route_bias.abs().max()) <= 0.5 / 8 + 1e-9


def test_prop_bias_update_scale_free():
    from moe_bench.layers.routing import update_lossfree_bias_prop
    b = torch.zeros(2, 4)
    update_lossfree_bias_prop(b, torch.tensor([[40, 0, 0, 0], [10, 10, 10, 10]]), 0.01)
    assert abs(float(b[0, 0]) - 0.01 * (0.25 - 1.0)) < 1e-7 and abs(float(b[0, 1]) - 0.0025) < 1e-7
    assert (b[1] == 0).all()


def test_gmoe_router_input_x_diagnostic():
    """router_input='x': routing depends only on sqrt(G)*RMSNorm(x_g), not on W_proj; experts still read z~."""
    torch.manual_seed(0)
    m = GroupedMoE(64, 4, 8, 2, 32, norm_affine=False, norm_mode="per_group", router_input="x").double()
    x = torch.randn(2, 16, 64, dtype=torch.float64)
    m(x)
    p0 = m.last_pmax_groups if hasattr(m, "last_pmax_groups") else None
    with torch.no_grad():
        ref_logits = torch.einsum("tgd,gnd->tgn",
                                  torch.nn.functional.rms_norm(x.reshape(-1, 4, 16), (16,), eps=1e-6) * 2.0,
                                  m.router_w)
    m2 = GroupedMoE(64, 4, 8, 2, 32, norm_affine=False, norm_mode="per_group", router_input="x").double()
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        m2.proj.weight.mul_(-3.0)  # W_proj change must not alter routing
    idx_a = grouped_topk_route(ref_logits, 2, m.route_bias, "softmax", False)[0]
    seen = {}
    for mm, key in ((m, "a"), (m2, "b")):
        orig = mm.experts.forward
        def spy(z, fidx, gate, _orig=orig, _k=key):
            seen[_k] = fidx.clone()
            return _orig(z, fidx, gate)
        mm.experts.forward = spy
        y = mm(x)
        y.sum().backward()
        mm.experts.forward = orig
    assert torch.equal(seen["a"], seen["b"]) and torch.equal(seen["a"], idx_a)
    assert m.router_w.grad is not None and m.router_w.grad.abs().sum() > 0
    assert m.proj.weight.grad is not None and m.proj.weight.grad.abs().sum() > 0  # experts still read z~
    with pytest.raises(ValueError):
        GroupedMoE(64, 4, 8, 2, 32, router_input="bogus")
    del p0


def test_routed_scale_is_linear_gate_gain_and_router_eps_group():
    """LongCat Eq. 4 gamma: routed output scales exactly by gamma (no shared expert); router eps group wiring."""
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, dtype=torch.float64)
    for m in (GroupedMoE(64, 4, 8, 2, 32).double(), LatentMoE(64, 16, 8, 2, 16).double()):
        y1 = m(x)
        m.routed_scale = 3.0
        y3 = m(x)
        assert torch.allclose(y3, 3.0 * y1, rtol=1e-6, atol=1e-9)  # FP32 router gates
    from moe_bench import model as M
    from moe_bench.train import param_groups
    cfg = M.ModelConfig(vocab_size=64, d_model=64, n_layers=1, n_heads=2, n_kv_heads=1, head_dim=32, seq_len=16,
                        dense_ffn=64, first_moe_layer=0, moe="gmoe", groups=4, num_experts=8, top_k=2,
                        expert_ffn=16, shared_ffn=16, routed_scale=4.0)
    gpt = M.GPT(cfg)
    assert all(m.routed_scale == 4.0 for m in gpt.moe_layers())
    gs = param_groups(gpt, 0.1, router_wd=0.0, router_eps=1e-16)
    assert gs[-1]["eps"] == 1e-16 and gs[-1]["weight_decay"] == 0.0 and all(p.ndim == 3 for p in gs[-1]["params"])
    assert "eps" not in gs[0]
    with pytest.raises(ValueError):
        M.GPT(M.ModelConfig(**{**cfg.to_dict(), "routed_scale": 0.0}))


def test_router_zloss_matches_manual_and_trains_router():
    import torch.nn.functional as F
    """ST-MoE z-loss: aux_loss gains coef*mean(lse(logits)^2); only in training; grads reach the router."""
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, dtype=torch.float64)
    for m in (GroupedMoE(64, 4, 8, 2, 32, aux_coef_base=0.0).double(), LatentMoE(64, 16, 8, 2, 16, aux_coef=0.0).double()):
        m.train()
        m(x)
        assert float(m.aux_loss) == 0.0
        m.zloss_coef = 1e-3
        m(x)
        with torch.no_grad():
            flat = x.reshape(-1, 64)
            if isinstance(m, GroupedMoE):
                zg = F.rms_norm(m.proj(flat).float(), (64,), m.inner_norm.weight.float(), m.inner_norm.eps) * m.scale
                lg = torch.einsum("tgd,gnd->tgn", zg.reshape(-1, 4, 16), m.router_w.float())
            else:
                lg = F.linear(flat.float(), m.router.weight.float())
        ref = 1e-3 * torch.logsumexp(lg, -1).pow(2).mean()
        assert torch.allclose(m.aux_loss.detach().double(), ref.double(), rtol=1e-5)
        m.zero_grad()
        m.aux_loss.backward()
        rw = m.router_w if isinstance(m, GroupedMoE) else m.router.weight
        assert rw.grad is not None and rw.grad.abs().sum() > 0
        m.eval()
        m(x)
        assert float(m.aux_loss) == 0.0


def test_gmoe_router_input_proj_detach():
    """proj_detach: same forward as 'proj'; the router loss path does not reach W_proj / inner gain."""
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, dtype=torch.float64)
    a = GroupedMoE(64, 4, 8, 2, 32, aux_coef_base=1e-2).double()
    b = GroupedMoE(64, 4, 8, 2, 32, aux_coef_base=1e-2, router_input="proj_detach").double()
    b.load_state_dict(a.state_dict())
    a.train(); b.train()
    ya, yb = a(x), b(x)
    assert torch.equal(ya, yb)
    # aux loss alone: gradient reaches W_proj only through the router path in "proj", never in "proj_detach"
    a.zero_grad(); b.zero_grad()
    a.aux_loss.backward(); b.aux_loss.backward()
    assert a.proj.weight.grad is not None and a.proj.weight.grad.abs().sum() > 0
    assert b.proj.weight.grad is None or b.proj.weight.grad.abs().sum() == 0
    assert b.router_w.grad is not None and b.router_w.grad.abs().sum() > 0
