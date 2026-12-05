"""G20-A tests: pre-memory visibility head (`g20_pre_mem_vis_head.patch` + runtime drop-in), CPU + GPU + 2-node.

Core tests run against the drop-in module AND the patched upstream `second_opt/vos/pre_mem_vis.py` (temp `/home` git
worktrees: G20 standalone, and G18 -> G19 -> G20 stacked; removed after the session).
GPU: `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`, `flock /tmp/gb300_gpu1.lock` + safe_run_guarded.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import uuid

import pytest
import torch
import torch.nn as nn

from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20

LAB = pathlib.Path(__file__).resolve().parent
REPO = LAB.parents[1]
UPSTREAM_SRC = REPO / "b300_400m_scratch" / "src"
PATCH = LAB / "g20_pre_mem_vis_head.patch"
STACK = [LAB / "g18_upstream_inference_mode_cache_fixes.patch", LAB / "g19_phase6_hygiene_and_manifest.patch", PATCH]
TMP_BASE = pathlib.Path(os.environ.get("G20A_TMP", "/home/catid/gb300_runs/alf_128m/cache/tmp_g20a"))
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GB300")


def _git(*args: str, cwd: pathlib.Path = REPO) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


@pytest.fixture(scope="session")
def worktrees() -> dict[str, pathlib.Path]:
    TMP_BASE.mkdir(parents=True, exist_ok=True)
    out: dict[str, pathlib.Path] = {}
    made: list[pathlib.Path] = []
    try:
        for name, patches in (("standalone", [PATCH]), ("stacked", STACK)):
            wt = TMP_BASE / f"wt_{name}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
            r = _git("worktree", "add", "--detach", str(wt), "HEAD")
            assert r.returncode == 0, r.stderr
            made.append(wt)
            for p in patches:
                for cmd in (["apply", "--check", str(p)], ["apply", str(p)]):
                    r = _git(*cmd, cwd=wt)
                    assert r.returncode == 0, (name, p.name, cmd, r.stderr)
            out[name] = wt
        yield out
    finally:
        for wt in made:
            _git("worktree", "remove", "--force", str(wt))
            shutil.rmtree(wt, ignore_errors=True)
        _git("worktree", "prune")


def _load_core(wt: pathlib.Path):
    path = wt / "b300_400m_scratch/src/second_opt/vos/pre_mem_vis.py"
    spec = importlib.util.spec_from_file_location(f"g20_core_{uuid.uuid4().hex[:6]}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session", params=["dropin", "patched"])
def impl(request, worktrees):
    return g20 if request.param == "dropin" else _load_core(worktrees["standalone"])


def _env(src: pathlib.Path, *, cpu: bool) -> dict[str, str]:
    env = dict(os.environ)
    rest = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and pathlib.Path(p) != UPSTREAM_SRC]
    env["PYTHONPATH"] = os.pathsep.join([str(src), str(REPO)] + rest)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _run_json(code: str, args: list[str], src: pathlib.Path, *, cpu: bool = True, timeout: int = 2400,
              extra_env: dict | None = None) -> dict:
    env = _env(src, cpu=cpu)
    env.update(extra_env or {})
    r = subprocess.run([sys.executable, "-c", code, *args], env=env, capture_output=True, text=True, timeout=timeout,
                       cwd=str(REPO))
    line = next((x for x in r.stdout.splitlines() if x.startswith("G20JSON ")), None)
    assert line is not None, (r.returncode, r.stdout[-3000:], r.stderr[-5000:])
    return json.loads(line[len("G20JSON "):])


# ------------------------------------------------------------------------------------------- patch structure
def test_patch_applies_standalone_and_stacked_g18_g19_g20_and_core_identity(worktrees) -> None:
    txt = PATCH.read_text()
    files = sorted(set(l.split(" b/")[-1] for l in txt.splitlines() if l.startswith("diff --git ")))
    assert files == ["b300_400m_scratch/src/second_opt/vos/models.py",
                     "b300_400m_scratch/src/second_opt/vos/pre_mem_vis.py",
                     "b300_400m_scratch/src/second_opt/vos/train_vos.py"]
    src = (LAB / "g20_pre_mem_vis_head.py").read_text()
    core = src[src.index("# ==== G20-CORE-BEGIN ===="):src.index("# ==== G20-CORE-END ====")]
    for wt in worktrees.values():
        assert core in (wt / "b300_400m_scratch/src/second_opt/vos/pre_mem_vis.py").read_text()
    st = worktrees["stacked"] / "b300_400m_scratch/src/second_opt/vos"
    assert (st / "phase6_hygiene.py").exists() and "G18-C" in (st / "models.py").read_text()
    removed = [l for l in txt.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert len(removed) == 2, removed                     # only `return {` / `}` of the mid block, re-emitted
    assert _git("status", "--porcelain", "--", "b300_400m_scratch").stdout.strip() == ""


# ---------------------------------------------------------------------------------------------------- head
def _x(B=2, T=5, Hp=6, Wp=7, D=24, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, Hp, Wp, D, generator=g, dtype=dtype)


def _pm(B=2, K=1, H=24, W=28, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(B, K, H, W, generator=g) > 0.7).float()


def test_head_shapes_tags_zero_bias_rng_isolation(impl) -> None:
    st = torch.random.get_rng_state()
    h1 = impl.PreMemVisHead(24)
    assert torch.equal(st, torch.random.get_rng_state()), "head init must not consume the global RNG"
    h2 = impl.PreMemVisHead(24)
    for a, b in zip(h1.state_dict().values(), h2.state_dict().values()):
        assert torch.equal(a, b)                                          # deterministic init
    assert torch.count_nonzero(h1.fc1.bias) == 0 and torch.count_nonzero(h1.fc2.bias) == 0
    assert all(getattr(p, "_no_muon", False) for p in h1.parameters())
    assert all(getattr(p, "_no_weight_decay", False) for n, p in h1.named_parameters() if p.ndim == 1)
    assert not any(getattr(p, "_no_weight_decay", False) for p in h1.parameters() if p.ndim == 2)
    for K in (1, 3):
        y = h1(_x(), _pm(K=K))
        assert y.shape == (2 * K, 5, 1) and y.dtype == torch.float32 and torch.isfinite(y).all()
    hb = impl.PreMemVisHead(24, zero_bias=False)
    assert torch.count_nonzero(hb.fc1.bias) > 0


def test_head_is_strictly_per_frame_causal_and_prompt_conditioned(impl) -> None:
    h = impl.PreMemVisHead(24)
    x, pm = _x(T=8), _pm(K=2)
    ref = h(x, pm)
    for t in (0, 3, 6):
        x2 = x.clone()
        x2[:, t + 1:] = torch.randn_like(x2[:, t + 1:]) * 50.0                # wild future
        out = h(x2, pm)
        assert torch.equal(out[:, :t + 1], ref[:, :t + 1])
        assert not torch.equal(out[:, t + 1:], ref[:, t + 1:])
    assert not torch.equal(h(x, _pm(K=2, seed=9)), ref)                         # depends on the prompt
    p = impl.pre_vis_prob(ref)
    assert torch.equal(p[:, 0], torch.ones_like(p[:, 0]))                       # prompt frame never suppressed


# ------------------------------------------------------------------------------------- loss: FP64 adversarial
def _ref_loss(logits, tm, vf, ig, sw, uv, vo, gamma, den_global=None, ws=1):
    """Independent FP64 scalar reference (python loops)."""
    if tm.ndim == 4:
        tm = tm.unsqueeze(2)
    B, T, K = tm.shape[:3]
    num, den = 0.0, 0.0
    for b in range(B):
        for k in range(K):
            for t in range(T):
                if t == 0:
                    continue
                if vf is not None and not (math.isfinite(float(vf[b, t])) and float(vf[b, t]) > 0.5):
                    continue
                if uv is not None and (not math.isfinite(float(uv[b, t])) or float(uv[b, t]) > 0.5):
                    continue
                if vo is not None and not (math.isfinite(float(vo[b, k])) and float(vo[b, k]) > 0.5):
                    continue
                w = 1.0
                if sw is not None:
                    s = float(sw[b] if sw.numel() == B else sw.reshape(B, K)[b, k])
                    w = s if (math.isfinite(s) and s > 0) else 0.0
                if w == 0.0:
                    continue
                vis, void = False, False
                frame = tm[b, t, k].double()
                igf = None if ig is None else (ig[b, t, 0] if ig.ndim == 5 else ig[b, t]).double()
                for v_ in range(frame.numel()):
                    v = float(frame.reshape(-1)[v_])
                    ok = math.isfinite(v) and -0.5 <= v <= 1.5
                    if igf is not None:
                        iv = float(igf.reshape(-1)[v_])
                        if (not math.isfinite(iv)) or iv > 0.5:
                            ok = False
                    if not ok:
                        void = True
                    elif v > 0.5:
                        vis = True
                if (not vis) and void:
                    continue
                z = float(logits[b * K + k, t, 0])
                y = 1.0 if vis else 0.0
                ell = max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
                if gamma > 0:
                    p = 1.0 / (1.0 + math.exp(-z))
                    pt = p if y > 0.5 else 1.0 - p
                    ell *= max(0.0, 1.0 - pt) ** gamma
                num += w * ell
                den += w
    dg = den if den_global is None else float(den_global)
    return num / (max(dg, 1e-6) / ws), den


def _adv_case(rng: random.Random, gen: torch.Generator):
    B, T, K, H, W = rng.randint(1, 3), rng.randint(2, 5), rng.choice([1, 1, 2]), 4, 5
    tm = (torch.rand(B, T, K, H, W, generator=gen) > rng.choice([0.6, 0.95, 1.01])).double()
    if rng.random() < 0.5:                                    # NaN / Inf / out-of-range target pixels
        idx = torch.rand(tm.shape, generator=gen) < 0.05
        tm[idx] = rng.choice([float("nan"), float("inf"), -3.0, 7.0])
    ig = (torch.rand(B, T, 1, H, W, generator=gen) > 0.9) if rng.random() < 0.6 else None
    if ig is not None and rng.random() < 0.3:
        ig = ig.double()
        ig[0, -1] = 1.0                                       # fully ignored frame
        if rng.random() < 0.5:
            ig[0, 0, 0, 0, 0] = float("nan")
    vf = (torch.rand(B, T, generator=gen) > 0.25).double() if rng.random() < 0.7 else None
    if vf is not None and rng.random() < 0.3:
        vf[0, 1] = float("nan")
    uv = (torch.rand(B, T, generator=gen) > 0.8).double() if rng.random() < 0.5 else None
    sw = None
    if rng.random() < 0.6:
        sw = torch.rand(B, generator=gen).double()
        if rng.random() < 0.4:
            sw[0] = rng.choice([0.0, -1.0, float("nan"), float("inf")])
    vo = (torch.rand(B, K, generator=gen) > 0.3).double() if (K > 1 and rng.random() < 0.6) else None
    logits = (torch.randn(B * K, T, 1, generator=gen) * 3).double()
    return logits, tm, vf, ig, sw, uv, vo


def test_loss_240_fp64_adversarial_trials_reference_and_zero_void_grad(impl) -> None:
    rng = random.Random(20)
    gen = torch.Generator().manual_seed(20)
    n_void_checked = 0
    for trial in range(240):
        logits, tm, vf, ig, sw, uv, vo = _adv_case(rng, gen)
        gamma = rng.choice([0.0, 0.0, 2.0])
        z = logits.clone().requires_grad_(True)                          # true FP64 path (FP64 accumulation)
        kw = dict(valid_frame_mask=vf, ignore_pixel_mask=ig, sample_weights=sw, unknown_void_frames=uv,
                  valid_objects=vo, focal_gamma=gamma)
        loss, parts = impl.pre_vis_occ_loss(z, tm, **kw)
        ref, den = _ref_loss(logits, tm, vf, ig, sw, uv, vo, gamma)
        assert loss.dtype == torch.float64 and math.isfinite(float(loss.detach())), trial
        assert abs(float(loss) - ref) <= 1e-11 * max(1.0, abs(ref)), (trial, float(loss), ref)
        assert abs(float(parts["den"]) - den) <= 1e-12 * max(1.0, den)
        l32, _ = impl.pre_vis_occ_loss(logits.float(), tm, **kw)         # production FP32 path
        assert l32.dtype == torch.float32 and abs(float(l32) - ref) <= 2e-5 * max(1.0, abs(ref)), (trial, float(l32))
        loss.backward()
        y, w = impl.build_vis_targets(tm, valid_frame_mask=vf, ignore_pixel_mask=ig, sample_weights=sw,
                                      unknown_void_frames=uv, valid_objects=vo)
        void = (w.reshape(z.shape) <= 0)
        assert torch.count_nonzero(z.grad[void]) == 0                    # exactly 0.0 void grad
        n_void_checked += int(void.sum())
        # mutate every void payload (logits -> NaN/Inf, targets of void frames -> garbage): nothing changes
        z2 = z.detach().clone()
        z2[void] = torch.tensor([float("nan"), float("inf"), -1e30], dtype=z2.dtype)[torch.arange(int(void.sum())) % 3]
        z2.requires_grad_(True)
        loss2, _ = impl.pre_vis_occ_loss(z2, tm, **kw)
        loss2.backward()
        assert torch.equal(loss2.detach(), loss.detach()), trial
        assert torch.equal(z2.grad[~void], z.grad[~void]) and torch.count_nonzero(z2.grad[void]) == 0
    assert n_void_checked > 500


def test_loss_ddp_global_denominator_equals_single_rank_concat_ws2_to_8(impl) -> None:
    gen = torch.Generator().manual_seed(5)
    for ws in range(2, 9):
        for tiny in (False, True):
            B = ws * 2
            tm = (torch.rand(B, 4, 1, 4, 4, generator=gen) > 0.7).float()
            vf = torch.ones(B, 4)
            vf[2:4] = 0.0                                            # rank 1 entirely void
            sw = torch.rand(B, generator=gen) * (1e-3 if tiny else 1.0)   # tiny D < ws exercises the clamp
            z = torch.randn(B, 4, 1, generator=gen, dtype=torch.float64)
            zc = z.clone().requires_grad_(True)
            lc, pc = impl.pre_vis_occ_loss(zc, tm, valid_frame_mask=vf, sample_weights=sw)
            lc.backward()
            dg = pc["den"]
            g_sum = torch.zeros_like(z)
            for r in range(ws):
                sl = slice(2 * r, 2 * r + 2)
                zr = z[sl].clone().requires_grad_(True)
                lr, pr = impl.pre_vis_occ_loss(zr, tm[sl], valid_frame_mask=vf[sl], sample_weights=sw[sl],
                                               den_global=dg, world_size=ws)
                lr.backward()
                g_sum[sl] = zr.grad / ws                              # DDP grad averaging
                if r == 1:
                    assert float(pr["den"]) == 0.0 and torch.count_nonzero(zr.grad) == 0
            assert torch.allclose(g_sum, zc.grad.double(), rtol=1e-6, atol=1e-12), (ws, tiny)


def test_loss_compiled_parts_match_eager_and_keep_void_grad_zero(impl) -> None:
    import torch._dynamo as dy

    rng, gen = random.Random(3), torch.Generator().manual_seed(3)
    dy.reset()
    for trial in range(6):
        logits, tm, vf, ig, sw, uv, vo = _adv_case(rng, gen)
        kw = dict(valid_frame_mask=vf, ignore_pixel_mask=ig, sample_weights=sw, unknown_void_frames=uv,
                  valid_objects=vo, focal_gamma=2.0 if trial % 2 else 0.0)
        z0 = logits.float().clone().requires_grad_(True)
        z1 = logits.float().clone().requires_grad_(True)
        l0, _ = impl.pre_vis_occ_loss(z0, tm, **kw)
        l1, _ = impl.pre_vis_occ_loss(z1, tm, compiled=True, **kw)
        (l0 + l1).backward()
        assert torch.allclose(l0, l1, rtol=1e-5, atol=1e-6), trial
        assert torch.allclose(z0.grad, z1.grad, rtol=1e-5, atol=1e-7)
        assert torch.equal(z0.grad == 0, z1.grad == 0) or torch.count_nonzero(z1.grad[z0.grad == 0]) == 0
    with pytest.raises(ValueError):
        impl.pre_vis_occ_loss(z0, tm, world_size=2)


def test_unknown_void_frames_index_lists_and_flags_agree(impl) -> None:
    """bug-hunter #2751 P2: the lab's per-sample frame-index lists (G11 Phase-6 / G20-B1) == (B, T) flags."""
    gen = torch.Generator().manual_seed(11)
    tm = (torch.rand(3, 5, 1, 4, 4, generator=gen) > 0.6).float()
    z = torch.randn(3, 5, 1, generator=gen)
    lists = [[1, 3], [], [4, 9, -1]]                         # out-of-range indices are ignored
    flags = torch.zeros(3, 5, dtype=torch.bool)
    flags[0, 1] = flags[0, 3] = flags[2, 4] = True
    l1, _ = impl.pre_vis_occ_loss(z, tm, unknown_void_frames=lists)
    l2, _ = impl.pre_vis_occ_loss(z, tm, unknown_void_frames=flags)
    l3, _ = impl.pre_vis_occ_loss(z, tm, unknown_void_frames=flags.float())
    l4, _ = impl.pre_vis_occ_loss(z, tm, unknown_void_frames=lists, compiled=True)
    assert torch.equal(l1, l2) and torch.equal(l1, l3) and torch.allclose(l1, l4, rtol=1e-6)
    y, w = impl.build_vis_targets(tm, unknown_void_frames=lists)
    assert torch.equal(w.reshape(3, 5)[flags], torch.zeros(3))
    with pytest.raises(TypeError):
        impl.pre_vis_occ_loss(z, tm, unknown_void_frames=flags.long())
    with pytest.raises(ValueError):
        impl.pre_vis_occ_loss(z, tm, unknown_void_frames=[[1]])


_GLOO = r"""
import json, os, sys, torch, torch.distributed as dist, importlib.util
rank, ws, initf, core = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
spec = importlib.util.spec_from_file_location('core', core); m = importlib.util.module_from_spec(spec)
sys.modules['core'] = m; spec.loader.exec_module(m)
dist.init_process_group('gloo', init_method='file://' + initf, rank=rank, world_size=ws)
g = torch.Generator().manual_seed(7)
tm = (torch.rand(2 * ws, 4, 1, 4, 4, generator=g) > 0.7).float(); vf = torch.ones(2 * ws, 4); vf[2:4] = 0
z = torch.randn(2 * ws, 4, 1, generator=g)
sl = slice(2 * rank, 2 * rank + 2)
zr = z[sl].clone().requires_grad_(True)
l, p = m.pre_vis_occ_loss(zr, tm[sl], valid_frame_mask=vf[sl])          # real all_reduce path
l.backward()
gr = zr.grad.clone(); dist.all_reduce(gr)                                 # emulate DDP average on the batch rows
out = [None] * ws; dist.all_gather_object(out, {'den_eff': float(p['den_eff']), 'grad': (zr.grad / ws).tolist()})
if rank == 0:
    zc = z.clone().requires_grad_(True); lc, _ = m.pre_vis_occ_loss(zc, tm, valid_frame_mask=vf, world_size=1); lc.backward()
    full = sum([o['grad'] for o in out], [])
    print('G20JSON ' + json.dumps({'den_eff': [o['den_eff'] for o in out], 'max_abs': float((torch.tensor(full) - zc.grad).abs().max())}))
dist.destroy_process_group()
"""


def test_loss_real_gloo_allreduce_path_matches_concat(impl) -> None:
    initf = TMP_BASE / f"gloo_{uuid.uuid4().hex}"
    TMP_BASE.mkdir(parents=True, exist_ok=True)
    procs = [subprocess.Popen([sys.executable, "-c", _GLOO, str(r), "2", str(initf), str(pathlib.Path(impl.__file__))],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}) for r in range(2)]
    outs = [p.communicate(timeout=180) for p in procs]
    initf.unlink(missing_ok=True)
    line = next(x for x in outs[0][0].splitlines() if x.startswith("G20JSON "))
    r = json.loads(line[8:])
    assert r["den_eff"][0] == r["den_eff"][1] and r["max_abs"] <= 1e-6, r


def test_nan_safe_zero_anchor(impl) -> None:
    for fill in (1.0, float("inf"), float("nan")):
        x = torch.randn(2, 3, 1)
        x[0, 0, 0] = fill
        x.requires_grad_(True)
        a = impl.nan_safe_zero_anchor(x)
        a.backward()
        assert a.item() == 0.0 and torch.count_nonzero(x.grad) == 0


# ------------------------------------------------------------------------------------------- drop-in (toy)
class _ToyBlock(nn.Module):
    def __init__(self, d: int = 24) -> None:
        super().__init__()
        self.mid_q_norm = nn.LayerNorm(d)
        self.lin = nn.Linear(d, d)

    def forward(self, x, prompt_mask, *, occ_stats_in=None, return_corr_aux=False, valid_objects=None,
                id_emb_mid=None):
        return {"delta_x": self.lin(self.mid_q_norm(x))}


class _ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mid_corr_block = _ToyBlock()
        self.out = nn.Linear(24, 1)

    def forward(self, x, pm):
        mo = self.mid_corr_block(x, pm)
        return {"mask_logits": self.out(mo["delta_x"]).mean(dim=(2, 3)), "occ_logits": x.mean(dim=(2, 3, 4))[..., None]}


def test_dropin_install_uninstall_refcount_identity_and_zero_residue() -> None:
    torch.manual_seed(0)
    m = _ToyModel()
    sd0 = {k: v.clone() for k, v in m.state_dict().items()}
    x, pm = _x(), _pm()
    ref = m(x, pm)
    h1 = g20.install_g20_pre_mem_vis_head(m)
    h2 = g20.install_g20_pre_mem_vis_head(m)
    out = m(x, pm)
    assert torch.equal(out["mask_logits"], ref["mask_logits"]) and out["pre_occ_logits"].shape == (2, 5, 1)
    assert len(g20.g20_head_params(m)) == 5 and h1.report["n_params"] > 0
    h1.uninstall()
    assert "pre_occ_logits" in m(x, pm)
    h2.uninstall()
    o3 = m(x, pm)
    assert "pre_occ_logits" not in o3 and torch.equal(o3["mask_logits"], ref["mask_logits"])
    assert set(m.state_dict()) == set(sd0) and "forward" not in m.mid_corr_block.__dict__
    assert not m._forward_hooks and g20.g20_head_params(m) == []
    with pytest.raises(ValueError):
        g20.install_g20_pre_mem_vis_head(nn.Linear(2, 2))
    assert m.mid_corr_block.__dict__.get("vis_pre_head", "absent") == "absent"
    # loss + anchor flow (weight 0 -> exact zero, head attached)
    g20.install_g20_pre_mem_vis_head(m)
    o = m(x, pm)
    l0 = o["mask_logits"].square().mean()
    l1 = l0 + g20.nan_safe_zero_anchor(o["pre_occ_logits"])
    assert torch.equal(l0, l1)
    l1.backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in g20.g20_head_params(m))
    g20.uninstall_g20_pre_mem_vis_head(m)


def test_dropin_compiled_block_fullgraph_zero_graph_breaks() -> None:
    import torch._dynamo as dy

    torch.manual_seed(0)
    m = _ToyModel()
    g20.install_g20_pre_mem_vis_head(m)
    x, pm = _x(), _pm()
    eager = m(x, pm)
    dy.reset()
    m.mid_corr_block.compile(fullgraph=True, backend="eager")
    out = m(x, pm)
    assert torch.allclose(out["pre_occ_logits"], eager["pre_occ_logits"], rtol=0, atol=1e-6)
    e = dy.explain(m.mid_corr_block.forward)(x, pm)
    assert e.graph_break_count == 0
    g20.uninstall_g20_pre_mem_vis_head(m)


def test_g19_pre_occ_tau_gate_semantics() -> None:
    class Streamer:
        def __init__(self) -> None:
            self.model = _ToyModel()

        def __call__(self, frames, pm):
            out = self.model(frames, pm)
            return out["mask_logits"][0, -1], float(out["occ_logits"][0, -1, 0])

    s = Streamer()
    gate, remove = g20.attach_g19_pre_occ_gate(s, tau=0.5)
    assert json.dumps({"tau_occ": gate}) == '{"tau_occ": 0.5}' and float(gate) == 0.5
    _, occ = s(_x(B=1), _pm(B=1))
    p = float(torch.sigmoid(gate._source.last_pre_occ.reshape(-1)[-1]))
    for occ_p in (0.0, 0.49, 0.51, 1.0):                      # the decision ignores the contaminated occ_p
        assert (occ_p >= gate) == (p >= 0.5)
    gate2 = g20.G19PreOccTau(1.1, gate._source)
    assert (1.0 >= gate2) is False
    remove()
    assert g20.g20_head_params(s.model) == []


# ------------------------------------------------------------------------- patched upstream: debug H4-K4 model
_UP = r"""
import json, sys, torch
from second_opt.vos import models as M
from second_opt.vos.models import build_vos_model, partition_vos_model
res = {}
torch.manual_seed(0)
m0 = build_vos_model('debug_corrgdn2_3to1_mfbank', t_len=4, img_size=64)
torch.manual_seed(0)
m1 = build_vos_model('debug_corrgdn2_3to1_mfbank', t_len=4, img_size=64, vis_pre_head=True)
s0, s1 = m0.state_dict(), m1.state_dict()
extra = sorted(set(s1) - set(s0))
res['has_mid'] = m0.mid_corr_block is not None
res['extra_keys'] = extra
res['common_bitwise_equal'] = all(torch.equal(s0[k], s1[k]) for k in s0)
part = partition_vos_model(m1)
head = dict(m1.mid_corr_block.vis_pre_head.named_parameters())
where = {}
for gname, grp in part.vos_aux_groups.items():
    for _, q in grp:
        for n, p in head.items():
            if p is q:
                where.setdefault(n, []).append(gname)
mat = getattr(part, 'matrix_params', [])
res['head_in_matrix'] = any(getattr(spec, 'param', spec) is p for spec in mat for p in head.values())
res['groups'] = where
res['aux_groups'] = sorted(part.vos_aux_groups)
print('G20JSON ' + json.dumps(res))
"""


def test_patched_upstream_rng_isolated_and_aux_partition(worktrees) -> None:
    r = _run_json(_UP, [], worktrees["stacked"] / "b300_400m_scratch/src")
    assert r["has_mid"], r
    assert r["extra_keys"] == ["mid_corr_block.vis_pre_head.fc1.bias", "mid_corr_block.vis_pre_head.fc1.weight",
                               "mid_corr_block.vis_pre_head.fc2.bias", "mid_corr_block.vis_pre_head.fc2.weight",
                               "mid_corr_block.vis_pre_head.proj.weight"], r
    assert r["common_bitwise_equal"] and not r["head_in_matrix"], r
    g = r["groups"]
    assert set(g) == {"fc1.bias", "fc1.weight", "fc2.bias", "fc2.weight", "proj.weight"} and all(len(v) == 1 for v in g.values()), r
    assert g["fc1.bias"] == g["fc2.bias"] == ["aux_no_wd"], r                 # no WD on biases
    assert g["fc1.weight"] == g["fc2.weight"] == g["proj.weight"] == ["aux_decay"], r   # AdamW bucket, not Muon


_CLI = r"""
import json
from second_opt.vos import train_vos as tv
p = tv.build_vos_arg_parser()
a = p.parse_args(['--run-name', 'x', '--vis-pre-head', '--vis-pre-occ-weight', '0.15', '--vis-pre-focal-gamma', '2'])
d = p.parse_args(['--run-name', 'x'])
src = open(tv.__file__).read()
print('G20JSON ' + json.dumps({'a': [a.vis_pre_head, a.vis_pre_occ_weight, a.vis_pre_focal_gamma],
      'd': [d.vis_pre_head, d.vis_pre_occ_weight, d.vis_pre_focal_gamma], 'loss_wired': '_g20_vis_loss(' in src,
      'anchor_wired': '_g20_anchor(_g20_pre)' in src, 'g19_present': 'nan_safe_zero_anchor(unc_logits)' in src}))
"""


def test_patched_train_vos_cli_and_loss_wiring_stacked(worktrees) -> None:
    r = _run_json(_CLI, [], worktrees["stacked"] / "b300_400m_scratch/src")
    assert r == {"a": [True, 0.15, 2.0], "d": [False, 0.0, 0.0], "loss_wired": True, "anchor_wired": True,
                 "g19_present": True}, r


# =========================================================================================== GPU (real 400M)
def build_base_g20(B: int, T: int, S: int, dev: "torch.device", *, head: bool, compile_regions: bool,
                   rung: str | None = None) -> dict:
    """The G13 harness `prod` base (`build_prod_base_400m`) with the G20 head attached BEFORE the optimizer is built
    (so the head params are partitioned into the aux AdamW groups) and an optional `walnut_fast_stack_v1` rung."""
    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
    from second_opt.vos.gmoe import collect_gmoe_layers
    from second_opt.vos.gmoe import layers as _gl

    from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile
    from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
    from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
        H4K4DenseTrunkStackConfig,
        WalnutH4K4Config,
        _build_h4k4_optimizer_and_loss,
        apply_walnut_h4k4_dense_trunk_stack,
        build_walnut_h4k4_model,
    )
    from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import VOSLossQ4Gen20D

    T13._install_walnut_gmoe_semantics()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=S, t_len=max(8, T)), device=dev,
                                    extra_kwargs={"layer_pattern": tuple("HHAAHHAA")})
    for m in model.modules():
        if isinstance(m, _gl.VideoGroupedMoE):
            m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = True, 1.0, 3.5, False
        if isinstance(m, _gl.RoutedExperts):
            m.use_gluon_fc2_combine_tma = True
    hh = g20.install_g20_pre_mem_vis_head(model) if head else None
    opt, crit_raw, zclip = _build_h4k4_optimizer_and_loss(model, dev)
    apply_walnut_h4k4_dense_trunk_stack(model, H4K4DenseTrunkStackConfig(enable_regional_compile=False),
                                        criterion=None, optimizer=opt, zclip=zclip)
    g1.patch_walnut_h4k4_g1_fusions(model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                    enable_seam2_nvfp4_rht=True)
    crit = VOSLossQ4Gen20D(crit_raw, device="cuda", empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5, occ_mode="ia_bce",
                           boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5, tversky_gamma=1.33,
                           lovasz_error_ordered=False)
    stack = None
    if rung:
        from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs

        stack = fs.apply_walnut_fast_stack_v1(model, opt, config=fs.WalnutFastStackV1Config.up_to_rung(rung))
    if compile_regions:
        apply_regional_compile(model, None, mode="default", dynamic=False, fullgraph=True,
                               compile_gdn2_prologue=True, patch_1x1_channels_last=False)
    g = torch.Generator(device=dev).manual_seed(123)
    batch = {"frames": torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g),
             "prompt": (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float(),
             "targets": (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float(),
             "valid_frame_mask": torch.ones(B, T, device=dev)}
    return {"model": model, "opt": opt, "zclip": zclip, "crit": crit, "gmoe": collect_gmoe_layers(model),
            "batch": batch, "head": hh, "stack": stack}


def g20_fwd_loss(base: dict, model: nn.Module | None = None, *, weight: float = 0.0, batch: dict | None = None):
    """Harness loss = Gen20D criterion (train_vos weights) + GMoE aux + (G20) weight * vis BCE or exact-zero anchor."""
    from second_opt.vos.gmoe import gmoe_aux_z_loss_scope

    m = model if model is not None else base["model"]
    b = batch if batch is not None else base["batch"]
    dev = b["frames"].device
    with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as acc:
        out = m(b["frames"], b["prompt"], return_aux=True)
        lv, _ = base["crit"](out["mask_logits"], b["targets"], occ_logits=out.get("occ_logits"),
                             valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=out.get("aux_mask_logits"),
                             corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=out.get("pass1_mask_logits_s4"),
                             unc_logits=out.get("unc_logits"), unc_weight=0.15, pass1_aux_weight=0.25,
                             return_metrics=False)
        loss = lv + acc.value(device=dev) / float(max(1, acc.count))
        parts = None
        pre = out.get("pre_occ_logits")
        if pre is not None:
            if weight > 0.0:
                lvis, parts = g20.pre_vis_occ_loss(pre, b["targets"], valid_frame_mask=b["valid_frame_mask"],
                                                   compiled=True)
                loss = loss + weight * lvis
            else:
                loss = loss + g20.nan_safe_zero_anchor(pre)
    return out, loss, parts


_GPU_PARITY = r"""
import json, sys, torch
from gb300_speedup_lab.walnut_h4k4_lab import test_g20_pre_mem_vis_head as TT
from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20
import torch._dynamo.utils as du
compile_regions = sys.argv[1] == '1'
torch._functorch.config.donated_buffer = False          # two autograd.grad calls on one compiled graph below
dev = torch.device('cuda')
base = TT.build_base_g20(1, 8, 256, dev, head=False, compile_regions=compile_regions, rung='g14')
model = base['model']
snap = T13._Snapshot(model)
snapc = T13._Snapshot(base['crit'])                     # criterion state (e.g. Lovasz seed) restored too
def fwd():
    snap.restore()
    snapc.restore()
    out, loss, _ = TT.g20_fwd_loss(base)
    torch.cuda.synchronize()
    return {k: v.detach().clone() for k, v in out.items() if isinstance(v, torch.Tensor)}, loss.detach().clone()
o0, l0 = fwd()
o0b, l0b = fwd()                                           # forward determinism control
h = g20.install_g20_pre_mem_vis_head(model)
du.counters['graph_break'].clear()
o1, l1 = fwd()
h.uninstall()
o0c, l0c = fwd()                                           # stock again AFTER the head call (order control)
h = g20.install_g20_pre_mem_vis_head(model)
res = {'compile': compile_regions, 'stock_repeat_outputs_equal': all(torch.equal(o0[k], o0b[k]) for k in o0),
       'stock_repeat_loss_rel': float((l0 - l0b).abs() / l0.abs().clamp_min(1e-12)),
       'stock_after_head_loss_rel': float((l0 - l0c).abs() / l0.abs().clamp_min(1e-12)),
       'stock_after_head_outputs_equal': all(torch.equal(o0[k], o0c[k]) for k in o0),
       'losses': [float(l0), float(l0b), float(l1), float(l0c)],
       'head_vs_stock_loss_rel': float((l0 - l1).abs() / l0.abs().clamp_min(1e-12)),
       'outputs_bitwise_equal': all(torch.equal(o0[k], o1[k]) for k in o0), 'n_outputs': len(o0),
       'has_pre_occ': 'pre_occ_logits' in o1, 'pre_occ_shape': list(o1['pre_occ_logits'].shape),
       'graph_breaks': int(sum(du.counters['graph_break'].values()))}
# single forward: the anchor injects exactly 0 upstream gradient (mask logits grads bitwise equal, head output grad 0)
snap.restore()
snapc.restore()
out, loss1, _ = TT.g20_fwd_loss(base)
pre = out['pre_occ_logits']
anc = g20.nan_safe_zero_anchor(pre)
loss0 = loss1 - anc
res['loss_bitwise_equal'] = bool(torch.equal(loss0 + anc, loss0)) and float(anc) == 0.0   # same forward: L + anchor == L
g1 = torch.autograd.grad(loss1, [out['mask_logits'], pre], retain_graph=True)
g0 = torch.autograd.grad(loss0, [out['mask_logits']], retain_graph=True)
res['mask_logit_grads_bitwise_equal'] = bool(torch.equal(g0[0], g1[0]))
res['pre_occ_grad_all_zero'] = int(torch.count_nonzero(g1[1])) == 0
loss1.backward()
hp = g20.g20_head_params(model)
res['head_grads_all_zero'] = all(p.grad is not None and int(torch.count_nonzero(p.grad)) == 0 for p in hp)
h.uninstall()
print('G20JSON ' + json.dumps(res))
"""


@CUDA
@pytest.mark.parametrize("compile_regions", ["0", "1"])
def test_gpu_400m_step0_identity_parity_head_weight0(compile_regions: str) -> None:
    r = _run_json(_GPU_PARITY, [compile_regions], UPSTREAM_SRC, cpu=False)
    assert r["stock_repeat_outputs_equal"] and r["has_pre_occ"] and r["pre_occ_shape"] == [1, 8, 1], r
    # forward outputs: head on (w=0) vs stock bitwise. The Gen20D criterion itself is run-to-run nondeterministic
    # (stock vs stock loss differs at the same order), so the loss delta is checked on ONE forward: L + anchor == L.
    assert r["loss_bitwise_equal"] and r["outputs_bitwise_equal"], r
    noise = max(r["stock_repeat_loss_rel"], r["stock_after_head_loss_rel"])
    assert r["stock_after_head_outputs_equal"] and r["head_vs_stock_loss_rel"] <= max(10 * noise, 1e-6), r
    assert r["mask_logit_grads_bitwise_equal"] and r["pre_occ_grad_all_zero"] and r["head_grads_all_zero"], r
    assert r["graph_breaks"] == 0, r
    print(f"  [g20 parity compile={compile_regions}] head on (w=0) vs stock: {r['n_outputs']} outputs bitwise; "
          f"L+anchor == L bitwise; anchor upstream grad exactly 0; 0 graph breaks; criterion repeat-noise rel "
          f"{r['stock_repeat_loss_rel']:.2e} (head vs stock {r['head_vs_stock_loss_rel']:.2e})")


_GPU_BENCH = r"""
import json, sys, torch
from gb300_speedup_lab.walnut_h4k4_lab import test_g20_pre_mem_vis_head as TT
from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20
import torch._dynamo.utils as du
B, T, S = (int(v) for v in sys.argv[1].split('x'))
dev = torch.device('cuda')
torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
base = TT.build_base_g20(B, T, S, dev, head=False, compile_regions=True, rung='g14')
model = base['model']
def step(on):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    base['opt'].zero_grad(set_to_none=True)
    for p in g20.g20_head_params(model):
        p.grad = None
    torch.cuda.synchronize(); e0.record()
    out, loss, _ = TT.g20_fwd_loss(base, weight=0.15 if on else 0.0)
    loss.backward()
    base['zclip'].clip(base['model'].parameters())
    base['opt'].step()
    for gl_ in base['gmoe']:
        gl_.update_route_biases()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1)
times = {'off': [], 'on': []}
h = None
gb = 0
blocks = []
for rnd in range(7):                                  # same process, alternating blocks (cancels drift)
    for on in (False, True):
        if on and h is None:
            h = g20.install_g20_pre_mem_vis_head(model)
        if not on and h is not None:
            h.uninstall(); h = None
        du.counters['graph_break'].clear()
        for _ in range(3):                             # warm-up / recompile after each toggle (untimed)
            step(on)
        ts = [step(on) for _ in range(10)]
        gb += int(sum(du.counters['graph_break'].values()))
        if rnd > 0:
            times['on' if on else 'off'] += ts
            blocks.append(sorted(ts)[len(ts) // 2])
med = {k: sorted(v)[len(v) // 2] for k, v in times.items()}
pair = []
for i in range(len(blocks) // 2):                     # on-block minus the mean of its neighbouring off-blocks
    nxt = blocks[2 * i + 2] if 2 * i + 2 < len(blocks) else blocks[2 * i]
    pair.append(blocks[2 * i + 1] - 0.5 * (blocks[2 * i] + nxt))
pair.sort()
print('G20JSON ' + json.dumps({'shape': sys.argv[1], 'median_ms': med, 'overhead_ms': pair[len(pair) // 2],
      'overhead_pooled_median_ms': med['on'] - med['off'], 'block_medians': blocks, 'paired_deltas': pair,
      'n': {k: len(v) for k, v in times.items()}, 'graph_breaks': gb, 'times': times}))
"""


_GPU_PROF = r"""
import json, sys, torch
import torch.nn as nn
from torch.profiler import profile, ProfilerActivity
from gb300_speedup_lab.walnut_h4k4_lab import test_g20_pre_mem_vis_head as TT
from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
from gb300_speedup_lab.walnut_h4k4_lab import g20_pre_mem_vis_head as g20
B, T, S = (int(v) for v in sys.argv[1].split('x'))
dev = torch.device('cuda')
torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
base = TT.build_base_g20(B, T, S, dev, head=False, compile_regions=True, rung='g14')
model = base['model']
def step(on):
    base['opt'].zero_grad(set_to_none=True)
    for p in g20.g20_head_params(model):
        p.grad = None
    out, loss, _ = TT.g20_fwd_loss(base, weight=0.15 if on else 0.0)
    loss.backward()
    base['zclip'].clip(base['model'].parameters())
    base['opt'].step()
    for gl_ in base['gmoe']:
        gl_.update_route_biases()
class _Frozen:
    # every CUDA tensor reachable from the params / optimizer / ZClip objects (in place), plus the module + criterion
    # snapshots: each measured step starts from the SAME training state in both arms, so MoE routing / expert loads,
    # optimizer state and clip state are identical and the paired difference isolates the head.
    def __init__(self):
        self.t, seen, vis = [], set(), set()
        def walk(o, d):
            if d > 6 or id(o) in vis or isinstance(o, nn.Module):
                return
            vis.add(id(o))
            if isinstance(o, torch.Tensor):
                if o.is_cuda and id(o) not in seen:
                    seen.add(id(o)); self.t.append((o, o.detach().clone()))
                return
            if isinstance(o, dict):
                for v in o.values():
                    walk(v, d + 1)
                for k in o.keys():
                    if isinstance(k, torch.Tensor):
                        walk(k, d + 1)
            elif isinstance(o, (list, tuple, set)):
                for v in o:
                    walk(v, d + 1)
            elif hasattr(o, '__dict__') and not isinstance(o, type):
                for v in vars(o).values():
                    walk(v, d + 1)
        walk(list(model.parameters()), 0)
        walk(base['opt'], 0)
        walk(base['zclip'], 0)
        self.snap, self.snapc = T13._Snapshot(model), T13._Snapshot(base['crit'])
    def restore(self):
        with torch.no_grad():
            for t, c in self.t:
                t.copy_(c)
        self.snap.restore(); self.snapc.restore()
for _ in range(3):
    step(False)                                         # optimizer / clip state materialised before the snapshot
torch.cuda.synchronize()
fz = _Frozen()
res = {'off': [], 'on': [], 'kernels_off': [], 'kernels_on': [], 'n_frozen_tensors': len(fz.t)}
h = None
for on in (False, True) * 7:
    if on and h is None:
        h = g20.install_g20_pre_mem_vis_head(model)
    if not on and h is not None:
        h.uninstall(); h = None
    for _ in range(3):                                  # (re)compile warm-up after each toggle
        fz.restore(); step(on)
    tot, nk = [], []
    for _ in range(4):
        fz.restore()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            step(on)
            torch.cuda.synchronize()
        evs = prof.key_averages()
        tot.append(sum(e.device_time_total for e in evs) / 1000.0)
        nk.append(sum(e.count for e in evs if e.device_time_total > 0))
    k = 'on' if on else 'off'
    res[k].append(sum(sorted(tot)[1:3]) / 2.0)        # block = mean of the 2 middle steps
    res['kernels_' + k].append(sorted(nk)[2])
pair = sorted(res['on'][i] - res['off'][i] for i in range(len(res['on'])))
res['gpu_overhead_ms'] = pair[len(pair) // 2]
res['paired_gpu_deltas_ms'] = pair
res['extra_kernels_per_step'] = sorted(res['kernels_on'])[3] - sorted(res['kernels_off'])[3]
fz.restore()
print('G20JSON ' + json.dumps(res))
"""


@CUDA
@pytest.mark.parametrize("shape", ["8x8x512", "1x8x512"])
def test_gpu_400m_overhead_and_zero_graph_breaks_512(shape: str) -> None:
    """Gate: GPU kernel time per train step (torch.profiler CUDA activity, same process, 7 alternating off/on blocks
    of 4 profiled steps after 3 warm-up steps each; paired median) with the head at weight 0.15 must stay within
    0.5 ms of stock. Every measured step starts from one frozen training state (params, optimizer + ZClip state,
    module buffers incl. MoE route biases, criterion, RNG restored in place before it), so both arms do identical
    routed-expert work and the paired difference isolates the head. Wall-clock (CUDA events) is reported too: these steps are host-launch-bound (GPU busy ~70 of
    ~165 ms at 1x8x512), so its +-3 ms block-to-block noise cannot resolve 0.5 ms; the extra kernel launches per step
    give the host-side cost."""
    pr = _run_json(_GPU_PROF, [shape], UPSTREAM_SRC, cpu=False, timeout=3000)
    r = _run_json(_GPU_BENCH, [shape], UPSTREAM_SRC, cpu=False, timeout=3000)
    print(f"  [g20 overhead {shape} compiled g14] GPU kernel time/step stock {sorted(pr['off'])[3]:.3f} ms, head "
          f"{sorted(pr['on'])[3]:.3f} ms -> paired median +{pr['gpu_overhead_ms']:.3f} ms "
          f"(deltas {[round(d, 3) for d in pr['paired_gpu_deltas_ms']]}), +{pr['extra_kernels_per_step']:.0f} kernels/step; "
          f"wall median {r['median_ms']['off']:.2f} -> {r['median_ms']['on']:.2f} ms (paired {r['overhead_ms']:+.3f}, "
          f"block deltas {[round(d, 2) for d in r['paired_deltas']]})")
    assert r["graph_breaks"] == 0, r
    assert pr["gpu_overhead_ms"] <= 0.5, pr


# =========================================================================================== 2-node DDP gate
def ddp_g20(a) -> dict:
    """Live 2-node RoCEv2 `DDP(static_graph=True)` gate (real 400M H4-K4, g14 stack, regional fullgraph compile,
    BF16 ZClip comm hook) with `vis_pre_occ_weight=0.15`; rank 1 gets an all-void batch every 4th step."""
    import hashlib
    import socket

    import torch.distributed as dist
    import torch._dynamo.utils as du

    from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
    from second_opt.vos import ema_clip as ec

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dev = torch.device("cuda", torch.cuda.current_device())
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
    B, T, S = (int(v) for v in a.shape.split("x"))
    base = build_base_g20(B, T, S, dev, head=True, compile_regions=True, rung=a.rung)
    model, opt = base["model"], base["opt"]
    for p in model.parameters():
        dist.broadcast(p.data, 0)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[dev.index], static_graph=True, broadcast_buffers=False)
    zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
    if not ec.attach_clip_scale_to_optimizer(opt, zc):
        raise RuntimeError("attach_clip_scale_to_optimizer failed")
    params = [p for p in model.parameters() if p.requires_grad]
    hook = ec.register_bf16_zclip_comm_hook(ddp, expected_trainable_numel=sum(p.numel() for p in params),
                                            prefer_cpp=True)
    hook.zclip = zc
    head_ids = {id(p) for p in g20.g20_head_params(model)}
    opt_ids = {id(p) for grp in opt.param_groups for p in grp["params"]} if hasattr(opt, "param_groups") else set()
    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    res: dict = {"rank": rank, "host": socket.gethostname(), "shape": a.shape, "rung": a.rung,
                 "hook_state_type": type(hook).__name__, "n_head_params": len(head_ids),
                 "head_params_in_optimizer": bool(head_ids) and head_ids <= opt_ids if opt_ids else None,
                 "files_sha256": {f: hashlib.sha256((LAB / f).read_bytes()).hexdigest() for f in
                                  ("g20_pre_mem_vis_head.py", "test_g20_pre_mem_vis_head.py",
                                   "g20_pre_mem_vis_head.patch")}}
    du.counters["graph_break"].clear()
    head0 = [p.detach().clone() for p in g20.g20_head_params(model)]
    log, dens = [], []
    for s in range(int(a.steps)):
        b = dict(base["batch"])
        b["frames"] = torch.randn(b["frames"].shape, device=dev, dtype=torch.bfloat16, generator=g)
        b["targets"] = (torch.rand(b["targets"].shape, device=dev, generator=g) > 0.7).float()
        void = rank == 1 and s % 4 == 1
        b["valid_frame_mask"] = (torch.zeros if void else torch.ones)(b["frames"].shape[:2], device=dev)
        opt.zero_grad(set_to_none=True)
        hook.reset_step()
        out, loss, parts = g20_fwd_loss(base, ddp, weight=float(a.weight), batch=b)
        loss.backward()
        zc.clip(params, hook_state=hook)
        opt.step()
        for gl_ in base["gmoe"]:
            gl_.update_route_biases()
        torch.cuda.synchronize()
        log.append([s, "void" if void else "normal", float(loss.detach()), float(parts["den"]), float(parts["den_eff"])])
        dens.append(float(parts["den_eff"]))
    res["log"] = log
    res["nonfinite"] = sum(1 for r in log if not math.isfinite(r[2]))
    res["graph_breaks"] = int(sum(du.counters["graph_break"].values()))
    res["head_params_moved"] = sum(int(not torch.equal(x, p.detach())) for x, p in zip(head0, g20.g20_head_params(model)))
    allden: list = [None] * ws
    dist.all_gather_object(allden, dens)
    res["den_eff_identical_across_ranks"] = all(d == allden[0] for d in allden)
    state = {k: v for k, v in T13.collect_train_state(model, opt, zc).items() if v.is_cuda}
    names = sorted(state)
    alln: list = [None] * ws
    dist.all_gather_object(alln, names)
    res["same_tensor_set"] = all(x == names for x in alln)
    bad_p, bad_s, nan_t = [], [], 0
    for n in names:
        t = state[n].detach()
        ref = t.clone()
        dist.broadcast(ref, 0)
        if not torch.equal(T13._bits(ref), T13._bits(t)):
            (bad_p if n.startswith("param/") else bad_s).append(n)
        if t.is_floating_point() and bool(torch.isnan(t).any()):
            nan_t += 1
    res.update({"n_params": sum(n.startswith("param/") for n in names), "n_opt_state": sum(n.startswith("opt") for n in names),
                "param_mismatch": len(bad_p), "state_mismatch": len(bad_s), "mismatch_examples": (bad_p + bad_s)[:8],
                "tensors_with_nan": nan_t})
    gathered: list = [None] * ws
    dist.all_gather_object(gathered, res)
    if base["stack"] is not None:
        base["stack"].uninstall()
    if rank == 0:
        print("G20_GATE " + json.dumps(gathered), flush=True)
    dist.destroy_process_group()
    return {"ranks": gathered}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ddp_g20",), required=True)
    ap.add_argument("--shape", default="1x8x256")
    ap.add_argument("--rung", default="g14")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--weight", type=float, default=0.15)
    ddp_g20(ap.parse_args())
