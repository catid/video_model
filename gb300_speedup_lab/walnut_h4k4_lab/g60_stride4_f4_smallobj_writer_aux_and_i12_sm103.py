"""Wave G60-Stride4-F4-SmallObj-WriterAux-And-I12-SM103 v3.

Install on the raw PR-2H model before partitioning, regional compilation and DDP.
Keep the lease through backward. The regular PR-2H writer loss is independent.

    with install_f4_smallobj_writer_aux(model) as writer:
        opt = torch.optim.AdamW(model.parameters())
        out = model(frames, prompt, return_aux=True)
        loss = main_loss(out) + writer.loss(out, target_masks, valid_frame_mask=valid)
        loss.backward()
        opt.step()
        weights = export_bank_free_state_dict(model)

Load weights strictly into the corresponding unmodified bank-free constructor.
CLI --cpu runs qualification without a GPU. Then --bench --warmup 4 --iters 4 runs GPU pytest and paired replay
under the caller's GPU1 guard. Use --validate to recheck the saved report.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from unittest.mock import patch

_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_ROOT = _REPO.parent
_WORK = _ROOT / "cache/tmp_g60"
_SRC = _ROOT / "cache/walnut_pr2h_src/src"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g60_stride4_f4_smallobj_writer_aux_and_i12_gb300_bench.json"
_WAVE = "G60-Stride4-F4-SmallObj-WriterAux-And-I12-SM103"
_VERSION = "v3"
_COMMIT = "444dc2b"


def _environment():
    _WORK.mkdir(exist_ok=True, parents=True)
    paths = [str(p) for p in (_SRC, _SRC.parent, _REPO, _TESTS.parent)]
    sys.path[:0] = paths
    sys.dont_write_bytecode = True
    os.environ.update(PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1",
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    for name, sub in (("TMPDIR", ""), ("TEMP", ""), ("TMP", ""), ("TRITON_HOME", ""),
                      ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                      ("TORCH_EXTENSIONS_DIR", "extensions"), ("CUDA_CACHE_PATH", "cuda"),
                      ("XDG_CACHE_HOME", "xdg"), ("TORCH_HOME", "torch"), ("MPLCONFIGDIR", "mpl"),
                      ("TORCH_COMPILE_DEBUG_DIR", "debug")):
        os.environ[name] = str(_WORK / sub)


if __name__ == "__main__":
    _environment()

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from gb300_speedup_lab.walnut_h4k4_lab import g57_pr2h_walnut_native_master_stack_sm103 as g57


def _verify(allow_live_repo=True):
    if g57._VERSION != "v2":
        raise RuntimeError("expected G57 v2")
    g57.verify_walnut_upstream_hashes(_COMMIT, allow_live_repo=allow_live_repo)


def _area4(x):
    # Preserve single-pixel targets and fractional coverage of boundary cells.
    h, w = x.shape[-2:]
    return F.avg_pool2d(x.reshape(-1, 1, h, w).float(), 4, 4).reshape(*x.shape[:-2], -1)


def _check_options(weight, min_area_frac, max_weight_ratio):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("weight must be finite and nonnegative")
    if not torch.finfo(torch.float32).tiny <= min_area_frac <= 1:
        raise ValueError("min_area_frac must be positive and at most one")
    if not math.isfinite(max_weight_ratio) or max_weight_ratio < 1:
        raise ValueError("max_weight_ratio must be finite and at least one")


def inverse_sqrt_area_weights(area_frac: Tensor, valid: Tensor, *,
                              min_area_frac=1e-4, max_weight_ratio=10.0) -> Tensor:
    """Mean-one weights among visible B,T,K entries. Others get exactly zero."""
    _check_options(1., min_area_frac, max_weight_ratio)
    area = area_frac.detach().float()
    visible = valid.bool() & torch.isfinite(area) & (area > 0)
    inv = torch.where(visible, area, 1.).clamp(min_area_frac, 1.).rsqrt()
    # Cap relative to the lightest *observed* valid weight. Clipping at
    # an absolute 10 instead would flatten all objects smaller than 1%.
    lightest = torch.where(visible, inv, torch.finfo(inv.dtype).max).amin().clamp_max(
        1. / math.sqrt(min_area_frac))
    bounded = torch.where(visible, inv.minimum(lightest * max_weight_ratio), 0.)
    return bounded * (visible.sum(dtype=torch.float32) / bounded.sum().clamp_min(1.))


class Stride4SmallObjWriterAuxHead(nn.Module):
    """Project per-object decoder f4 to 8 writer channels and one foreground score.

    Only the live prompt is shared across time. Pool descriptors *before*
    normalization so a full-resolution dense FP32 normalization is unnecessary.
    """

    def __init__(self, in_channels: int, *, weight=0.04, min_area_frac=1e-4, max_weight_ratio=10.0):
        super().__init__()
        _check_options(weight, min_area_frac, max_weight_ratio)
        self.weight = float(weight)
        self.min_area_frac = float(min_area_frac)
        self.max_weight_ratio = float(max_weight_ratio)
        self.writer_proj = nn.Linear(in_channels, 9)
        self.writer_proj._graft_module = True

    def forward(self, f4: Tensor, prompt_mask: Tensor) -> dict[str, Tensor]:
        """Input rows are B,K,T (Walnut decoder order), prompt is B,K,H,W."""
        from second_opt.vos import object_bank_v1 as bank

        if prompt_mask.ndim == 3:
            prompt_mask = prompt_mask[:, None]
        b, k, height, width = prompt_mask.shape
        rows, c, h, w = f4.shape
        if (height, width) != (4*h, 4*w) or rows % (b*k) or c != self.writer_proj.in_features:
            raise ValueError("expected decoder [B*K*T,C,H/4,W/4] and prompt [B,K,H,W]")
        t = rows // (b*k)
        # Linear backward uses its input even where the output gradient is zero.
        x = bank._projection_input(f4.permute(0, 2, 3, 1))
        if not (x.is_cuda and torch.is_autocast_enabled("cuda")):
            x = x.to(self.writer_proj.weight.dtype)
        z = self.writer_proj(x).reshape(b, k, t, h*w, 9)
        with torch.autocast(f4.device.type, enabled=False):
            m0 = _area4(prompt_mask.detach() > .5)
            prompt_mass = m0.sum(-1, keepdim=True)
            anchor = (m0.unsqueeze(-2) @ z[:, :, 0, :, :8].float()).squeeze(-2)
            # Apply the descriptor norm threshold independently of prompt area.
            anchor = anchor / prompt_mass.clamp_min(1e-6)
            return dict(writer_tok=z.reshape(b, k, t, h, w, 9),
                        live_prompt_proto=bank._safe_l2_norm_fp32(anchor, eps=1e-6),
                        live_prompt_valid=(prompt_mass.squeeze(-1) > 0) & (anchor.norm(dim=-1) > 1e-6))

    def compute_loss(self, aux, target_masks, *, valid_frame_mask=None, supervise_frame_mask=None,
                     unknown_void_frames=None, ignore_pixel_mask=None, valid_objects=None):
        """Return the scaled loss and detached diagnostics in B,T,K order.

        Foreground attraction and the PR-2H 0.35 background margin use the
        prompt anchor. Balanced foreground/background scores supervise the
        admission channel, including visible labels with an empty prompt.
        """
        from second_opt.vos import object_bank_v1 as bank

        z = aux["writer_tok"]
        b, k, t, h, w, d = z.shape

        def pixels(x):
            x = x.detach()
            if x.ndim == 4:
                x = x.unsqueeze(2)
            if x.ndim != 5 or x.shape[:2] != (b, t) or x.shape[-2:] != (4*h, 4*w):
                raise ValueError("expected [B,T,(K),H,W] at full resolution")
            return x.expand(b, t, k, 4*h, 4*w)

        with torch.autocast(z.device.type, enabled=False):
            target = pixels(target_masks)
            fg = target > .5
            if ignore_pixel_mask is not None:
                labeled = ~pixels(ignore_pixel_mask).bool()
                fg = fg & labeled
                coverage = _area4(labeled)
            else:
                coverage = 1.
            low = _area4(fg)
            area = low.mean(-1)
            valid = area > 0
            for mask in (valid_frame_mask, supervise_frame_mask):
                if mask is not None:
                    valid = valid & mask.bool().reshape(b, t, 1)
            if unknown_void_frames is not None:
                valid = valid & ~unknown_void_frames.bool().reshape(b, t, 1)
            if valid_objects is not None:
                valid = valid & valid_objects.bool().reshape(b, 1, k)
            weights = inverse_sqrt_area_weights(area, valid, min_area_frac=self.min_area_frac,
                                                max_weight_ratio=self.max_weight_ratio)
            # Only the reduced masks change layout. Do not transpose full-res video.
            masks = torch.stack((low, coverage - low), dim=-2).transpose(1, 2)
            mass = masks.sum(-1, keepdim=True)
            cell_live = valid.transpose(1, 2).unsqueeze(-1)
            if ignore_pixel_mask is not None:
                cell_live = cell_live & (coverage.transpose(1, 2) > 0)
            z = z.reshape(b, k, t, h*w, d)
            z = torch.where(cell_live.unsqueeze(-1), torch.nan_to_num(z.float()), 0.)
            pooled = torch.bmm((masks / mass.clamp_min(1/16)).reshape(-1, 2, h*w),
                               z.reshape(-1, h*w, d)).view(b, k, t, 2, d)
            proto = bank._safe_l2_norm_fp32(pooled[..., :8], eps=1e-6)
            pos, neg = (proto * aux["live_prompt_proto"][:, :, None, None]).sum(-1).unbind(-1)
            has_bg = mass[..., 1, 0] > 0
            anchored = aux["live_prompt_valid"][:, :, None]
            contrast = (1. - pos) * anchored
            margin = F.relu(.35 - pos + neg) * (anchored & has_bg)
            fg_score, bg_score = pooled[..., -1].unbind(-1)
            admission = (F.softplus(-fg_score) + has_bg * F.softplus(bg_score)) / (1. + has_bg.float())
            per_object = (.40 * contrast + .35 * margin + .25 * admission).transpose(1, 2)
            # Keep the autograd edges even if an entire DDP rank is void.
            total = torch.where(valid, per_object * weights, 0.).sum()
            loss = self.weight * total / valid.sum(dtype=torch.float32).clamp_min(1.)
            return loss, dict(area_frac=area, weights=weights, per_object=per_object.detach(),
                              visible=valid, small=valid & (area < .005))

    def loss(self, aux, target_masks, **kwargs):
        return self.compute_loss(aux, target_masks, **kwargs)[0]


def _empty_prompt(model, args, kwargs):
    # PR-2H reads prompt_mask.ndim before entering the decoder. Tag only this
    # synthetic mask so an explicitly supplied empty prompt still trains admission.
    if not (model.training and kwargs.get("return_aux", False)):
        return
    if (args[1] if len(args) > 1 else kwargs.get("prompt_mask")) is not None:
        return
    frames = args[0] if args else kwargs["frames_rgb"]
    prompt = frames.new_zeros((frames.shape[0], 1, *frames.shape[-2:]))
    prompt._g60_missing_prompt = True
    if len(args) > 1:
        return (frames, prompt), kwargs
    return args, dict(kwargs, prompt_mask=prompt)


def _wants_f4(decoder, kwargs):
    prompt = kwargs.get("prompt_mask")
    return (decoder.training and kwargs.get("return_aux", False) and prompt is not None
            and not getattr(prompt, "_g60_missing_prompt", False))


class _WriterOnlyFeatures(dict):
    """Mark a hook-added return_feats on this call without passing an extra decoder keyword."""


def _request_f4(decoder, args, kwargs):
    if _wants_f4(decoder, kwargs) and not kwargs.get("return_feats", False):
        return args, _WriterOnlyFeatures(kwargs, return_feats=True)


def _publish_f4(model, decoder, args, kwargs, out):
    if _wants_f4(decoder, kwargs):
        branch = decoder.f4_writer_aux
        aux = branch.objbank_dec(out["_f4"], kwargs["prompt_mask"])
        out["objbank_aux"] = {**out.get("objbank_aux", {}), "f4": aux}
        if isinstance(kwargs, _WriterOnlyFeatures) and model.roi_refiner is None and model.pointrend_head is None:
            for key in ("_f4", "_f2", "_sobel_mag"):
                out.pop(key, None)


class _Lease(ExitStack):
    def __init__(self, model, head):
        super().__init__()
        self.head = head
        self.decoder = decoder = model.decoder
        # Use an exact strip segment without occupying the native objbank_dec slot.
        self.branch = branch = nn.ModuleDict({"objbank_dec": head}).train(decoder.training)
        with ExitStack() as setup:
            decoder.add_module("f4_writer_aux", branch)
            setup.callback(self._remove)
            setup.enter_context(model.register_forward_pre_hook(_empty_prompt, with_kwargs=True))
            setup.enter_context(decoder.register_forward_pre_hook(_request_f4, with_kwargs=True))
            setup.enter_context(decoder.register_forward_hook(partial(_publish_f4, model), with_kwargs=True))
            self.enter_context(setup.pop_all())

    def _remove(self):
        if self.active:
            del self.decoder.f4_writer_aux

    @property
    def active(self):
        return getattr(self.decoder, "f4_writer_aux", None) is self.branch

    def compute_loss(self, output, target_masks, **kwargs):
        if "valid_objects" in output:
            kwargs.setdefault("valid_objects", output["valid_objects"])
        return self.head.compute_loss(output["objbank_aux"]["f4"], target_masks, **kwargs)

    def loss(self, output, target_masks, **kwargs):
        return self.compute_loss(output, target_masks, **kwargs)[0]

    restore = uninstall = ExitStack.close


def install_f4_smallobj_writer_aux(model, *, weight=0.04, min_area_frac=1e-4,
                                   max_weight_ratio=10.0, allow_live_repo=True):
    """Attach a train-only decoder hook. No per-forward state is retained."""
    _verify(allow_live_repo)
    from second_opt.vos.models import CorrHyena4DV3
    if not isinstance(model, CorrHyena4DV3):
        raise TypeError("install on the raw CorrHyena4DV3 before DDP")
    dec = model.decoder
    if hasattr(dec, "f4_writer_aux"):
        raise RuntimeError("F4 writer already installed")
    ref = next(dec.parameters())
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(6060)
        head = Stride4SmallObjWriterAuxHead(max(64, dec.dec_dim // 2), weight=weight,
                                           min_area_frac=min_area_frac, max_weight_ratio=max_weight_ratio)
    return _Lease(model, head.to(device=ref.device, dtype=ref.dtype))


def export_bank_free_state_dict(model_or_state, *, allow_live_repo=True):
    """Accept a raw model, state mapping, or native checkpoint including EMA."""
    state = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
    return g57.strip_objbank_state_dict(state, pin=_COMMIT, allow_live_repo=allow_live_repo)


_ORDERS = {"forward": ("writer_aux_only", "g60"), "reverse": ("g60", "writer_aux_only")}
_GUARD = g57._GUARD
_PINS = dict(g57="913591bea927c25ec766c1eec5edb4f7b6b59f7db3feb0325dc54663273dfbea",
             harness="723c3b1932fd849d4b36fe48043794bc88cb8a729581c3ee39494e63c43b9004",
             evaluator="3b29108538a62167d9f5f5bfc3d186bb5e63d18a0565c00d40bf1a882a840703")


def _paths():
    paths = g57._paths()
    paths.update(module=_MODULE, tests=_TESTS, g57=g57._MODULE,
                 regional_compile=_SRC / "second_opt/vos/regional_compile.py",
                 student_builder=_REPO / "gb300_speedup_lab/alf_128m/alf_module.py",
                 qm=_MODULE.with_name("alf_and_query_mask_dropin.py"))
    return paths


def files_sha256():
    _verify()
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in _paths().items()}


def _sources():
    hashes = files_sha256()
    if g57._source() != _SRC or _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("expected live PR-2H and tests newer than module")
    for key, digest in {**_PINS, **g57._LAB_SHA}.items():
        if hashes[key] != digest:
            raise RuntimeError(f"unexpected SHA-256 for {key}")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_REPO):
        raise RuntimeError("tracked files changed")
    for root in (_REPO, _SRC.parent, _WORK):
        found = next(root.rglob("*.pyc"), None)
        if found is not None:
            raise RuntimeError(f"bytecode found at {found}")
    return hashes


def _worker(variant):
    """Extend the G57 v2 training replay at model construction and loss reduction."""
    from torch._dynamo.utils import counters, graph_break_reasons
    hashes = _sources()
    g51 = g57._providers()[0]
    gpu = g51.g42._gpu()
    original_harness, original_step = g51._harness, g57._make_step
    enabled = variant == "g60"
    extra_losses = []
    writer = None
    token_shape = None
    causal_temporal = None

    def harness(*args, **kwargs):
        h = original_harness(*args, **kwargs)
        build = h.build

        def build_with_writer(cfg, device):
            nonlocal writer, causal_temporal
            model, partition = build(cfg, device)
            causal_temporal = model.config.causal_temporal
            if enabled:
                writer = stack.enter_context(install_f4_smallobj_writer_aux(model))
                partition = g51.g46.models.partition_vos_model(model)
                graft = {id(p) for p in partition.graft_tensors}
                if not all(id(p) in graft for p in writer.head.parameters()):
                    raise RuntimeError("G60 parameters missing from optimizer partition")
                initial.append(writer.head.writer_proj.weight.detach().clone())
            return model, partition
        h.build = build_with_writer
        return h

    def step(h, probe, model, opt, crit, cfg, device):
        def combined(fn, aux, **inputs):
            def objective(features, **kw):
                nonlocal token_shape
                base, metrics = fn(features, **kw)
                if enabled:
                    token_shape = list(features["f4"]["writer_tok"].shape)
                    extra = writer.head.loss(features["f4"], kw["target_masks"],
                                             valid_frame_mask=kw["valid_frame_mask"])
                    extra_losses.append(extra.detach())
                    # G57 multiplies the result by the native writer coefficient
                    # before GA scaling. Preserve its .10 and the independent .04.
                    base = base + extra / float(cfg["objbank_writer_aux_weight"])
                return base, metrics
            return probe(objective, aux, **inputs)
        return original_step(h, combined, model, opt, crit, cfg, device)

    initial = []
    counters.clear()
    graph_break_reasons.clear()
    with (ExitStack() as stack, patch.object(g57, "_WORK", _WORK),
          patch.object(g51, "_harness", harness), patch.object(g57, "_make_step", step)):
        row = g57._training("train_t16", "writer_aux_only", True)
        row.update(variant=variant, gpu=gpu, source_digest=g51._digest(hashes), causal_temporal=causal_temporal,
                   warmup=4, iters=4, g60_weight=.04 if enabled else 0., token_shape=token_shape,
                   graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
                   unique_graphs=counters["stats"]["unique_graphs"],
                   peak_alloc_bytes=round(row["peak_alloc_GiB"] * 2**30))
        if enabled:
            p = writer.head.writer_proj.weight
            row.update(f4_grad_norm=p.grad.norm().item(), f4_step_delta=(p.detach()-initial[0]).abs().max().item(),
                       f4_losses=torch.stack(extra_losses).tolist())
    if _sources() != hashes:
        raise RuntimeError("inputs changed during replay")
    print("G60_RESULT", json.dumps(row, allow_nan=False), flush=True)


def _run(label, args, *, gpu):
    log = _WORK / (label + ".log")
    print(f"Running {label}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run([sys.executable, "-B", *args], cwd=_REPO, stdout=stream,
                                stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="1" if gpu else ""))
    raw = log.read_text()
    if result.returncode:
        raise RuntimeError(f"{label} failed, see {log}\n{raw[-4500:]}")
    return raw


def _pytest(gpu):
    label = "gpu1" if gpu else "cpu"
    hashes = _sources()
    output = _run(label, ["-m", "pytest", "-p", "no:cacheprovider", "-q", "-s", "--tb=short", str(_TESTS)], gpu=gpu)
    checks = {}
    for line in output.splitlines():
        if "G60_CHECK " in line:
            checks.update(json.loads(line.split("G60_CHECK ", 1)[1]))
    result, = re.findall(r"^([1-9]\d* passed)(?:, \d+ warnings?)? in ", output, re.M)
    if _sources() != hashes:
        raise RuntimeError("test inputs changed")
    print(label, result, flush=True)
    return dict(result=result, checks=checks, source_digest=g57._providers()[0]._digest(hashes))


def _summary(report):
    def compare(base, augmented):
        a, b = (statistics.mean(t for row in group for t in row["step_ms"]) for group in (base, augmented))
        va, vb = (statistics.mean(row["peak_alloc_bytes"] for row in group) for group in (base, augmented))
        return dict(baseline_ms=a, g60_ms=b, overhead_ms=b-a, overhead_pct=100*(b/a-1),
                    baseline_peak_bytes=va, g60_peak_bytes=vb, overhead_bytes=vb-va,
                    overhead_MiB=(vb-va)/2**20, vram_overhead_pct=100*(vb/va-1))
    base, augmented = [], []
    summary = {}
    for direction in _ORDERS:
        pair = report[direction]
        base.append(pair["writer_aux_only"])
        augmented.append(pair["g60"])
        summary[direction] = compare(base[-1:], augmented[-1:])
    summary["pooled"] = compare(base, augmented)
    return summary


def _causality(report):
    checks = [report[device]["checks"] for device in ("cpu", "gpu1")]
    return dict(
        scope="Zero future gradients under prefix supervision apply to the causal 128M model and the "
              "isolated G60 head. The 400M training benchmark is non-causal (causal_temporal=False).",
        causal_128m_future_grad=max(c["student"]["future_grad_max_abs"] for c in checks),
        isolated_g60_head_future_grad=max(c["isolated_g60_head"]["future_grad_max_abs"] for c in checks),
    )


def _validate(report):
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    hashes = _sources()
    digest = g57._providers()[0]._digest(hashes)
    assert report["files_sha256"] == hashes
    assert (report["version"], report["wave"], report["stale_sections"]) == (_VERSION, _WAVE, [])
    assert report["source"] == str(_SRC) and report["source_revision"] == _COMMIT and report["allow_live_repo"] is True
    assert [report[k] for k in ("hw", "frames", "mbs", "ga", "warmup", "iters")] == [1024, 16, 2, 2, 4, 4]
    assert report["gpu_guard"] == _GUARD and report["gpu_index"] == 1 and "GB300" in report["gpu"]
    assert report["cpu"]["result"] == report["gpu1"]["result"] and re.fullmatch(r"[1-9]\d* passed", report["cpu"]["result"])
    for device in ("cpu", "gpu1"):
        section = report[device]
        assert section["source_digest"] == digest
        checks = section["checks"]
        prompt = checks["large_prompt"]
        assert prompt["live_prompt_valid"] is False and 0 <= prompt["bias_grad_max_abs"] < 1e-3
        for tag in ("compile", "installed"):
            audit = checks[tag]
            assert audit["graphs"] == 1 and audit["graph_breaks"] == audit["scalar_syncs"] == 0 and audit["ops"] > 0
        assert checks["compile"]["fullgraph"] and checks["compile"]["backend"] == ("inductor" if device == "gpu1" else "aot_eager")
        assert checks["ddp"] == dict(backend="gloo", world_size=2, start_method="spawn", static_graph=True,
                                      steps=4, empty_rank=1, all_empty_step=2)
        assert 1 < checks["weighting"]["gradient_ratio"] <= 10 and math.isclose(checks["weighting"]["weight_ratio"], 10, rel_tol=1e-6)
        s = checks["student"]
        assert s["causal_temporal"] is True
        assert s["parameters"] == 128840476 and 0 < s["prefix_grad_max_abs"] < math.inf
        assert s["future_frame_max_abs"] == s["future_grad_max_abs"] == s["export_bitwise_max_abs"] == s["extra_tensors"] == 0
        head = checks["isolated_g60_head"]
        assert head["future_grad_max_abs"] == 0. and 0 < head["prefix_grad_max_abs"] < math.inf
        export = checks["export"]
        heads = ("mask_logits", "occ_logits", "pred_iou", "pre_occ_logits", "pass1_mask_logits_s4", "unc_logits")
        assert export["bitwise_max_abs"] == dict.fromkeys(heads, 0.)
        assert export["bare_ops"] == export["exported_ops"] > 0 and export["stripped_tensors"] > 2
        assert export["extra_tensors"] == export["overhead_ms"] == export["extra_ops"] == 0
        train = checks["mini_train"]
        assert train["features"] == ([16, 128, 256, 256] if device == "gpu1" else [4, 128, 16, 16])
        assert train["weight"] == .04 and train["steps"] == 20 and 0 < train["max_area_frac"] < .005
        losses = train["losses"]
        assert len(losses) == 21 and all(math.isfinite(a) and a > b > 0 for a, b in zip(losses, losses[1:]))
        for mode in ("pos_bank", "pos_drm_presence"):
            for tta in ("none", "hflip"):
                views = ["512"] if tta == "none" else ["512", "512_hflip"]
                for n in (1, 8, 15):
                    assert checks[f"i12_{mode}_{tta}_{n}"] == dict(
                        updates=6*len(views), window=16, n_new=n, mode=mode, tta=tta,
                        suffix_max_abs=0., state_max_abs=0., poisoned_prefix=True, empty_suffix=True, view_keys=views)
    causality = report["causality"]
    assert causality == _causality(report)
    assert causality["causal_128m_future_grad"] == causality["isolated_g60_head_future_grad"] == 0.
    for direction, order in _ORDERS.items():
        pair = report[direction]
        assert list(pair) == list(order)
        for name, row in pair.items():
            enabled = name == "g60"
            assert row["causal_temporal"] is False
            assert row["source_digest"] == digest and row["variant"] == name and row["gpu"] == report["gpu"]
            assert row["mode"] == "writer_aux_only" and row["writer_aux_weight"] == .1 and row["writer_aux_calls"] == 16
            assert row["g57"]["active"] and row["g57"]["version"] == "v2" and row["g51"]["active"]
            assert row["seed"] == 1414 and row["state_updates"] == row["graph_breaks"] == 0
            assert row["unique_graphs"] > 0 and row["probed_aux_ops"] > 0
            assert row["aux_item_syncs"] == row["aux_dynamic_reads"] == row["bank_item_syncs"] == row["bank_dynamic_reads"] == 0
            assert [row[k] for k in ("hw", "frames", "mbs", "ga", "warmup", "iters")] == [1024, 16, 2, 2, 4, 4]
            assert row["token_shape"] == ([2, 1, 16, 256, 256, 9] if enabled else None)
            assert row["g60_weight"] == (.04 if enabled else 0.)
            assert row["peak_alloc_bytes"] == row["peak_alloc_GiB"] * 2**30 > 0
            times = row["step_ms"]
            assert len(times) == 4 and statistics.mean(times) == row["ms_per_step"]
            assert statistics.median(times) == row["median_ms_per_step"]
            assert len(row["warmup_and_measured_losses"]) == 8 and len(row.get("f4_losses", [])) == 16*enabled
            values = [*times, row["writer_grad_norm"], *row["warmup_and_measured_losses"]]
            if enabled:
                values.extend([row["f4_grad_norm"], row["f4_step_delta"], *row["f4_losses"]])
            assert all(0 < v < math.inf for v in values)
        base, aug = pair["writer_aux_only"], pair["g60"]
        assert aug["parameters"] - base["parameters"] == 129*9
        assert aug["graft_tensors"] - base["graft_tensors"] == 2
    assert report["summary"] == _summary(report)


def _bench():
    hashes = _sources()
    g51 = g57._providers()[0]
    gpu = g51.g42._gpu()
    stage_cpu = _WORK / "cpu.json"
    cpu = json.loads(stage_cpu.read_text()) if stage_cpu.exists() else {}
    if cpu.get("source_digest") != g51._digest(hashes):
        cpu = _pytest(False)
    report = dict(wave=_WAVE, version=_VERSION, stale_sections=[], files_sha256=hashes,
                  source=str(_SRC), source_revision=_COMMIT, allow_live_repo=True,
                  gpu=gpu, gpu_index=1, gpu_guard=_GUARD, torch=torch.__version__,
                  hw=1024, frames=16, mbs=2, ga=2, warmup=4, iters=4,
                  workload="Fresh 400M-active PR-2H, G57 v2 train_t16, BF16 autocast, FP8 SDPA, synthetic resident clips",
                  measurement="Synchronized optimizer steps, mean of 8 samples per arm. VRAM is mean post-warmup peak allocated.",
                  cpu=cpu, gpu1=_pytest(True))
    report["causality"] = _causality(report)
    for direction, variants in _ORDERS.items():
        rows = report[direction] = {}
        for variant in variants:
            raw = _run(direction + "_" + variant, [str(_MODULE), "--worker", variant], gpu=True)
            line, = [line for line in raw.splitlines() if line.startswith("G60_RESULT ")]
            row = rows[variant] = json.loads(line.removeprefix("G60_RESULT "))
            if row["source_digest"] != g51._digest(hashes):
                raise RuntimeError("benchmark inputs changed")
            print(variant, row["ms_per_step"], "ms", row["peak_alloc_GiB"], "GiB", flush=True)
    report["summary"] = _summary(report)
    _validate(report)
    stage = _WORK / (_OUTPUT.name + ".stage")
    stage.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    stage.replace(_OUTPUT)
    print(json.dumps(report["summary"], indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--cpu", action="store_true")
    modes.add_argument("--bench", action="store_true")
    modes.add_argument("--validate", action="store_true")
    modes.add_argument("--worker", choices=_ORDERS["forward"], help=argparse.SUPPRESS)
    ap.add_argument("--warmup", type=int, choices=(4,), default=4)
    ap.add_argument("--iters", type=int, choices=(4,), default=4)
    args = ap.parse_args()
    if args.worker:
        _worker(args.worker)
    elif args.cpu:
        (_WORK / "cpu.json").write_text(json.dumps(_pytest(False), allow_nan=False))
    elif args.bench:
        _bench()
    else:
        _validate(json.loads(_OUTPUT.read_text()))
        if _TESTS.stat().st_mtime_ns >= _OUTPUT.stat().st_mtime_ns:
            raise RuntimeError("stale report")
        print(f"G60 {_VERSION} validated")


if __name__ == "__main__":
    main()
