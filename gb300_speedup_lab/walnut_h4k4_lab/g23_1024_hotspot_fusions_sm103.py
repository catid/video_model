#!/usr/bin/env python3
"""Task G23-B: 1024^2 operator breakdown of the real 400M H4-K4 training step + measured-hotspot fusions (sm_103a).

Part 1 (this file, `Trainer23` + `BucketTimer`): the Walnut `A6_1024` training step -- real `CorrHyena4DV3` H4-K4
(`HHAAHHAA`, 1024^2, T=16), `walnut_fast_stack_v1` (rung g14), dense-trunk stack in the requested precision
(`bf16_fp8sdpa` = Pure-BF16 + FP8-SDPA: no MXFP8 / NVFP4 linears), G1 Hyena fusions, regional compile, Walnut GMoE
semantics (`Patch-GMoE-StabV2` router settings), ZeRO-1 `hyb_norokls_normuon_v3` on ws=1, `VOSLossQ4Gen20D`,
FusedGPUZClip + the C++ bf16 ZClip comm hook, ShardedPowerModelEMA -- in train_vos's per-step order (micro-batches
under `no_sync` except the last; `static_graph` only when grad_accum == 1, exactly like train_vos).

Bucket attribution (Walnut's 5 buckets + sub-buckets), measured INSIDE the production step with CUDA events:
  * forward: start / end events around every bucket call.  Regionally compiled modules (`stem`, `patch_embed`,
    `corr_enc`, `mid_corr_block`, `decoder`) are timed through a thin uncompiled wrapper (a hook inside a fullgraph
    region would break the graph); `blocks[i].mixer` / `.mlp` (never compiled) use forward hooks.
  * backward: PARTITIONED by `_BwdMark` identity nodes on every bucket's grad-requiring inputs (a marker fires when that
    bucket's own input-grad contribution is complete); the stream interval since the previous marker is the bucket's
    backward, the tail after the last marker is `stem_tail` (partition covers the backward exactly once).
Kernel-level attribution inside compiled regions comes from `torch.profiler` (CUDA kernel / aten-op tables).

Part 2 -- measured finding + fix (`install_g23b`): at 1024^2 the trunk attention lengths (L_q = 8 + T*64^2, AsymKV
L_kv = 8 + 64^2 + (T-1)*32^2) are NOT in `attention_3d.STATIC_FP8_SDPA_TRAIN_LS` / `fa3d_fused_fp8_sdpa.S15_STATIC_TRAIN_LS`
(512^2 / 640^2 only) and train_vos never passes `static_train_ls`, so Walnut's "FP8-SDPA" silently runs BF16 cuDNN
SDPA at 1024^2 (the attention mixer is the #1 bucket, ~1/3 of the step).  `install_g23b` admits those lengths (S15 +
native, q and kv sets) -- a dispatch fix, not a new kernel; FP8-vs-BF16 error at 1024^2 is at/below the production
512^2 FP8 path.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO), str(_REPO / "b300_400m_scratch" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OWN_FILES = ("g23_1024_hotspot_fusions_sm103.py", "tests/test_g23_1024_hotspot_fusions_sm103.py")


def files_sha256() -> dict[str, str]:
    return {f: hashlib.sha256((_HERE / f).read_bytes()).hexdigest() for f in OWN_FILES if (_HERE / f).exists()}


# =============================================================================
# 1. Bucket timer
# =============================================================================


class _BwdMark(torch.autograd.Function):
    """Identity on the bucket's inputs; its backward runs when the bucket's OWN input-grad contributions are complete
    (before they are accumulated with other consumers' grads -- e.g. a trunk tap also feeding the next block)."""

    @staticmethod
    def forward(ctx: Any, cb: Any, *xs: torch.Tensor) -> Any:
        ctx.cb = cb
        out = tuple(x.view_as(x) for x in xs)
        return out if len(out) > 1 else out[0]

    @staticmethod
    def backward(ctx: Any, *gs: Any) -> Any:
        ctx.cb()
        return (None,) + tuple(gs)


class BucketTimer:
    """CUDA-event forward / backward time per bucket within a real step (events resolved after a sync).

    Backward is PARTITIONED: every bucket call routes its grad-requiring inputs through `_BwdMark` (identity), whose
    backward fires when the bucket's own input-grad contributions are complete; the stream interval between the
    previous marker (or the micro-batch backward start) and that marker is attributed to the bucket.  Backward runs in reverse forward order
    on one stream, so the partition covers the whole backward exactly once; the tail after the last marker (stem,
    whose input -- raw frames -- needs no grad, plus anything after) is reported as `stem_tail`."""

    def __init__(self) -> None:
        self.enabled = False
        self.fwd: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = defaultdict(list)
        self.marks: list[tuple[str, torch.cuda.Event]] = []
        self.segments: list[list[tuple[str, torch.cuda.Event]]] = []
        self.handles: list[Any] = []                     # module hooks (persistent)

    @staticmethod
    def _ev() -> torch.cuda.Event:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    @staticmethod
    def _tensors(x: Any) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []

        def walk(v: Any, d: int = 0) -> None:
            if d > 4:
                return
            if torch.is_tensor(v):
                out.append(v)
            elif isinstance(v, (list, tuple)):
                for u in v:
                    walk(u, d + 1)
            elif isinstance(v, dict):
                for u in v.values():
                    walk(u, d + 1)

        walk(x)
        return out

    def mark_fwd_start(self, name: str) -> torch.cuda.Event | None:
        return self._ev() if self.enabled else None

    def mark_fwd_end(self, name: str, start: torch.cuda.Event | None, inputs: Any, outputs: Any) -> None:
        if not self.enabled or start is None:
            return
        self.fwd[name].append((start, self._ev()))

    def mark_inputs(self, name: str, args: Any, kwargs: Any) -> tuple[Any, Any]:
        """Route the (top-level / list) grad-requiring tensor inputs through `_BwdMark`; returns new (args, kwargs)."""
        if not self.enabled or not torch.is_grad_enabled():
            return args, kwargs
        slots: list[tuple[Any, ...]] = []

        def collect(v: Any, path: tuple[Any, ...]) -> None:
            if torch.is_tensor(v) and v.requires_grad and v.is_floating_point():
                slots.append(path)
            elif isinstance(v, (list, tuple)) and len(path) < 3:
                for i, u in enumerate(v):
                    collect(u, path + (i,))

        for i, v in enumerate(args):
            collect(v, ("a", i))
        for k, v in kwargs.items():
            collect(v, ("k", k))
        if not slots:
            return args, kwargs

        def get(path: tuple[Any, ...]) -> Any:
            v = args[path[1]] if path[0] == "a" else kwargs[path[1]]
            for i in path[2:]:
                v = v[i]
            return v

        def cb(name: str = name) -> None:
            self.marks.append((name, self._ev()))

        new = _BwdMark.apply(cb, *[get(p) for p in slots])
        new = new if isinstance(new, tuple) else (new,)
        a2, k2 = list(args), dict(kwargs)

        def put(path: tuple[Any, ...], val: Any) -> None:
            if path[0] == "a":
                if len(path) == 2:
                    a2[path[1]] = val
                    return
                root = a2[path[1]] = list(a2[path[1]]) if isinstance(a2[path[1]], (list, tuple)) else a2[path[1]]
            else:
                if len(path) == 2:
                    k2[path[1]] = val
                    return
                root = k2[path[1]] = list(k2[path[1]]) if isinstance(k2[path[1]], (list, tuple)) else k2[path[1]]
            for i in path[2:-1]:
                root[i] = list(root[i])
                root = root[i]
            root[path[-1]] = val

        for pth, val in zip(slots, new):
            put(pth, val)
        return tuple(a2), k2

    def remove_hooks(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []

    def hook_module(self, name: str, mod: nn.Module) -> None:
        state: dict[str, Any] = {}

        def pre(_m: nn.Module, args: Any, kwargs: Any) -> Any:
            state["s"] = self.mark_fwd_start(name)
            state["in"] = None
            if self.enabled:
                return self.mark_inputs(name, args, kwargs)
            return None

        def post(_m: nn.Module, args: Any, kwargs: Any, out: Any) -> None:
            self.mark_fwd_end(name, state.pop("s", None), state.pop("in", None), out)

        self.handles.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
        self.handles.append(mod.register_forward_hook(post, with_kwargs=True))

    def bwd_begin(self) -> None:
        if self.enabled:
            self.marks = [("__begin__", self._ev())]

    def bwd_end(self, end: torch.cuda.Event) -> None:
        """Partition this micro-batch's backward between the markers (resolved later)."""
        if not self.enabled:
            return
        self.marks.append(("stem_tail", end))
        self.segments.append(list(self.marks))
        self.marks = []

    def reset(self) -> None:
        self.fwd.clear()
        self.marks = []
        self.segments = []

    def result(self) -> dict[str, dict[str, float]]:
        torch.cuda.synchronize()
        bwd: dict[str, float] = defaultdict(float)
        for seg in self.segments:
            for (_n0, e0), (n1, e1) in zip(seg[:-1], seg[1:]):
                bwd[n1] += e0.elapsed_time(e1)
        names = sorted(set(self.fwd) | set(bwd))
        return {n: {"fwd_ms": round(sum(a.elapsed_time(b) for a, b in self.fwd.get(n, [])), 3),
                    "bwd_ms": round(bwd.get(n, 0.0), 3), "calls": len(self.fwd.get(n, []))} for n in names}


class _TimedRegion(nn.Module):
    """Uncompiled wrapper around a regionally compiled module (the inner module keeps its in-place compile)."""

    def __init__(self, name: str, inner: nn.Module, timer: BucketTimer) -> None:
        super().__init__()
        self.inner = inner
        self._g23_name = name
        self._g23_timer = timer

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        t = self._g23_timer
        s = t.mark_fwd_start(self._g23_name)
        args, kwargs = t.mark_inputs(self._g23_name, args, kwargs)
        out = self.inner(*args, **kwargs)
        t.mark_fwd_end(self._g23_name, s, (args, kwargs), out)
        return out

    def __getattr__(self, item: str) -> Any:
        try:
            return super().__getattr__(item)
        except AttributeError:
            return getattr(self._modules["inner"], item)


BLOCK_TIMED_ATTRS = ("anchor_cv_in", "adj_corr_in", "corr_to_trunk", "norm_f")


def install_bucket_timers(model: nn.Module, timer: BucketTimer, regions: Sequence[str]) -> None:
    """Attach the bucket timer (wrap `regions` in `_TimedRegion`, hook blocks' mixer / mlp / norms + corr seams).
    Temporary by design: hooks de-fuse cross-module fast paths and the wrappers rename state_dict keys, so callers
    must `remove_bucket_timers` right after the timed step (Trainer23.step does)."""
    for attr in regions:
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module) and not isinstance(mod, _TimedRegion):
            setattr(model, attr, _TimedRegion(attr, mod, timer))
    for i, b in enumerate(getattr(model, "blocks", ())):
        kind = type(b.mixer).__name__
        timer.hook_module(f"blk{i}.mixer.{'hyena' if 'Hyena' in kind else 'attn'}", b.mixer)
        timer.hook_module(f"blk{i}.mlp.{'gmoe' if 'MoE' in type(b.mlp).__name__ else 'dense'}", b.mlp)
        timer.hook_module(f"blk{i}.norms", b.norm1)
        timer.hook_module(f"blk{i}.norms", b.norm2)
    for attr in BLOCK_TIMED_ATTRS:
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module):
            timer.hook_module(attr, mod)


def remove_bucket_timers(model: nn.Module, timer: BucketTimer, regions: Sequence[str]) -> None:
    """Undo `install_bucket_timers`: unwrap `_TimedRegion`s (canonical state_dict keys) and remove every timer hook."""
    for attr in regions:
        mod = getattr(model, attr, None)
        if isinstance(mod, _TimedRegion):
            setattr(model, attr, mod._modules["inner"])
    timer.remove_hooks()


# =============================================================================
# 2. Trainer
# =============================================================================


PRECISIONS = ("bf16_fp8sdpa", "mxfp8_fp8sdpa", "mxfp8_nvfp4mlp_fp8sdpa")


@dataclasses.dataclass
class G23Cfg:
    img: int = 1024
    T: int = 16
    mbs: int = 2
    ga: int = 2
    precision: str = "bf16_fp8sdpa"          # bf16_fp8sdpa | mxfp8_fp8sdpa | mxfp8_nvfp4mlp_fp8sdpa (G23-A arms)
    compile_regions: bool = True
    fast_stack_rung: str = "g14"
    ema: bool = True
    seed: int = 0


def make_batch(B: int, T: int, S: int, dev: torch.device, seed: int) -> dict[str, Any]:
    g = torch.Generator(device=dev).manual_seed(int(seed))
    return {"frames": torch.randn(B, T, 3, S, S, device=dev, dtype=torch.bfloat16, generator=g),
            "prompt": (torch.rand(B, 1, S, S, device=dev, generator=g) > 0.7).float(),
            "targets": (torch.rand(B, T, 1, S, S, device=dev, generator=g) > 0.7).float(),
            "valid_frame_mask": torch.ones(B, T, device=dev)}


def _init_dist_single(dev: torch.device) -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + (os.getpid() % 2000)))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    dist.init_process_group("nccl", rank=0, world_size=1, device_id=dev)


class Trainer23:
    """Single-GPU (ws=1 DDP) Walnut A6_1024 step with bucket timing."""

    COMPILED_REGIONS = ("stem", "patch_embed", "corr_enc", "mid_corr_block", "decoder")

    def __init__(self, cfg: G23Cfg, dev: torch.device, *, timer: BucketTimer | None = None,
                 pre_ddp_hook: Callable[[nn.Module], Any] | None = None) -> None:
        import torch.distributed as dist

        from gb300_speedup_lab.walnut_h4k4_lab import g13_walnut_fast_stack_v1 as fs
        from gb300_speedup_lab.walnut_h4k4_lab import hyena_a_to_h_and_seam_fusions as g1
        from gb300_speedup_lab.walnut_h4k4_lab import test_g13_walnut_fast_stack_v1 as T13
        from gb300_speedup_lab.walnut_h4k4_lab.g21_phase6_4stack_composition_verify import build_zero1_optimizer
        from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import (
            H4K4DenseTrunkStackConfig,
            WalnutH4K4Config,
            apply_walnut_h4k4_dense_trunk_stack,
            build_walnut_h4k4_model,
        )
        from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import VOSLossQ4Gen20D
        from second_opt.vos import ema_clip as ec
        from second_opt.vos import train_vos as tv
        from second_opt.vos.gmoe import alloc_gmoe_packed_counts, collect_gmoe_layers
        from second_opt.vos.gmoe import layers as _gl
        from second_opt.vos.train_vos import _attach_gmoe_buffer_shadow

        self.cfg, self.dev = cfg, dev
        if cfg.precision not in PRECISIONS:
            raise ValueError(f"precision={cfg.precision!r} not in {PRECISIONS}")
        self.timer = timer or BucketTimer()
        _init_dist_single(dev)
        T13._install_walnut_gmoe_semantics()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(cfg.seed)
        self.model = build_walnut_h4k4_model(WalnutH4K4Config(img_size=cfg.img, t_len=cfg.T), device=dev,
                                             extra_kwargs={"layer_pattern": tuple("HHAAHHAA"), "fov_norm_rope": True})
        for m in self.model.modules():                      # Patch-GMoE-StabV2 router semantics (as G21)
            if isinstance(m, _gl.VideoGroupedMoE):
                m.per_group_norm, m.router_logit_scale, m.router_logit_softcap, m.strict_fp32_router = True, 1.0, 3.5, False
            if isinstance(m, _gl.RoutedExperts):
                m.use_gluon_fc2_combine_tma = True
        self.opt, self.sharding = build_zero1_optimizer(self.model, 0, 1)
        from gb300_speedup_lab.alf_128m.train_alf_128m import build_walnut_vos_criterion

        crit_raw = build_walnut_vos_criterion(dev)
        mx = cfg.precision.startswith("mxfp8")
        nv = "nvfp4mlp" in cfg.precision                    # G23-A arms (`mxfp8_fp8sdpa`, `mxfp8_nvfp4mlp_fp8sdpa`)
        apply_walnut_h4k4_dense_trunk_stack(
            self.model, H4K4DenseTrunkStackConfig(enable_mxfp8_trunk=mx, enable_nvfp4_mlp_dense=nv, enable_nvfp4_qkv=False,
                                                  enable_fa3d_fp8_sdpa=True, enable_regional_compile=False),
            criterion=None, optimizer=self.opt, zclip=None)
        g1.patch_walnut_h4k4_g1_fusions(self.model, enable_a_to_h_defer_out=True, save_qkv_spatial=True,
                                        enable_seam2_nvfp4_rht=nv)
        self.crit = VOSLossQ4Gen20D(crit_raw, device="cuda", empty_softcap_tau=3.5, occ_focal_gamma_neg=0.5,
                                    occ_mode="ia_bce", boundary_tversky_alpha=0.5, boundary_tversky_beta=0.5,
                                    tversky_gamma=1.33, lovasz_error_ordered=False)
        self.gmoe = collect_gmoe_layers(self.model)
        self.h = fs.apply_walnut_fast_stack_v1(self.model, self.opt, config=fs.WalnutFastStackV1Config.up_to_rung(cfg.fast_stack_rung))
        if pre_ddp_hook is not None:                        # G23-B fusions install here (before compile / DDP)
            self.patch_report = pre_ddp_hook(self.model)
        if cfg.compile_regions:
            from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

            apply_regional_compile(self.model, None, mode="default", dynamic=False, fullgraph=True,
                                   compile_gdn2_prologue=True, patch_1x1_channels_last=False)
        for p in self.model.parameters():
            dist.broadcast(p.data, 0)
        self.static_graph = int(cfg.ga) == 1                 # train_vos: no_sync (ga > 1) disables static_graph
        self.ddp = nn.parallel.DistributedDataParallel(self.model, device_ids=[dev.index], static_graph=self.static_graph,
                                                       broadcast_buffers=False)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in self.params)
        self.zc = ec.FusedGPUZClip(dev, zmax=2.5, max_norm=1.0, apply_scale=False, guard_nonfinite=True)
        if not ec.attach_clip_scale_to_optimizer(self.opt, self.zc):
            raise RuntimeError("attach_clip_scale_to_optimizer failed")
        self.hook_state = tv.register_bf16_zclip_comm_hook(self.ddp, expected_trainable_numel=n_train, prefer_cpp=True)
        self.hook_state.zclip = self.zc
        self.ema = ec.ShardedPowerModelEMA(self.model, [0.05, 0.10], update_every=1, sharding=self.sharding, shard_ema=True,
                                           swa_tail_fracs=[0.05, 0.10, 0.15], swa_update_every=1) if cfg.ema else None
        self.buf_shadow = _attach_gmoe_buffer_shadow(self.ema, self.gmoe) if self.ema is not None else None
        tmpl = alloc_gmoe_packed_counts(self.gmoe, device=dev)
        self.gmoe_counts = torch.zeros(tuple(tmpl.shape), device=dev, dtype=torch.int64)
        self.gmoe_bias_rate = float(getattr(self.gmoe[0], "bias_rate", 0.01)) if self.gmoe else 0.0
        self.step_i = 0

    def _install_timers(self) -> None:
        install_bucket_timers(self.model, self.timer, self.COMPILED_REGIONS)

    def _remove_timers(self) -> None:
        remove_bucket_timers(self.model, self.timer, self.COMPILED_REGIONS)

    def step(self, seed: int, *, timed: bool = False) -> dict[str, Any]:
        """One optimizer step.  Timer hooks / `_TimedRegion` wrappers exist ONLY during a `timed=True` step (module hooks
        make the cross-module fusions -- G1 `save_qkv_spatial`, Wave-13 add+RMSNorm+MLP, phase2_merge+norm2 -- bail
        out), so every untimed / A-B step runs the unmodified production stack."""
        if not timed:
            return self._step(seed, timed=False)
        self._install_timers()
        try:
            return self._step(seed, timed=True)
        finally:
            self._remove_timers()

    def _step(self, seed: int, *, timed: bool = False) -> dict[str, Any]:
        from second_opt.vos.gmoe import (
            accumulate_gmoe_packed_counts,
            gmoe_aux_z_loss_scope,
            update_route_biases,
            zero_gmoe_step_counts,
        )

        cfg, dev = self.cfg, self.dev
        self.timer.enabled = timed
        if timed:
            self.timer.reset()
        ev = {k: torch.cuda.Event(enable_timing=True) for k in ("s", "o0", "o1", "e")}
        fw, bw = [], []
        batches = [make_batch(cfg.mbs, cfg.T, cfg.img, dev, seed * 97 + k) for k in range(cfg.ga)]
        ev["s"].record()
        self.opt.zero_grad(set_to_none=True)
        self.hook_state.reset_step()
        zero_gmoe_step_counts(self.gmoe, self.gmoe_counts)
        losses = []
        for k, b in enumerate(batches):
            ctx = self.ddp.no_sync() if k < cfg.ga - 1 else contextlib.nullcontext()
            with ctx:
                f0, f1, b1 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                f0.record()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), gmoe_aux_z_loss_scope() as aux_acc:
                    out = self.ddp(b["frames"], b["prompt"], return_aux=True)
                    ls = self.timer.mark_fwd_start("loss")
                    lk = {k: out.get(k) for k in ("occ_logits", "aux_mask_logits", "pass1_mask_logits_s4", "unc_logits")}
                    (ml,), lk = self.timer.mark_inputs("loss", (out["mask_logits"],), lk)
                    lv, _ = self.crit(ml, b["targets"], occ_logits=lk["occ_logits"],
                                      valid_frame_mask=b["valid_frame_mask"], aux_mask_logits=lk["aux_mask_logits"],
                                      corr_aux_dict=out.get("corr_aux"), pass1_mask_logits_s4=lk["pass1_mask_logits_s4"],
                                      unc_logits=lk["unc_logits"], unc_weight=0.15, pass1_aux_weight=0.25,
                                      return_metrics=False)
                    self.timer.mark_fwd_end("loss", ls, [out["mask_logits"], out.get("occ_logits"), out.get("pass1_mask_logits_s4"),
                                                          out.get("unc_logits"), out.get("aux_mask_logits")], lv)
                    loss = lv + aux_acc.value(device=dev) / float(max(1, aux_acc.count))
                accumulate_gmoe_packed_counts(self.gmoe, self.gmoe_counts)
                f1.record()
                self.timer.bwd_begin()
                (loss / float(cfg.ga)).backward()
                b1.record()
                self.timer.bwd_end(b1)
                fw.append((f0, f1))
                bw.append((f1, b1))
                losses.append(loss.detach())
        ev["o0"].record()
        self.zc.clip(self.params, hook_state=self.hook_state)
        self.opt.step()
        update_route_biases(self.gmoe, self.gmoe_counts, bias_rate=self.gmoe_bias_rate, freeze=False)
        if self.ema is not None:
            self.ema.update(self.step_i + 1, progress=0.0)
            if self.buf_shadow is not None:
                self.buf_shadow.sync_step(self.step_i + 1)
        ev["o1"].record()
        ev["e"].record()
        torch.cuda.synchronize()
        self.step_i += 1
        self.timer.enabled = False
        res = {"total_ms": ev["s"].elapsed_time(ev["e"]), "fwd_ms": sum(a.elapsed_time(b) for a, b in fw),
               "bwd_ms": sum(a.elapsed_time(b) for a, b in bw), "opt_ms": ev["o0"].elapsed_time(ev["o1"]),
               "loss": [float(x) for x in losses]}
        if timed:
            res["buckets"] = self.timer.result()
        return res


BUCKETS = (
    ("1_stem", lambda n: n in ("stem", "patch_embed", "stem_tail")),
    ("2a_hyena_mixer", lambda n: n.endswith("mixer.hyena")),
    ("2b_attn_fp8sdpa_mixer", lambda n: n.endswith("mixer.attn")),
    ("2c_dense_mlp", lambda n: n.endswith("mlp.dense")),
    ("2d_norms", lambda n: n.endswith(".norms") or n == "norm_f"),
    ("3_gmoe", lambda n: n.endswith("mlp.gmoe")),
    ("4a_corr_in", lambda n: n in ("corr_enc", "anchor_cv_in", "adj_corr_in", "corr_to_trunk")),
    ("4b_mid_corr_mfbank", lambda n: n == "mid_corr_block"),
    ("4c_decoder", lambda n: n == "decoder"),
    ("5_loss", lambda n: n == "loss"),
)


def bucketize(buckets: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for bname, pred in BUCKETS:
        sel = [v for n, v in buckets.items() if pred(n)]
        out[bname] = {"fwd_ms": round(sum(v["fwd_ms"] for v in sel), 3), "bwd_ms": round(sum(v["bwd_ms"] for v in sel), 3)}
        out[bname]["total_ms"] = round(out[bname]["fwd_ms"] + out[bname]["bwd_ms"], 3)
    return out


_ANNOTATION_PREFIXES = ("DistributedDataParallel.", "Optimizer.", "ProfilerStep", "## ")


def kernel_table(fn: Callable[[], Any], top: int = 60) -> list[dict[str, Any]]:
    """CUDA kernel time table of one call of `fn` (torch.profiler, CUDA activity; GPU user annotations dropped)."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=False) as prof:
        fn()
        torch.cuda.synchronize()
    agg: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and not e.name.startswith(_ANNOTATION_PREFIXES):
            a = agg[e.name]
            a[0] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
            a[1] += 1
    rows = sorted(({"kernel": k[:160], "ms": round(v[0] / 1000.0, 3), "count": int(v[1])} for k, v in agg.items()),
                  key=lambda r: -r["ms"])
    return rows[:top]


# =============================================================================
# 3. Finding: FP8-SDPA silently falls back to BF16 SDPA at 1024^2
# =============================================================================

# Token lengths `8 + T * (S/16)^2` of the 1024^2 training shapes; none is in `attention_3d.STATIC_FP8_SDPA_TRAIN_LS` or
# `fa3d_fused_fp8_sdpa.S15_STATIC_TRAIN_LS` (512^2 / 640^2 only), so `--fp8-sdpa` / S15 run plain BF16 cuDNN SDPA there.
L_1024 = {T: 8 + T * 64 * 64 for T in (8, 16, 24, 32)}
# AsymKV (`FusedAsymKVFlashAttention3D`): frame 0 at full token res + frames 1..T-1 2x2-pooled
LKV_1024 = {T: 8 + 64 * 64 + (T - 1) * 32 * 32 for T in (8, 16, 24, 32)}


def _fa3d_modules(model: nn.Module) -> list[nn.Module]:
    """Unique FlashAttention3D modules (unwrapping `_orig_mod`)."""
    from second_opt.vos.attention_3d import FlashAttention3D

    seen: set[int] = set()
    out = []
    for m in model.modules():
        o = getattr(m, "_orig_mod", m)
        if isinstance(o, FlashAttention3D) and id(o) not in seen:
            seen.add(id(o))
            out.append(o)
    return out


def _static_sets(o: nn.Module) -> dict[str, frozenset[int]]:
    """The four static-shape sets exactly as the S15 / native dispatchers read them (getattr with their defaults)."""
    from second_opt.vos.attention_3d import STATIC_FP8_SDPA_ASYM_KV_LS, STATIC_FP8_SDPA_TRAIN_LS

    from gb300_speedup_lab.fp8_trunk.fa3d_fused_fp8_sdpa import STATIC_ASYM_KV_LS, STATIC_TRAIN_LS

    dflt = {"_s15_static_ls": STATIC_TRAIN_LS, "_s15_static_kv_ls": STATIC_ASYM_KV_LS,
            "_fp8_sdpa_static_ls": STATIC_FP8_SDPA_TRAIN_LS, "_fp8_sdpa_static_kv_ls": STATIC_FP8_SDPA_ASYM_KV_LS}
    return {a: frozenset(getattr(o, a, d)) for a, d in dflt.items()}


def _accepts(sets: dict[str, frozenset[int]], pfx: str, L: int, L_kv: int) -> bool:
    """Mirror of the dispatch gate: `L_q in static_ls and (L_kv == L_q or L_kv in static_kv_ls)`."""
    return L in sets[f"_{pfx}_static_ls"] and (L_kv == L or L_kv in sets[f"_{pfx}_static_kv_ls"])


def fp8_sdpa_static_report(model: nn.Module, L: int, L_kv: int | None = None) -> dict[str, Any]:
    """Would the S15 / native FP8-SDPA dispatch accept an attention call (L_q=L, L_kv; default L_kv=L) on each
    FlashAttention3D?  Checks BOTH the q and the kv static sets, with the dispatchers' own defaults; a module counts
    as accepting only if FP8 SDPA is enabled (`use_fp8_sdpa` and `s15_fp8_sdpa_active`, required by both guards) and
    the sets of the path it takes admit the call (the fused-S15 sets once `patch_fa3d_fused_fp8_sdpa` installed them,
    else the native `_fp8_sdpa_static_*` sets)."""
    L = int(L)
    L_kv = L if L_kv is None else int(L_kv)
    out = []
    for o in _fa3d_modules(model):
        sets = _static_sets(o)
        enabled = bool(getattr(o, "use_fp8_sdpa", False)) and bool(getattr(o, "s15_fp8_sdpa_active", True))
        path = "s15" if "_s15_static_ls" in o.__dict__ else "fp8_sdpa"
        r = {"fp8_enabled": enabled, "path": path, "s15_accepts": _accepts(sets, "s15", L, L_kv),
             "native_accepts": _accepts(sets, "fp8_sdpa", L, L_kv)}
        r["fp8_path_accepts"] = bool(enabled and r["s15_accepts" if path == "s15" else "native_accepts"])
        out.append(r)
    return {"L": L, "L_kv": L_kv, "modules": len(out), "fp8_dispatch_accepts": sum(r["fp8_path_accepts"] for r in out),
            "sets_accept": sum(r["s15_accepts"] or r["native_accepts"] for r in out), "detail": out[:1]}


def extend_fp8_sdpa_static_ls(model: nn.Module, Ls: Sequence[int], Lkvs: Sequence[int] = ()) -> dict[int, dict[str, frozenset[int]]]:
    """Opt-in: admit the given (1024^2) lengths to the S15 + native FP8-SDPA static-shape sets (no kernel change).
    Missing attributes are materialised from the dispatchers' defaults first (so the result is exactly what they read).
    Returns {id(module): {attr: lengths newly added}}."""
    addq = frozenset(int(x) for x in Ls)
    addkv = frozenset(int(x) for x in Lkvs)
    added: dict[int, dict[str, frozenset[int]]] = {}
    for o in _fa3d_modules(model):
        sets = _static_sets(o)
        rec = {}
        for a, cur in sets.items():
            new = cur | (addkv if "_kv_" in a else addq)
            rec[a] = new - cur
            setattr(o, a, new)
        added[id(o)] = rec
    return added


def lens_for(img: int, T: int, patch: int = 16) -> tuple[int, int]:
    """(L_q, L_kv) of the H4-K4 trunk attention at `img`^2 x T: 8 register tokens + T*(img/16)^2 queries; AsymKV keys =
    frame 0 at full token res + frames 1..T-1 2x2-pooled."""
    g = int(img) // int(patch)
    return 8 + int(T) * g * g, 8 + g * g + (int(T) - 1) * (g // 2) * (g // 2)


_G23B_ADDED_ATTR = "_g23b_added_static_ls"
_STATIC_ATTRS = ("_s15_static_ls", "_fp8_sdpa_static_ls", "_s15_static_kv_ls", "_fp8_sdpa_static_kv_ls")


def install_g23b(model: nn.Module, *, img: int = 1024, T: int | Sequence[int] = 16) -> dict[str, Any]:
    """G23-B drop-in: admit the 1024^2 (or any `img`) training lengths (L_q and AsymKV L_kv) to the FlashAttention3D
    S15 + native FP8-SDPA static-shape sets so `--fp8-sdpa` actually runs the FP8 cuDNN SDPA at that resolution (stock:
    silent BF16 fallback).  No kernel / weight / state change; idempotent.

    Order: call AFTER any S15 (re)patch (`patch_fa3d_fused_fp8_sdpa` / `apply_walnut_h4k4_dense_trunk_stack` overwrite
    the sets) and before CUDA-graph capture; compile / DDP order does not matter (the trunk mixers are not compiled and
    the sets are read on the host per call).  `uninstall_g23b` removes only the lengths this function added.
    Verified shapes: see the G23-B bench JSON (T=8 / 16 trained; T=24 / 32 fwd+bwd plan + parity via `sdpa_parity`)."""
    Ts = [int(T)] if isinstance(T, int) else [int(t) for t in T]
    pairs = [lens_for(img, t) for t in Ts]
    before = [fp8_sdpa_static_report(model, lq, lk) for lq, lk in pairs]
    mods = {id(o): o for o in _fa3d_modules(model)}
    added = extend_fp8_sdpa_static_ls(model, [lq for lq, _ in pairs], [lk for _, lk in pairs])
    for k, rec in added.items():
        o = mods[k]
        prev = o.__dict__.get(_G23B_ADDED_ATTR, {})
        o.__dict__[_G23B_ADDED_ATTR] = {a: frozenset(prev.get(a, frozenset())) | rec[a] for a in _STATIC_ATTRS}
    after = [fp8_sdpa_static_report(model, lq, lk) for lq, lk in pairs]
    return {"img": int(img), "T": Ts, "L_q": [p[0] for p in pairs], "L_kv": [p[1] for p in pairs], "modules": len(mods),
            "fp8_dispatch_accepts_before": [r["fp8_dispatch_accepts"] for r in before],
            "fp8_dispatch_accepts_after": [r["fp8_dispatch_accepts"] for r in after],
            "all_modules_accept": all(r["fp8_dispatch_accepts"] == len(mods) for r in after)}


def uninstall_g23b(model: nn.Module) -> int:
    """Remove exactly the lengths `install_g23b` added (lengths present before, or added by others, stay)."""
    n = 0
    for o in _fa3d_modules(model):
        rec = o.__dict__.pop(_G23B_ADDED_ATTR, None)
        if rec is not None:
            for a, v in rec.items():
                setattr(o, a, frozenset(getattr(o, a)) - v)
            n += 1
    return n


def op_table(fn: Callable[[], Any], top: int = 60, stack: bool = False) -> list[dict[str, Any]]:
    """aten-op table (CUDA time, grouped by op + input shapes [+ python stack]) of one call of `fn`."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=True, with_stack=stack) as prof:
        fn()
        torch.cuda.synchronize()
    rows = []
    groups = prof.key_averages(group_by_input_shape=True, group_by_stack_n=6) if stack else prof.key_averages(group_by_input_shape=True)
    for e in groups:
        dt = getattr(e, "device_time_total", None)
        dt = e.cuda_time_total if dt is None else dt
        if dt <= 0 or not e.key.startswith("aten::"):
            continue
        r = {"op": e.key, "shapes": str(e.input_shapes)[:200], "cuda_ms": round(dt / 1000.0, 3), "count": int(e.count)}
        if stack:
            r["stack"] = [str(x)[-120:] for x in (e.stack or [])[:6]]
        rows.append(r)
    return sorted(rows, key=lambda r: -r["cuda_ms"])[:top]


__all__ = ["install_g23b", "uninstall_g23b", "lens_for", "install_bucket_timers", "remove_bucket_timers", "PRECISIONS", "op_table", "L_1024", "LKV_1024", "extend_fp8_sdpa_static_ls", "fp8_sdpa_static_report", "BUCKETS", "BucketTimer", "G23Cfg", "Trainer23", "bucketize", "files_sha256", "kernel_table", "make_batch"]
