"""G46-PR2F-G24-G26-TrunkStack-SM103 v3.

Install after Walnut and before regional compile. Both benchmark arms acquire
G49 v2. G46 adds G26-A and G26-B, with experimental G24 FP16 DFT opt-in.
Run --bench (alias --ab) for paired training or --pilot [lever] for isolated comparisons.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_ROOT = Path("/home/catid/gb300_runs/alf_128m")
_SRC = _ROOT / "cache/walnut_pr2f_src/src"
_WORK = _ROOT / "cache/tmp_g46"
_OUTPUT = _ROOT / "walnut_h4k4_runs/g46_pr2f_g24_g26_trunk_stack_gb300_bench.json"
_COMMIT = "ddfe4aff9e6db1817536476f66bc74239d2b23d6"
_WAVE = "G46-PR2F-G24-G26-TrunkStack-SM103"
_VERSION = "v3"
_BASELINE_COMMIT = "2d50641"
_LEVERS = ("g24", "g26a", "g26b")
_DEFAULT = _LEVERS[1:]
_LOSSES = "warmup_and_measured_losses"
_LIMIT = 1e-4


def _environment():
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
    for key, sub in (("TMPDIR", ""), ("TEMP", ""), ("TMP", ""), ("TRITON_HOME", ""),
                     ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                     ("TORCH_EXTENSIONS_DIR", "extensions"), ("XDG_CACHE_HOME", "xdg"),
                     ("CUDA_CACHE_PATH", "cuda")):
        os.environ[key] = str(_WORK / sub)


if __name__ == "__main__":
    _environment()
    sys.path[:0] = [str(_SRC), str(_MODULE.parents[2])]

import torch
from second_opt.vos import attention_3d as attn, hyena_nd, models
from gb300_speedup_lab.walnut_h4k4_lab import (
    g30_400m_sub1000_sm103 as g30,
    g45_pr2e_acv_1024_nospill_sm103 as g45,
    g49_pr2f_decoder_and_master_stack_sm103 as g49,
)

g35, g37, g36, g42 = g45._providers()
bank = g36.bank
g1 = None
if bank is not None:
    from second_opt.vos.sm103_speedups import hyena_a_to_h_and_seam_fusions as g1
_ARMS = g49._ARMS
_PROVENANCE = g35._PROVENANCE
_HARNESS = g49._HARNESS

# Several historical engines add their original source tree to sys.path.
# Resolve PR-2F first and never let a later import pick up that other tree.
_before = sys.path.copy()
try:
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g24_hyena64_tc_fft_sm103 as g24,
        g26_1024_fp8sdpa_bwd_pad128_sm103 as g26a,
        g26_1024_hyena_prefft_bwd_sm103 as g26b,
    )
finally:
    sys.path[:] = _before
    del _before

_PINNED = {
    "g28": "36e9b0815d4f0b2a4290bd4dfb84dd2d8b845b27c95ecefdd145f9462ad2a7c4",
    "g29_trunk": "6dcd76b5f09f883aadf9570fab1633a523c8bae46e0195547072920f40a55590",
    "ptx_barrier_scan": "58222785ca0fed86914d67ca42368bc58cc1461e98ed7cd1c11be83f0a41f61e",
    "g29_student": "050297ea87fc1a46d2f1525328033b4e40ea71718033a38cb41dc98597001ab8",
    "g30": "a2cef1979226796a54d546a0c7c70c470c28342bd9f26131aafbd67e6eaf7617",
    "hyena_nd": "c2b06c4207eedc6d6b6574ca2ca0654cda1af5334066c7b122b15ecb65f3be87",
    "g49": "34fb555f765c3fa7daaefa8250acfd682c6a04009a00e3c8c39a5cd6ae0dd5fa",
    "b6_clean_v294": "e8925761dcd4a314f9d745bdda73062f8a82deb0afe620b51cd49c2e76fb86ad",
    "g35": "3f8d651468f011a421f1e07d10112523f4e41c263f3138712c353f5b02cb4247",
    "g37": "e35febbcba6d997e33f70337788ecc96a61b2409f77006045cdcf41d476a3a60",
    "g36": "67f090936ed4726c04ff88518de4a419cb71d252b85ed3b091705595e3fd9bec",
    "g42": "8e182ce1b1f917dc6099408562dfbdb8261a84b0e1bfbf9c47c455b8e8779ef3",
    "g45": "5f103c72bd742beba8675355faed45ec7beee5d6db8c461fc9a009ac3e5ec8e4",
    "g24": "8dce0debdad82e7947ff4e9043b2b5a2d1b7ae2fb8a6b3c45a4312a0f27d5e53",
    "g26a": "d6e112906a487a3b5d5799d6a5cc47a870810111bfdd38f943247cd0b7d74a59",
    "g26b": "22f6e09c8f517bd685f7235acaae55982587cab1a556db57d6b17de663e8c9f5",
    "harness": "723c3b1932fd849d4b36fe48043794bc88cb8a729581c3ee39494e63c43b9004",
    "attention_3d": "92f9e15a9c9a5849f52e3d9d62697ab1a6ac1ad3bf48dbbd9b830c88cf29a1c0",
    "bank": "1d8eba792e2200cf4e466069677e931116df3bea1a1d28df6f5a8f27cd02a3ea",
    "models": "cef993a07f687d0c1d54d72fd1aec3bc0778a816b13d66fb9916d4fe91bc01de",
    "corr_kernels": "9f4e383e29e54b2f1250b22f4c1c089fff1acbcc71380ae1447bcc44e28ad590",
    "g1": "ab0abbd22327ccd46541d32f1c2542692a50de9d7f794cd56efea83be73a1d1a",
    "g1_lab": "9e28481e273f1b7ddf1fad72b0f323002a1585ea9cda2bbac87d94cc4056f597",
    "a1b_pos_bank": "86cd68cc3b7a7a0802146ef8905075bfd3149404a8f2359034f16030908cf920",
    "a1d_pos_drm_presence": "8abef041835cc98953893b9be8c54e474a5969360085df70ade254fc209a2604",
}
_UPSTREAM = dict(attention_3d=attn, bank=bank, models=models, corr_kernels=g45.ck,
                 g1=g1, hyena_nd=hyena_nd)


def files_sha256():
    providers = dict(g30=g30, g35=g35, g37=g37, g36=g36, g42=g42, g45=g45, g24=g24,
                     g49=g49, g26a=g26a, g26b=g26b, **_UPSTREAM)
    paths = {key: Path(mod.__file__) for key, mod in providers.items()}
    paths.update(module=_MODULE, tests=_TESTS, harness=_HARNESS,
                 g1_lab=_MODULE.with_name("hyena_a_to_h_and_seam_fusions.py"),
                 g28=_MODULE.with_name("g28_flagship_v3_compat_fast_teacher_sm103.py"),
                 g29_trunk=_MODULE.with_name("g29_400m_sub900_hyena_conv_attn_sm103.py"),
                 ptx_barrier_scan=_MODULE.with_name("ptx_barrier_scan.py"),
                 g29_student=_MODULE.with_name("g29_128m_fp8_staircase_and_fast_teacher_v2_sm103.py"))
    paths.update({a: _SRC.parent / "results_vos/specs" / g49._SPECS[a] for a in _ARMS})
    return {key: g42._sha(path) for key, path in paths.items()}


def _verify():
    if ((_SRC.parent / ".mirrored_commit").read_text().strip() != _COMMIT
            or any(m is None or Path(m.__file__).resolve() != _SRC.joinpath(*m.__name__.split(".")).with_suffix(".py")
                   for m in _UPSTREAM.values())
            or g49._COMMIT != _COMMIT or g49._VERSION != "v2" or g49.g45 is not g45
            or g35.attention_3d is not attn or g36.bank is not bank or g37.g35 is not g35
            or g26a.FlashAttention3D is not attn.FlashAttention3D
            or g26a.VOSHybridBlock is not models.VOSHybridBlock):
        raise RuntimeError("expected PR-2F ddfe4af throughout the stack")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_MODULE.parents[2]):
        raise RuntimeError("tracked changes present")
    hashes = files_sha256()
    for key, digest in _PINNED.items():
        if hashes[key] != digest:
            raise RuntimeError(f"unexpected {key} source")
    if _TESTS.stat().st_mtime_ns <= _MODULE.stat().st_mtime_ns:
        raise RuntimeError("G46 tests predate the module")
    return hashes


# Keep native PR-2F QKV validation, geometry tags, RoPE, V normalization and
# delayed scaling. Only pad the inputs to cuDNN after native dO quantization.
def _ds_slot(device, ptr):
    for ring in tuple(attn._S15_DS_RINGS.values()):
        if (ring.device == device and ring.dtype == torch.int32 and ring.shape == (6,)
                and ring.is_contiguous() and g30._valid_raw_tensor(ring)
                and ring.data_ptr() + 20 == ptr):
            return ring.view(torch.float32)[5]
    return None


def _bwd_pad128(original, args, slot):
    q, k, v, o, do, stats, qs, bs, sm, dtype = args
    b, h, nq, d = q.shape
    nk = k.shape[2]
    padded = g26a._align_up_128(nk)
    blhd = not q.is_contiguous()
    shape = (b, padded, h, d) if blhd else (b, h, padded, d)
    kp, vp = (g30._physical(t.new_empty(shape), blhd) for t in (k, v))
    # G26-A's exact-quant schedule for 32 heads per batch pair on 152 SMs.
    bh = b * h
    partial = stats.new_empty((960, 2), dtype=torch.int32)
    guard = stats.new_empty(3)
    u8 = torch.uint8
    g26a._g26_exact_guard_and_kvpad_partials_kernel[(1216,)](
        do.view(u8), o, stats, bs, k.view(u8), v.view(u8), kp.view(u8), vp.view(u8),
        partial, bh, nq, h, nk, padded, 30, bh, 8, bh, 960, abs(sm),
        BLOCK_L=16, IS_BLHD=blhd, DO_KV_PAD=True, num_warps=4, num_stages=1, maxnreg=128,
    )
    g26a._g26_finalize_do_scales_and_guard_kernel[(1,)](
        partial, partial, partial, partial, qs, bs, guard, 960, 1., sm, 1., 0., 0.,
        BLOCK_P=1024, WRITE_SCALES=False, UPDATE_NEXT=False, HAS_DS=False, INLINE_DS=False,
        num_warps=4, num_stages=1, maxnreg=128,
    )
    peak = stats.new_empty(())
    dq, dk, dv = original(q, kp, vp, o, do, stats, qs, bs, sm, dtype, ds_amax_ptr=peak.data_ptr())
    g26a._g26_fixup_sub88_dq_rows_kernel[(bh,)](
        guard, q.view(u8), k.view(u8), v.view(u8), o, do.view(u8), stats, qs, bs, dq,
        bh, h, nq, nk, bh, *q.stride()[:3], *k.stride()[:3], *v.stride()[:3],
        *o.stride()[:3], *do.stride()[:3], *dq.stride()[:3], sm,
        BLOCK_SCAN=256, num_warps=1, num_stages=1, maxnreg=128,
    )
    if slot is not None:
        # PR-2F stores absolute amax(dS). The lab ring stores a ratio.
        valid = (guard[1] == 0) & peak.isfinite() & (peak > guard[0] * (1 + g26a._PAD_AMAX_REL_EPS))
        slot.copy_(torch.where(valid, peak, slot))
    return dq, dk[:, :, :nk], dv[:, :, :nk]


def _attention(state, original, *args, **kw):
    ds_amax_ptr = kw.get("ds_amax_ptr", 0)
    if kw.keys() <= {"ds_amax_ptr"} and len(args) == 10 and g30._eligible(*args):
        dev = args[0].device
        slot = _ds_slot(dev, ds_amax_ptr) if ds_amax_ptr else None
        if not ds_amax_ptr or slot is not None:
            with torch.cuda.device(dev), g30._no_amp():
                result = _bwd_pad128(original, args, slot)
            state.hit("bwd_pad128")
            return result
    return original(*args, **kw)


def _norm(state, original, block, x_base, pending_res, *, thw, n_prefix_tokens,
          return_y, attn_mask=None, salience_map=None):
    mx = block.mixer
    if (block.kind == "A" and thw == (16, 64, 64) and n_prefix_tokens == 8
            and not return_y and attn_mask is None and salience_map is None
            and x_base.shape == (2, 65544, 2048) and g30._sm103(x_base)
            and x_base.dtype in (torch.bfloat16, torch.float32)
            and isinstance(mx, attn.FlashAttention3D) and mx.asym_kv_pool
            and mx.asym_kv_stride == 2 and mx.asym_kv_min_hw <= 64 and not mx.asym_kv_topk_k
            and not mx.is_causal and not getattr(block, "_nvfp4_qkv_enabled", False)
            and not getattr(mx, "_skip_fused_shared_qkv", False) and not g26a._has_any_hooks(mx)
            and g26a._is_5b_rmsnorm_only(block.norm1)
            and all(type(lin) is torch.nn.Linear and g26a._is_standard_linear(lin)
                    for lin in (mx.wq, mx.wk, mx.wv))):
        block._nvfp4_qkv_ring_rotated_this_step = False
        # G29 can redirect the Python helper. Select the audited op by schema.
        x = x_base.reshape(-1, 2048)
        res = pending_res.reshape_as(x) if pending_res is not None else x.new_empty(0)
        code = g26a._current_autocast_lin_code(x.device)
        with g26a._disable_all_autocast():
            total, _, _, _, q, k, v = torch.ops.g26_sm103.bf16_norm1_asymkv_qkv_fwd.default(
                x, res, block.norm1.weight, mx.wq.weight, mx.wk.weight, mx.wv.weight,
                2, 65544, 8, 16, 64, 64, 2, float(block.norm1.eps), pending_res is not None, code,
            )
        return (total.view_as(x_base) if pending_res is not None else x_base,
                None, q.view(2, 65544, -1), k.view(2, 19464, -1), v.view(2, 19464, -1), True)
    return original(block, x_base, pending_res, thw=thw, n_prefix_tokens=n_prefix_tokens,
                    return_y=return_y, attn_mask=attn_mask, salience_map=salience_map)


def _prefft(state, original, *args, **kw):
    if not kw and len(args) == 17 and args[0].is_cuda and args[0].shape == (2, 16, 64, 64, 2048):
        return g26b.g26_pre_fft_btchw_saved_bwd(original, *args)
    return original(*args, **kw)


def _fft(state, original, z, kern_hw, shortcut, crop_h, crop_w, fft_size):
    if (z.shape == (2, 16, 2048, 64, 64) and g30._sm103(z)
            and g24.eligible(z, kern_hw, shortcut, crop_h, crop_w, fft_size)):
        return g24.g24_hyena64_conv(z, kern_hw, shortcut, crop_h, crop_w)
    return original(z, kern_hw, shortcut, crop_h, crop_w, fft_size)


_METRICS = dict(g24=("tc_fft128",), g26a=("bwd_pad128", "bf16_norm1_asymkv_qkv_fwd"),
                g26b=("prefft_bwd",))
# G49 may also call back into our trunk-only hook while holding its lock.
_LOCK = g49._LOCK
_current = None


def _counters():
    return dict.fromkeys((name for names in _METRICS.values() for name in names), 0)


def _baseline_active():
    return g49.g49_status()["active"]


def _waves():
    # G49 includes a trailing hook marker when it owns the trunk installation.
    waves = g49.g49_status().get("stack", [])
    if not waves:
        return []
    return [*(waves[:-1] if waves[-1:] == ["G46"] else waves), g49._WAVE]


def _reject_preinstalled_trunk_levers(model):
    """Neither arm may inherit a legacy trunk patch, even for a disabled lever."""
    modules = tuple(model.modules()) if model is not None else ()
    for prefix in (g45.__package__ + ".", ""):
        for name, provider in (("G24", g24), ("G26-A", g26a), ("G26-B", g26b)):
            mod = sys.modules.get(prefix + provider.__name__.split(".")[-1])
            if mod is None:
                continue
            if name == "G26-A":
                installed = any(mod.g26a_status(m)["installed"] for m in modules)
            else:
                # Both APIs accept a submodule but their leases are process-wide.
                with mod._LOCK:
                    installed = mod._STATE["refs"] > 0
            if installed:
                raise RuntimeError(f"{name} already installed")
        # G26-C is excluded. Its backward lease is process-wide,
        # while a router-only installation leaves a token on each owned MoE.
        mod = sys.modules.get(prefix + "g26_1024_gmoe_dau_swiglu_router_sm103")
        if mod is not None:
            with mod._LOCK:
                if mod._BWD_STATE["refs"] or any(mod._G26_TAG in vars(m) for m in modules):
                    raise RuntimeError("G26-C already installed")


_QKV = "_run_norm1_qkv_pending"


def _restore_bridge_attention():
    """Remove only the retired G29 trunk guards from G39's live call chain."""
    from gb300_speedup_lab.walnut_h4k4_lab import (
        g28_flagship_v3_compat_fast_teacher_sm103 as teacher,
        g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal,
        g29_400m_sub900_hyena_conv_attn_sm103 as trunk,
    )

    cls = attn.FlashAttention3D
    state = causal._MIXER_CLS_STATE
    with causal._LOCK, teacher._LOCK, trunk._LOCK:
        if trunk._refs:
            return
        live = state["cls_refs"].get(cls, [0])[0] > 0
        for name, key, factory in (("forward", "fwd", trunk._guard_external_kv),
                                   ("_forward_from_qkv", "fqkv", trunk._guard_qkv)):
            shim = state[key + "_shims"].get(cls)
            if shim is None:
                continue
            top = vars(cls)[name]
            inner = shim._g29_orig
            entry = next((e for e in teacher._GLOBAL_SHIMS["entries"]
                          if e.target_obj is cls and e.attr_name == name and e.our_val is inner), None)
            if not live:
                # Bridge first, bridge released first. The trunk has just
                # uncovered an inactive student and possibly its retired teacher.
                buried = state[key + "_buried"]
                guard = buried.get(cls)
                if (top is shim and getattr(guard, "__wrapped__", None) is shim
                        and getattr(guard, "__code__", None) is factory(shim).__code__):
                    retired_teacher = entry is None and getattr(inner, "_is_g28a_global_shim", False)
                    setattr(cls, name, inner._g28a_orig if retired_teacher else inner)
                    buried.pop(cls)
                continue

            # Master first. G49 tracks the outer student as the trunk's
            # installed slot, so trunk release exposes its original instead.
            guard = entry.prev_val if entry else inner
            if (getattr(guard, "__wrapped__", None) is not top
                    or getattr(guard, "__code__", None) is not factory(top).__code__):
                continue
            # Both pinned shims capture the callable as well as recording it
            # for teardown. Keep their identities and live refcount boxes.
            wrapper = inner if entry else shim
            for cell in wrapper.__closure__:
                if cell.cell_contents is guard:
                    cell.cell_contents = top
            if entry:
                entry.prev_val = inner._g28a_orig = top
            else:
                shim._g29_orig = shim.__wrapped__ = top
            setattr(cls, name, shim)


def _on_master_close(state):
    # Either owner can acquire first. Attach once to the shared master so
    # cleanup runs only when its last reference releases the trunk.
    if state.get("g46_attention_cleanup"):
        return
    stack = state["stack"]
    providers = stack.pop_all()
    stack.callback(_restore_bridge_attention)
    stack.enter_context(providers)
    state["g46_attention_cleanup"] = True


def _owns_patch(owner, key, run):
    if owner is not models.VOSHybridBlock or key != _QKV:
        return vars(owner).get(key) is run
    from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal

    with causal._LOCK:
        top = vars(owner).get(key)
        if top is run:
            return True
        state = causal._MIXER_CLS_STATE
        return (state["blk_cls_refs"].get(owner, [0])[0] > 0
                and top is state["blk_shims"].get((owner, key))
                and getattr(top, "_g29_orig", None) is run)


class _Installation:
    def __init__(self, model, optimizer, enable_bank, levers):
        self.model = model
        self.optimizer = optimizer
        self.enable_bank = enable_bank
        self.master = None
        self.levers = levers
        self.stack = ExitStack()
        self.patches = []
        self.hits = _counters()
        self.start_b = g26b.G26_STATS.copy()

    def hit(self, key):
        self.hits[key] += 1

    def counts(self):
        result = self.hits.copy()
        if "g26b" in self.levers:
            result["prefft_bwd"] = sum(g26b.G26_STATS.get(k, 0) - self.start_b.get(k, 0)
                                       for k in ("bwd_ts1", "bwd_ts2"))
        return result

    def _wrapper(self, original, dispatch):
        @wraps(original)
        def run(*args, **kw):
            if _current is self:
                return dispatch(self, original, *args, **kw)
            return original(*args, **kw)
        return run

    def bind_qkv(self):
        # Keep G39's causal bookkeeping outermost in either acquisition order.
        # G29 captures its original in a closure, so changing _g29_orig alone
        # would leave the retired G46 installation reachable on the next lease.
        from gb300_speedup_lab.walnut_h4k4_lab import g29_128m_fp8_staircase_and_fast_teacher_v2_sm103 as causal

        owner = models.VOSHybridBlock
        slot = (owner, _QKV)
        state = causal._MIXER_CLS_STATE
        shims = state["blk_shims"]
        factory = causal._BLOCK_SHIM_FACTORIES[_QKV]
        with causal._LOCK:
            prior = shims.get(slot)
            top = getattr(owner, _QKV)
            original = prior._g29_orig if top is prior else top
            run = self._wrapper(original, _norm)
            if top is prior:
                shims[slot] = factory(run, state["blk_cls_refs"][owner])
                setattr(owner, _QKV, shims[slot])
            else:
                setattr(owner, _QKV, run)

        @self.stack.callback
        def restore():
            with causal._LOCK:
                shim = shims.get(slot)
                top = vars(owner).get(_QKV)
                if getattr(shim, "_g29_orig", None) is run:
                    if prior is not None and prior._g29_orig is original:
                        shims[slot] = prior
                    else:
                        shims[slot] = factory(original, state["blk_cls_refs"][owner])
                    if top is shim:
                        setattr(owner, _QKV, shims[slot])
                if top is run:
                    setattr(owner, _QKV, original)

        self.patches.append((*slot, run))

    def bind(self, owner, key, dispatch):
        run = self._wrapper(getattr(owner, key), dispatch)
        previous = vars(owner).get(key)

        def restore():
            if vars(owner).get(key) is run:
                if previous is None:
                    delattr(owner, key)
                else:
                    setattr(owner, key, previous)

        setattr(owner, key, run)
        self.stack.callback(restore)
        self.patches.append((owner, key, run))

    def observe(self, owner, key, metric):
        # Count inside opaque custom ops so Dynamo tracing cannot create hits.
        def counted(state, original, *args, **kw):
            result = original(*args, **kw)
            if (args[0].is_cuda and not torch.compiler.is_compiling()
                    and not g26a._s15._s15_is_fake_or_meta(args[0])):
                state.hit(metric)
            return result
        self.bind(owner, key, counted)

    def install(self):
        if "g24" in self.levers:
            self.bind(hyena_nd, "nvsubq_fused_fftconv2d_btchw", _fft)
            self.observe(g24, "tc_fftconv2d_fwd", "tc_fft128")
        if "g26a" in self.levers:
            self.bind(attn, "_s15_cudnn_fp8_exec_bwd", _attention)
            self.bind_qkv()
            self.observe(g26a, "_validate_norm1_asymkv_fwd_tensors", "bf16_norm1_asymkv_qkv_fwd")
        if "g26b" in self.levers:
            self.bind(g1, "_impl_pre_fft_btchw_saved_bwd", _prefft)
            # G39 and legacy G26-B can import the lab G1, re-registering the
            # same torch op against a second set of module globals. Its saved
            # BTCHW functions are identical to PR-2F. Never force that import.
            lab = sys.modules.get(g45.__package__ + ".hyena_a_to_h_and_seam_fusions")
            if lab is not None and lab is not g1:
                self.bind(lab, "_impl_pre_fft_btchw_saved_bwd", _prefft)


def g46_status():
    with _LOCK:
        s = _current
        active = s is not None and all(_owns_patch(*p) for p in s.patches)
        if active and s.master is not None:
            active = s.master.active
        counts = s.counts() if s else _counters()
        return dict(wave=_WAVE, version=_VERSION, installed=s is not None, active=active,
                    stack=(*_waves(), _WAVE) if active else (), levers=list(s.levers) if s else [],
                    enable_g24=bool(s and "g24" in s.levers), hits=sum(counts.values()), kernel_hits=counts,
                    patches=[key for _, key, _ in s.patches] if s else [])


def _install(model, optimizer, enable_bank, *, acquire_master, enable_g24=False, enable_g24a1=False,
             enable_g26a=True, enable_g26b=True):
    global _current
    if model is not None and not isinstance(model, torch.nn.Module):
        raise TypeError("expected nn.Module or None")
    if enable_bank is not None and type(enable_bank) is not bool:
        raise TypeError("enable_bank must be a boolean or None")
    flags = enable_g24, enable_g24a1, enable_g26a, enable_g26b
    if any(type(f) is not bool for f in flags) or not any(flags):
        raise ValueError("choose at least one lever with boolean flags")
    selected = (enable_g24 or enable_g24a1, enable_g26a, enable_g26b)
    levers = tuple(k for k, v in zip(_LEVERS, selected, strict=True) if v)
    with _LOCK:
        _reject_preinstalled_trunk_levers(model)
        if _current is not None:
            if (_current.model is not model or _current.optimizer is not optimizer
                    or _current.enable_bank != enable_bank or _current.levers != levers
                    or (acquire_master and _current.master is None)):
                raise RuntimeError("uninstall G46 before switching models or options")
            if not g46_status()["active"]:
                raise RuntimeError("G46 provider changed while installed")
            return g46_status()
        _verify()
        s = _Installation(model, optimizer, enable_bank, levers)
        try:
            if acquire_master:
                s.master = s.stack.enter_context(g49.install_pr2f_master_stack(model, optimizer, enable_bank))
                if s.master.report["enable_bank"]:
                    _on_master_close(s.master._state)
            s.install()
            _current = s
            result = g46_status()
            if not result["active"]:
                raise RuntimeError("inactive G46 stack")
            return result
        except BaseException:
            _current = None
            s.stack.close()
            raise


def install_g46_pr2f_g24_g26_trunk_stack_sm103(
    model=None, optimizer=None, *, enable_bank=None, enable_g24=False, enable_g24a1=False,
    enable_g26a=True, enable_g26b=True,
):
    """Acquire G49 v2 and install once. enable_g24a1 aliases the opt-in G24 FFT."""
    return _install(model, optimizer, enable_bank, acquire_master=True, enable_g24=enable_g24,
                    enable_g24a1=enable_g24a1, enable_g26a=enable_g26a, enable_g26b=enable_g26b)


def uninstall_g46_pr2f_g24_g26_trunk_stack_sm103():
    global _current
    with _LOCK:
        if _current is not None:
            s, _current = _current, None
            parent = g49._MASTER
            if parent is not None and parent["identity"][-1] is install_pr2f_trunk_stack:
                # Explicit release downgrades the live parent to plain G49.
                # The old scoped callback is guarded by installation identity.
                parent["identity"] = (*parent["identity"][:-1], None)
                parent["report"]["stack"] = parent["report"]["stack"][:-1]
            s.stack.close()
        return g46_status()


install_g46 = install_g46_pr2f_g24_g26_trunk_stack_sm103
uninstall_g46 = uninstall_g46_pr2f_g24_g26_trunk_stack_sm103
install_g46_pr2f_full_stack = install_g46
uninstall_g46_pr2f_full_stack = uninstall_g46


@contextmanager
def _scoped_install(model, optimizer, enable_bank, **options):
    with _LOCK:
        borrowed = _current is not None
        info = _install(model, optimizer, enable_bank, **options)
        owner = _current
    try:
        yield info
    finally:
        with _LOCK:
            if not borrowed and owner is _current:
                uninstall_g46()


@contextmanager
def install_pr2f_trunk_stack(model=None, optimizer=None, **options):
    """Trunk-only context for G49's enable_g46 hook, called before G49 publishes its handle."""
    try:
        with _scoped_install(model, optimizer, None, acquire_master=False, **options) as info:
            yield info
    finally:
        # G49 closes its providers before exiting this optional context.
        with _LOCK:
            if g49._MASTER is None:
                _restore_bridge_attention()


def _load_harness(warmup=6, iters=6):
    _verify()
    with patch.dict(os.environ):
        _environment()
        h = g49._harness(warmup, iters)
    h.WORK, h.ARMS = _WORK, _ARMS
    if (h.HW, h.T, h.MBS, h.GA) != (1024, 16, 2, 2):
        raise RuntimeError("unexpected training geometry")
    for arm in _ARMS:
        if not h.spec(arm)["fp8_sdpa"]:
            raise RuntimeError(f"unexpected attention workload for {arm}")
    return h


def _selection(variant, enable_g24):
    if variant == "baseline":
        return ()
    if variant == "g46":
        return _LEVERS if enable_g24 else _DEFAULT
    if variant in _LEVERS:
        return (variant,)
    raise ValueError(variant)


def _stack(stack, model, enabled=True, *, optimizer=None, enable_bank=None, enable_g24=False, lever=None):
    with _LOCK:
        if not enabled:
            _reject_preinstalled_trunk_levers(model)
            if g46_status()["installed"]:
                raise RuntimeError("baseline requires a clean G46 state")
            stack.enter_context(g49.install_pr2f_master_stack(model, optimizer, enable_bank))
            return
        selected = _selection(lever or "g46", enable_g24)
        flags = {"enable_" + k: k in selected for k in _LEVERS}
        stack.enter_context(_scoped_install(model, optimizer, enable_bank, acquire_master=True, **flags))


def _worker(args):
    from second_opt.vos.sm103_speedups import acv_q2_sm103 as acv
    from second_opt.vos.sm103_speedups import g13_walnut_fast_stack_v1 as walnut
    from torch._functorch import config
    from torch._dynamo.utils import counters, graph_break_reasons

    gpu = g42._gpu()
    torch.use_deterministic_algorithms(False)
    hashes = _verify()
    h = _load_harness(args.warmup, args.iters)
    apply = walnut.apply_walnut_fast_stack_v1
    enabled = args.variant != "baseline"
    banked = args.worker != _ARMS[0]
    # Match G49's optimizer construction point, before regional compile.
    build, create = h.build, h.optimizer
    state = {}

    def build_model(cfg, device):
        model, partition = build(cfg, device)
        state.update(cfg=cfg, partition=partition)
        return model, partition

    with ExitStack() as stack:
        def install(model, *a, **kw):
            handle = apply(model, *a, **kw)
            opt = state["optimizer"] = create(state["cfg"], state["partition"])
            _stack(stack, model, enabled, optimizer=opt, enable_bank=banked, enable_g24=args.enable_g24,
                   lever=args.variant if args.variant in _LEVERS else None)
            return handle

        h.build = build_model
        h.optimizer = lambda cfg, partition: state["optimizer"]
        counters.clear()
        graph_break_reasons.clear()
        with patch.object(walnut, "apply_walnut_fast_stack_v1", install), config.patch(
            backward_pass_autocast="off"
        ):
            row = h.run_arm(args.worker, False)
        status = g46_status()
        if (not _baseline_active() or status["active"] != enabled or _verify() != hashes
                or not all(acv.is_patched_acv_q2_sm103(fn)
                           for fn in (g45.ck._acv_q2_fwd_impl, g45.ck._acv_q2_bwd_impl))):
            raise RuntimeError("inactive stack or worker sources changed")
        row.update(arm=args.worker, variant=args.variant, gpu=gpu, g49=g49.g49_status(),
                   files_sha256=hashes, levers=status["levers"],
                   graph_breaks=max(len(graph_break_reasons), sum(counters["graph_break"].values())),
                   unique_graphs=counters["stats"]["unique_graphs"],
                   waves=list(status["stack"]) if enabled else _waves(),
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   hits=status["hits"], kernel_hits=status["kernel_hits"],
                   g42_hits=g42.g42_status()["hits"], g45_kernel_hits=g45.g45_status()["kernel_hits"])
        return row


def _expected_hits(warmup, iters, levers=_DEFAULT):
    # Four blocks of each kind and two microbatches per step.
    return {key: 8 * (warmup + iters) if lever in levers else 0
            for lever, keys in _METRICS.items() for key in keys}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _compare(arm, base, fast, warmup=6, iters=6, *, variant="g46", enable_g24=False):
    if arm not in _ARMS or variant == "baseline":
        raise ValueError((arm, variant))
    selected = _selection(variant, enable_g24)
    for key in _PROVENANCE:
        kind = str if key == "mode" else int
        if type(base.get(key)) is not kind or type(fast.get(key)) is not kind or base[key] != fast[key]:
            raise RuntimeError(f"{arm} missing or mismatched {key}")
    for key in ("arm", "preset", "fast_stack", "optimizer", "model_ref_img_size", "writer_aux_weight",
                "files_sha256", "g49", "gpu"):
        if key not in base or base[key] != fast.get(key):
            raise RuntimeError(f"mismatched {key}")
    cfg = g49._spec(arm)
    banked = arm != _ARMS[0]
    if (base["arm"] != arm or base["mode"] != cfg["objbank_mode"] or base["seed"] != cfg["seed"]
            or base["preset"] != cfg["model_preset"] or base["optimizer"] != cfg["optimizer"]
            or base["model_ref_img_size"] != int(cfg["model_ref_img_size"])
            or base["writer_aux_weight"] != float(cfg["objbank_writer_aux_weight"])
            or base["chunk_carry_len"] != int(cfg["chunk_carry_len"]) or not base["fast_stack"]
            or base["parameters"] <= 0 or (base["graft_tensors"] <= 0 if banked else base["graft_tensors"] != 0)):
        raise RuntimeError(f"incorrect workload for {arm}")
    count = warmup + iters
    master = base["g49"]
    providers = [g37._WAVE, g42._WAVE, g45._WAVE]
    checkpoints = list(g49._BANK_FREE_CHECKPOINTS)
    if banked:
        providers = ["G28-C1", "G29-400M-Sub900", "G30-Attention", "G31-TBank1",
                     "G32-TBank1-Stacked-AMP", g35._WAVE, g37._WAVE, g36._WAVE, g42._WAVE, g45._WAVE]
        checkpoints = ["mid_corr_block.vis_pre_head", "decoder.fuse_s4.1",
                       "decoder.iter_corr.iter_fb_s4.1", *checkpoints]
    if (master["wave"] != g49._WAVE or master["version"] != g49._VERSION or master["active"] is not True
            or master.get("installed") is not True or master.get("g39_compat") is not True
            or type(master.get("refs")) is not int or master["refs"] != 1
            or master["enable_bank"] is not banked or master["levers"] != {}
            or master["stack"] != providers or master["checkpoints"] != checkpoints
            or base["waves"] != [*master["stack"], g49._WAVE] or fast["waves"] != [*base["waves"], _WAVE]):
        raise RuntimeError("incorrect G49 baseline order or checkpoints")
    for name, row, levers in (("baseline", base, ()), (variant, fast, selected)):
        times, losses = row["step_ms"], row[_LOSSES]
        if (not isinstance(times, list) or len(times) != iters or not all(_finite(t) and t > 0 for t in times)
                or not isinstance(losses, list) or len(losses) != count or not all(map(_finite, losses))
                or not _finite(row.get("ms_per_step")) or row["ms_per_step"] != statistics.mean(times)
                or not _finite(row["median_ms_per_step"])
                or not _finite(row["peak_alloc_GiB"]) or row["peak_alloc_GiB"] <= 0
                or row["median_ms_per_step"] != statistics.median(times)):
            raise RuntimeError(f"invalid {name} training trace")
        expected = _expected_hits(warmup, iters, levers)
        if (type(row.get("graph_breaks")) is not int or row["graph_breaks"] != 0
                or type(row.get("unique_graphs")) is not int or row["unique_graphs"] <= 0):
            raise RuntimeError(f"invalid {name} graph evidence")
        if (row["variant"] != name or row["levers"] != list(levers)
                or row["deterministic_algorithms"] is not False
                or row["g42_hits"] != 2 * count
                or row["g45_kernel_hits"] != dict.fromkeys(g45._FAST, 4 * count)
                or row["kernel_hits"] != expected or row["hits"] != sum(expected.values())
                or any(type(v) is not int for v in (row["hits"], row["g42_hits"],
                                                    *row["g45_kernel_hits"].values(), *row["kernel_hits"].values()))):
            raise RuntimeError(f"unexpected {name} dispatch for {arm}: {row['kernel_hits']} expected {expected}")
    deltas = [abs(a - b) for a, b in zip(base[_LOSSES], fast[_LOSSES], strict=True)]
    delta = max(deltas)
    if variant == "g46" and "g24" not in selected and (deltas[0] > _LIMIT or (count > 1 and deltas[1] > _LIMIT)):
        raise RuntimeError(f"{arm} step0/1 loss delta {deltas[0]}/{deltas[1] if count > 1 else None} exceeds {_LIMIT}")
    b, f = base["median_ms_per_step"], fast["median_ms_per_step"]
    return dict(baseline=base, g46=fast, max_abs_loss_delta=delta, exact_loss=delta == 0.,
                step0_abs_loss_delta=deltas[0], step1_abs_loss_delta=deltas[1] if count > 1 else None,
                per_step_abs_loss_delta=deltas, within_loss_limit=delta <= _LIMIT,
                delta_ms_median=f - b, speedup=b / f, saved_GiB=base["peak_alloc_GiB"] - fast["peak_alloc_GiB"])


def _run(arm, variant, args):
    cmd = [sys.executable, "-B", str(_MODULE), "--worker", arm, "--variant", variant,
           "--warmup", str(args.warmup), "--iters", str(args.iters)]
    if args.enable_g24:
        cmd.append("--enable-g24")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TRITON_DEFAULT_FP_FUSION="1")
    results = []
    with subprocess.Popen(cmd, cwd=_WORK, env=env, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            if line.startswith("G46_RESULT "):
                results.append(json.loads(line.split(" ", 1)[1]))
            else:
                print(line, end="", flush=True)
        if proc.wait() or len(results) != 1:
            raise RuntimeError(f"worker failed for {arm} {variant}")
    return results[0]


def _orders(variant):
    return (("arms", ["baseline", variant]), ("reverse_order_checks", [variant, "baseline"]))


def _metadata(args, variant):
    selected = _selection(variant, args.enable_g24)
    return dict(wave=_WAVE, version=_VERSION, source=str(_SRC), source_commit=_COMMIT[:7], source_revision=_COMMIT,
                baseline_commit=_BASELINE_COMMIT, baseline_wave=g49._WAVE, baseline_version=g49._VERSION,
                files_sha256=_verify(), stale_sections=[], hw=1024, frames=16, mbs=2, ga=2, gpu_index=1,
                chunk_carry_len={a: int(g49._spec(a)["chunk_carry_len"]) for a in _ARMS},
                warmup=args.warmup, iters=args.iters, variant=variant,
                levers=list(selected), loss_limit=_LIMIT, enable_g24="g24" in selected)


def _loss_summary(report):
    pairs = [pair for section, _ in _orders(report["variant"]) for pair in report[section].values()]
    return dict(max_abs_loss_delta=max(pair["max_abs_loss_delta"] for pair in pairs),
                max_step0_abs_loss_delta=max(pair["step0_abs_loss_delta"] for pair in pairs),
                max_step1_abs_loss_delta=max((pair["step1_abs_loss_delta"] for pair in pairs
                                              if pair["step1_abs_loss_delta"] is not None), default=None))


# Number of distinct PTX specializations exercised by the GPU suite. This
# includes both layouts, both residual paths and both temporal shifts.
_KERNELS = {
    "_g26_exact_guard_and_kvpad_partials_kernel": 2,
    "_g26_finalize_do_scales_and_guard_kernel": 1,
    "_g26_fixup_sub88_dq_rows_kernel": 1,
    "_g26_add_rmsnorm_fwd_kernel": 2,
    "_g26_asymkv_pool_fwd_kernel": 1,
    "_g26_rmsnorm_asymkv_unpool_dsum_bwd_kernel": 2,
    "_g26_reduce_dw_parts_kernel": 1,
    "_q3_crms_bhl_kernel": 1,
    "_g26_dw1d_qk_bwd_kernel": 2,
    "_g26_dw1d_v_bwd_kernel": 2,
    "_g26_dw2d_bwd_fused_kernel": 1,
    "_g24_conv_kernel": 2,
    "_g24_dk_kernel": 1,
}


def audit_sm103a():
    """Reassemble the actual specializations loaded in the fresh GPU1 test process."""
    g42._gpu()
    rows = []
    with patch.object(g45, "_WORK", _WORK):
        for name in _KERNELS:
            provider = next(p for p in (g26a, g26b, g24, hyena_nd) if hasattr(p, name))
            cache = getattr(provider, name).device_caches[torch.cuda.current_device()][0]
            for binary in cache.values():
                if name == "_q3_crms_bhl_kernel" and binary.src.signature["z_ptr"] != "*bf16":
                    continue  # The FP32 reference also calls this shared kernel.
                if binary.n_spills or not binary.metadata.enable_fp_fusion:
                    raise RuntimeError(f"unexpected GPU1 binary for {name}")
                rows.append(g45._audit_ptx(binary.asm["ptx"], name))
    _validate_audit(rows)
    return rows


def _validate_audit(rows):
    if (not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("kernel"), str) for r in rows)
            or Counter(r.get("kernel") for r in rows) != _KERNELS):
        raise RuntimeError("incomplete SM103a audit")
    seen = set()
    zero = ("stack", "spill_stores", "spill_loads")
    for row in rows:
        digest = row.get("ptx_sha256")
        modes = row.get("by_mode")
        if (row.get("target") != "sm_103a" or not isinstance(digest, str)
                or not re.fullmatch("[0-9a-f]{64}", digest) or digest in seen
                or not isinstance(modes, dict) or modes.keys() != g42._MODES.keys()
                or any(type(row.get(k)) is not int or row[k] for k in zero)
                or row.get("spill_bytes_by_mode") != dict.fromkeys(g42._MODES, 0)
                or any(type(v) is not int for v in row["spill_bytes_by_mode"].values())):
            raise RuntimeError("invalid SM103a audit")
        seen.add(digest)
        for mode, stats in modes.items():
            if (not isinstance(stats, dict) or type(stats.get("registers")) is not int
                    or not 0 < stats["registers"] <= 255
                    or any(type(stats.get(k)) is not int or stats[k] for k in zero)):
                raise RuntimeError(f"invalid SM103a spill evidence for {mode}")
        if row.get("registers_by_mode") != {m: s["registers"] for m, s in modes.items()}:
            raise RuntimeError("inconsistent SM103a registers")


def _pytest(tree, *, gpu_report=None, regression=False):
    paths = (tree, tree.parent, _MODULE.parents[2], _TESTS.parent)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)),
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", TRITON_DEFAULT_FP_FUSION="1")
    if gpu_report is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("G46_GPU_REPORT", None)
    else:
        env["G46_GPU_REPORT"] = str(gpu_report)
    if regression:
        cmd = ["-c", f"import {_TESTS.stem} as t; raise SystemExit(t._regression())"]
    else:
        cmd = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", str(_TESTS)]
    proc = subprocess.run([sys.executable, "-B", *cmd], env=env, cwd=_WORK, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    count = re.search(r"^(\d+ passed(?:, \d+ (?:skipped|deselected))?)(?:, \d+ warnings?)? in ", proc.stdout, re.M)
    if proc.returncode or not count or (gpu_report is not None and "skipped" in count[1]):
        raise RuntimeError(f"pytest failed for {tree}\n{proc.stdout[-6000:]}")
    return count[1]


def _test_evidence():
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = {f"pytest_cpu_{name}": pool.submit(_pytest, tree) for name, tree in g49._TREES.items()}
        runs["pytest_cpu_pr2f_g46"] = pool.submit(_pytest, _SRC, regression=True)
        result = {key: run.result() for key, run in runs.items()}
    with tempfile.TemporaryDirectory(dir=_WORK) as directory:
        path = Path(directory) / "gpu1.json"
        result["pytest_gpu1_pr2f"] = _pytest(_SRC, gpu_report=path)
        result.update(json.loads(path.read_text()))
    return result


_NORM = ("total", "q", "k", "v", "dx", "dnorm", "dwq", "dwk", "dwv")
_PREFFT = ("z", "v", "dx_q", "dx_k", "dx_v", "dw_spatial", "dw_temporal", "dw_norm")
_GRADIENTS = {
    "g26a_blhd": (("out", "dq", "dk", "dv"), .08),
    "g26a_bhld": (("out", "dq", "dk", "dv"), .08),
    "g26a_pending": ((*_NORM, "dres"), .02),
    "g26a_no_pending": (_NORM, .02),
    "g26b_causal": (_PREFFT, .025),
    "g26b_noncausal": (_PREFFT, .025),
    "g24": (("out", "dx", "dk", "dshortcut"), .02),
}
_CUTOFFS = {"packed_k1": (1, 2, 3), "packed_k3": (1, 2, 3), "g26b": (8,)}


def _check_errors(errors, names, limit):
    if (not isinstance(errors, dict) or errors.keys() != set(names)
            or not all(_finite(v) and 0 <= v < limit for v in errors.values())):
        raise RuntimeError(f"invalid GPU1 gradient errors for {names}")


def _validate_evidence(report):
    # The pinned v3 suite has nine GPU-only cases and 37 cross-tree cases.
    expected = {f"pytest_cpu_{k}": "37 passed, 58 skipped" for k in g49._TREES}
    expected.update(pytest_cpu_pr2f="86 passed, 9 skipped", pytest_cpu_pr2f_g46="230 passed, 1 deselected",
                    pytest_gpu1_pr2f="95 passed")
    if any(report.get(k) != v for k, v in expected.items()):
        raise RuntimeError("incomplete pytest evidence")

    gradients = report.get("gpu1_gradients")
    if (report.get("gpu1_device") != report["gpu"] or not isinstance(gradients, dict)
            or gradients.keys() != _GRADIENTS.keys() or not all(isinstance(v, dict) for v in gradients.values())):
        raise RuntimeError("incomplete GPU1 gradient evidence")
    for case, (names, limit) in _GRADIENTS.items():
        row = gradients[case]
        _check_errors(row.get("fp32_rel_l2"), names, limit)
        if case in ("g26a_blhd", "g26a_bhld"):
            _check_errors(row.get("native_rel_l2"), ("dq", "dk", "dv"), 5e-5)
            if (row["fp32_rel_l2"]["out"] >= .06 or row["native_rel_l2"]["dk"] or row["native_rel_l2"]["dv"]
                    or type(row.get("dq_changed")) is not int
                    or not 0 <= row["dq_changed"] <= 2 * 16 * 65544 * 128 // 1000
                    or not _finite(row.get("ds_amax")) or row["ds_amax"] <= 0 or row.get("guarded_ds_amax") != 1.25):
                raise RuntimeError("invalid GPU1 pad128 parity")
        elif case.startswith("g26b"):
            _check_errors(row.get("native_rel_l2"), names, 1e-4)
            _check_errors(row.get("native_fp32_rel_l2"), names, limit)
            if any(row["fp32_rel_l2"][k] > 1.5 * row["native_fp32_rel_l2"][k] + 2e-6 for k in names):
                raise RuntimeError("invalid GPU1 pre-FFT parity")

    causal = report.get("gpu1_causality")
    if not isinstance(causal, dict) or causal.keys() != _CUTOFFS.keys():
        raise RuntimeError("incomplete GPU1 causality evidence")
    for key, cutoffs in _CUTOFFS.items():
        rows = causal[key]
        if (not isinstance(rows, list) or len(rows) != len(cutoffs)
                or any(not isinstance(row, dict) or type(row.get("cutoff")) is not int or row["cutoff"] != end
                       or any(not _finite(row.get(k)) or row[k] != 0
                              for k in ("future_grad_max_abs", "prefix_delta_max_abs"))
                       for end, row in zip(cutoffs, rows, strict=True))):
            raise RuntimeError(f"invalid GPU1 causality for {key}")
    _validate_audit(report.get("audit_sm103a"))


def _validate(report):
    variant = report["variant"]
    opt_in = "g24" in report["levers"]
    args = argparse.Namespace(enable_g24=opt_in, warmup=report["warmup"], iters=report["iters"])
    metadata = _metadata(args, variant)
    if (variant == "baseline" or any(report.get(k) != v for k, v in metadata.items())
            or not isinstance(report.get("gpu"), str) or "GB300" not in report["gpu"]
            or report.get("enable_g24") is not opt_in
            or type(args.warmup) is not int or type(args.iters) is not int or args.warmup < 0 or args.iters < 1
            or (variant == "g46" and (args.warmup, args.iters) != (6, 6))):
        raise RuntimeError("stale G46 report")
    if variant == "g46":
        _validate_evidence(report)
    for section, order in _orders(variant):
        if set(report[section]) != set(_ARMS):
            raise RuntimeError("incomplete benchmark")
        for arm, pair in report[section].items():
            expected = _compare(arm, pair["baseline"], pair["g46"], args.warmup, args.iters,
                                variant=variant, enable_g24=opt_in)
            if (pair != dict(order=order, **expected) or pair["baseline"]["gpu"] != report["gpu"]
                    or pair["baseline"]["files_sha256"] != metadata["files_sha256"]):
                raise RuntimeError("invalid pair provenance")
    if any(k not in report or report[k] != v for k, v in _loss_summary(report).items()):
        raise RuntimeError("incorrect loss summary")


def _bench(args, variant="g46"):
    report = dict(_metadata(args, variant), gpu=g42._gpu())
    if variant == "g46":
        report.update(_test_evidence())
        _validate_evidence(report)
        print("CPU suites, GPU1 parity, causality and SM103a audits passed", flush=True)
    for section, order in _orders(variant):
        report[section] = {}
        for arm in _ARMS:
            rows = {name: _run(arm, name, args) for name in order}
            pair = _compare(arm, rows["baseline"], rows[variant], args.warmup, args.iters,
                            variant=variant, enable_g24=args.enable_g24)
            report[section][arm] = dict(order=order, **pair)
            print(section, arm, variant, pair["delta_ms_median"], pair["step0_abs_loss_delta"],
                  pair["step1_abs_loss_delta"], pair["max_abs_loss_delta"], flush=True)
    report.update(_loss_summary(report))
    _validate(report)
    output = _OUTPUT if variant == "g46" and not args.enable_g24 else _WORK / f"{variant}_pilot.json"
    stage = _WORK / ("new_" + output.name)
    stage.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    _validate(json.loads(stage.read_text()))
    stage.replace(output)
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--bench", "--ab", action="store_true")
    modes.add_argument("--pilot", nargs="?", choices=(*_LEVERS, "all"), const="all")
    modes.add_argument("--worker", choices=_ARMS, help=argparse.SUPPRESS)
    parser.add_argument("--enable-g24", "--enable-g24a1", "--enable-g24-fft", "--enable-g24-tc-fft", action="store_true")
    parser.add_argument("--variant", choices=("baseline", "g46", *_LEVERS), help=argparse.SUPPRESS)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--iters", type=int, default=6)
    args = parser.parse_args()
    if bool(args.variant) != bool(args.worker):
        parser.error("--worker and --variant must be supplied together")
    if args.warmup < 0 or args.iters <= 0 or (args.bench and (args.warmup, args.iters) != (6, 6)):
        parser.error("use six warmups and six measured steps for --bench")
    _WORK.mkdir(exist_ok=True, parents=True)
    if args.worker:
        print("G46_RESULT " + json.dumps(_worker(args), allow_nan=False), flush=True)
    elif args.bench:
        _bench(args)
    else:
        pilots = _LEVERS if args.enable_g24 else _DEFAULT
        for lever in (pilots if args.pilot == "all" else (args.pilot,)):
            _bench(args, lever)


if __name__ == "__main__":
    main()
