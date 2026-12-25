"""G63B-PR2I-G62-128M-O1-CUDAGraph-FPS-SM103 v3.

Put the patched PR-2K src on PYTHONPATH or use the cached mirror.
Run the benchmark with --bench --warmup 32 --iters 128.

    with build_pr2i_128m_o1_cudagraph_streamer(student.eval()) as stream:
        prompt_output = stream.reset(rgb0, mask0)
        output = stream.step(rgb1)
        saved = output["mask_logits"].clone()

One model (explicit in-place swaps between videos), device, CUDA stream and geometry per instance. Inputs
are normalized RGB [1,3,H,W], with [1,K,H,W] masks. K=1 or 2 independently
conditioned objects run along the batch axis. Outputs are borrowed until
the next call, with shapes [1,1,K,H,W] and [1,1,K]. First reset prepares
all CUDA graphs including the short prefixes. State is bounded at 16 slots.
With share_video_stem=True, K=2 lanes reuse the same T=1 RGB features.
For serial K=1 objects, wrap the video in video_stem_scope(capacity) and
pass the same absolute frame_idx to reset/step for identical normalized RGB.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from copy import copy, deepcopy
from functools import wraps
import gc
import hashlib
import importlib.util
from itertools import count
import json
import math
from numbers import Real
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from types import MethodType
from unittest.mock import patch
import weakref

import torch

_WAVE = "G63B-PR2I-G62-128M-O1-CUDAGraph-FPS-SM103"
_VERSION = "v3"
_COMMIT = "b920b5e87d2b0d5c9c77d8aea907c2b636063322"
_MODULE = Path(__file__).resolve()
_TESTS = _MODULE.parent / "tests" / ("test_" + _MODULE.name)
_REPO = _MODULE.parents[2]
_ROOT = _REPO.parent
_WORK = _ROOT / "cache/tmp_g72a"
_SRC = _ROOT / "cache/walnut_pr2k_src/src"
BENCH_JSON = _ROOT / "walnut_h4k4_runs/g63b_pr2i_g62_128m_o1_cudagraph_fps_gb300_bench.json"
_PRESET = "corrgdn2_2h2g4a_asym_mfbank_fast2tap_v2_slimb_hprefp8_ic2_2048_l8"
_SEED = 6362
_MAX_POLICY_INT = 1 << 24  # FP32 represents every integer through this value.
_LOGITS = ("mask_logits", "occ_logits", "qm_coarse_logits")
_ABLATION_KEYS = ("qm_refiner.absent_null_sink", "blocks.5.mixer.occ_freeze_scale", "blocks.5.mixer.occ_freeze_bias")
_ABLATION_ATTRS = tuple(name.rsplit(".", 1)[1] for name in _ABLATION_KEYS)
_FACTORY_LOCK = threading.Lock()
_EVAL_LOCK = threading.Lock()
_EVAL_SEQ = count()
_TARGETS = {512: (250, 4.), 1024: (100, 10.)}
FULL_CONTROLLER = dict(protect_recent=0, kv_policy="transformed_age_qual", quality_mode="occ_fg_conf",
                       min_commit_qual=0.12, qm_prompt_alpha=0.0625, qm_vis_gate=True,
                       ic2_dyn_decay=0.94, ic2_slot_aligned=True, mf_delayed_rel=True,
                       pool_kv=True, zero_copy_kv=True)

if __name__ == "__main__":
    sys.path.insert(0, str(_REPO))
    if importlib.util.find_spec("second_opt") is None:
        sys.path.insert(0, str(_SRC))

from gb300_speedup_lab.walnut_h4k4_lab import g62_pr2i_stage3_realsoup_repin_sm103 as g62

SOUP7 = g62.SOUP7
_sha = g62.g57._sha


def _verify(allow_live_repo=True):
    if g62._VERSION != "v1" or g62._COMMIT != _COMMIT:
        raise RuntimeError("requires G62 v1 for PR-2I")
    g62.verify_pr2i_stage3_hashes(_COMMIT, allow_live_repo=allow_live_repo)
    return g62.g57._source()


def _provider():
    from gb300_speedup_lab.walnut_h4k4_lab import g28_128m_o1_stream_sm103 as g28
    return g28


def _eval_path(root):
    path = root.parent / "results_vos/eval_vos_streaming.py"
    g62.g57.g55._check_digest("PR-2I evaluator", path,
                              "5770aa780eaa3d3cb1e9efdd30f77078660c4b641cfb8a926ad8e0192905903c")
    return path


def files_sha256(checkpoint=SOUP7):
    """Include all PR-2I sources, G62's providers and the actual inference stack."""
    root = _verify()
    hashes = g62.files_sha256(checkpoint)
    hashes["g62"] = hashes.pop("module")
    hashes["g62_tests"] = hashes.pop("tests")
    g51, _, g53, _ = g62.g57._providers()
    paths = dict(module=_MODULE, tests=_TESTS, eval_vos_streaming=_eval_path(root),
                 g28=Path(_provider().__file__), g51=Path(g51.__file__), g53=Path(g53.__file__),
                 g46=Path(g51.g46.__file__), g49=Path(g51.g49.__file__))
    for name in ("stateful_streaming_128m", "phase7_128m_online_distill",
                 "alf_and_query_mask_dropin", "looped_moe_128m", "ptx_barrier_scan"):
        paths[name] = _MODULE.with_name(name + ".py")
    hashes.update({key: _sha(p) for key, p in paths.items()})
    return hashes


def _dustbin_settings(scale_norm_dustbin, dustbin_ref_tokens):
    if type(scale_norm_dustbin) is not bool:
        raise ValueError("scale_norm_dustbin must be a bool")
    if type(dustbin_ref_tokens) is not int or not 1 <= dustbin_ref_tokens <= _MAX_POLICY_INT:
        raise ValueError(f"dustbin_ref_tokens must be a positive integer <= {_MAX_POLICY_INT}")
    return dict(scale_norm_dustbin=scale_norm_dustbin, dustbin_ref_tokens=dustbin_ref_tokens)


def _module_dustbin(obj):
    return _dustbin_settings(getattr(obj, "scale_norm_dustbin", False),
                             getattr(obj, "dustbin_ref_tokens", 1024))


def _effective_dustbin_policy(student):
    """Record effective PR-2K settings, including any per-module overrides."""
    base = _module_dustbin(student.config)
    overrides = {name: settings for name, m in student.named_modules()
                 if hasattr(m, "scale_norm_dustbin") and (settings := _module_dustbin(m)) != base}
    return dict(base, overrides=overrides) if overrides else base


# G65's export hook uses this name.
_dustbin_policy = _effective_dustbin_policy


def _validated_policy(policy, label, fields, validate):
    """Copy the exact G65 schema, rejecting coercions and redundant overrides."""

    def settings(value):
        if not isinstance(value, Mapping) or value.keys() != fields:
            raise ValueError(f"invalid {label} settings")
        return validate(**value)

    if not isinstance(policy, Mapping) or policy.keys() - fields - {"overrides"}:
        raise ValueError(f"invalid checkpoint {label} policy")
    base = settings({k: policy[k] for k in fields if k in policy})
    if "overrides" not in policy:
        return base
    overrides = policy["overrides"]
    if not isinstance(overrides, Mapping) or not overrides:
        raise ValueError(f"invalid {label} overrides")
    checked = {}
    for name, value in overrides.items():
        if not isinstance(name, str) or not name or (setting := settings(value)) == base:
            raise ValueError(f"invalid {label} override")
        checked[name] = setting
    return dict(base, overrides=checked)


def _validated_dustbin(policy):
    return _validated_policy(policy, "dustbin", {"scale_norm_dustbin", "dustbin_ref_tokens"}, _dustbin_settings)


def _checkpoint_policy(payload, state, key, validate):
    """Read the selected state before the evaluator copies it to a plain dict."""
    metadata = getattr(state, "_metadata", {})
    if not isinstance(metadata, Mapping) or not isinstance(metadata.get("", {}), Mapping):
        raise ValueError(f"invalid state_dict {key} metadata")
    root = metadata.get("", {})
    tag, field = "g65_" + key, key + "_policy"
    policy = validate(root[tag]) if tag in root else None
    if field in payload:
        declared = validate(payload[field])
        if policy is not None and declared != policy:
            raise ValueError(f"conflicting checkpoint {key} policy")
        policy = declared
    return policy


def _checkpoint_dustbin(payload, state):
    policy = _checkpoint_policy(payload, state, "dustbin", _validated_dustbin)
    config = payload.get("model_config")
    if config is not None:
        if not isinstance(config, Mapping):
            raise ValueError("expected a model_config mapping")
        base = _dustbin_settings(config.get("scale_norm_dustbin", False), config.get("dustbin_ref_tokens", 1024))
        if policy is not None and any(policy[k] != base[k] for k in base if k in config):
            raise ValueError("model_config conflicts with dustbin policy")
    return policy


def _check_dustbin(model, policy):
    if policy is not None and _effective_dustbin_policy(model) != policy:
        raise RuntimeError("model differs from serialized dustbin policy")


def _restore_dustbin(model, policy):
    if policy is None:
        return
    modules = {name: mod for name, mod in model.named_modules() if hasattr(mod, "scale_norm_dustbin")}
    overrides = policy.get("overrides", {})
    unknown = overrides.keys() - modules.keys()
    if unknown:
        raise ValueError(f"unknown dustbin override: {sorted(unknown)}")
    for name, owner in (("", model.config), *modules.items()):
        settings = overrides.get(name, policy)
        owner.scale_norm_dustbin = settings["scale_norm_dustbin"]
        owner.dustbin_ref_tokens = settings["dustbin_ref_tokens"]
    _check_dustbin(model, policy)


def _u1_rope_settings(fov_norm_rope, rope_ref_hw):
    if type(fov_norm_rope) is not bool:
        raise ValueError("fov_norm_rope must be a bool")
    if rope_ref_hw is not None:
        if (type(rope_ref_hw) not in (tuple, list) or len(rope_ref_hw) != 2
                or any(type(n) is not int or not 1 <= n <= _MAX_POLICY_INT for n in rope_ref_hw)):
            raise ValueError(f"rope_ref_hw must be a pair of positive integers <= {_MAX_POLICY_INT} or None")
        rope_ref_hw = list(rope_ref_hw)
    return dict(fov_norm_rope=fov_norm_rope, rope_ref_hw=rope_ref_hw)


def _matches_rope_ref(current, ref):
    # Called only for mutable or rebound pairs. Check exact types before
    # equality so bools, floats and tensors cannot pass as integers.
    return (ref is not None and (type(current) is tuple or type(current) is list)
            and len(current) == 2 and type(current[0]) is int and type(current[1]) is int
            and current[0] == ref[0] and current[1] == ref[1])


def _is_rope_mixer(mixer):
    return (callable(getattr(mixer, "set_fov_norm_rope", None))
            or (hasattr(mixer, "_fov_norm_rope") and hasattr(mixer, "_rope_ref_hw")))


def _rope_mixers(model):
    for name, mixer in model.named_modules():
        if _is_rope_mixer(mixer):
            yield name, mixer


_MISSING = object()


def _rope_flag(mixer, name):
    flag = getattr(mixer, name, _MISSING)
    if flag is not _MISSING and type(flag) is not bool:
        raise ValueError(f"{name} must be a bool when present")
    return flag


def _policy_owners(student):
    """Pin every link from the student to a graph-baked policy owner."""
    links = {}
    rope, dustbin = [], []
    cfg = student.config
    if hasattr(cfg, "scale_norm_dustbin"):
        dustbin.append((cfg, cfg.scale_norm_dustbin, cfg.dustbin_ref_tokens))
    for name, module in student.named_modules(remove_duplicate=False):
        is_rope = _is_rope_mixer(module)
        if is_rope:
            ref = module._rope_ref_hw
            rope.append((module, module._fov_norm_rope, None if ref is None else tuple(ref),
                         _rope_flag(module, "use_3d_rope"), _rope_flag(module, "use_2d_rope")))
        if hasattr(module, "scale_norm_dustbin"):
            dustbin.append((module, module.scale_norm_dustbin, module.dustbin_ref_tokens))
        elif not is_rope:
            continue
        # Keep ModuleList indices as registration keys. blocks[idx] would
        # convert each index back to a string on every replay.
        # The blocks container and its length are checked separately.
        while name and name != "blocks" and name not in links:
            path, _, attr = name.rpartition(".")
            parent = student.get_submodule(path) if path else None
            links[name] = (parent, attr, module, "u1_rope" if is_rope else "dustbin")
            name, module = path, parent
    return tuple(links.values()), tuple(rope), tuple(dustbin)


def _effective_u1_rope_policy(model):
    """Read live mixer state. The construction config does not track PR-2K setter calls."""
    settings = {name: _u1_rope_settings(m._fov_norm_rope, m._rope_ref_hw)
                for name, m in _rope_mixers(model)}
    if not settings:
        return None
    # Prefer the most common settings (first in module order on ties). A
    # serialized policy may designate a minority group as its base.
    values = list(settings.values())
    preferred = getattr(model, "_g63b_u1_base", None)
    base = next((value for value in values if value == preferred), None)
    if base is None:
        base = max(values, key=values.count)
    overrides = {name: value for name, value in settings.items() if value != base}
    return dict(base, overrides=overrides) if overrides else base


_u1_rope_policy = _effective_u1_rope_policy


def _validated_u1_rope(policy):
    return _validated_policy(policy, "u1_rope", {"fov_norm_rope", "rope_ref_hw"}, _u1_rope_settings)


def _checkpoint_u1_rope(payload, state):
    return _checkpoint_policy(payload, state, "u1_rope", _validated_u1_rope)


def _check_u1_rope(model, policy):
    if policy is not None and _effective_u1_rope_policy(model) != policy:
        raise RuntimeError("model differs from serialized u1_rope policy")


def _restore_u1_rope(model, policy):
    if policy is None:
        return
    policy = _validated_u1_rope(policy)
    modules = dict(_rope_mixers(model))
    overrides = policy.get("overrides", {})
    unknown = overrides.keys() - modules.keys()
    if unknown:
        raise ValueError(f"unknown u1_rope override: {sorted(unknown)}")
    if not modules or len(overrides) == len(modules):
        raise ValueError("no mixer uses the u1_rope base settings")
    for name, mixer in modules.items():
        settings = overrides.get(name, policy)
        enabled, ref = settings["fov_norm_rope"], settings["rope_ref_hw"]
        if ref is None:
            # PR-2K interprets None as keep/infer. Refresh unscaled tables
            # first, then restore the exact no-reference state.
            mixer.set_fov_norm_rope(False, ref_hw=None)
            mixer._rope_ref_hw = None
            mixer._fov_norm_rope = enabled
        else:
            mixer.set_fov_norm_rope(enabled, ref_hw=tuple(ref))
    if overrides:
        model._g63b_u1_base = _u1_rope_settings(policy["fov_norm_rope"], policy["rope_ref_hw"])
    _check_u1_rope(model, policy)


def apply_u1_rope_and_dustbin_policy(model, *, u1_ref_hw=None, scale_norm_dustbin=None, dustbin_ref_tokens=None):
    """Apply explicit model-wide overrides before packing or capturing a stream."""
    rope = _u1_rope_settings(True, u1_ref_hw) if u1_ref_hw is not None else None
    dustbin = None
    if scale_norm_dustbin is not None or dustbin_ref_tokens is not None:
        dustbin = _dustbin_settings(
            True if scale_norm_dustbin is None else scale_norm_dustbin,
            model.config.dustbin_ref_tokens if dustbin_ref_tokens is None else dustbin_ref_tokens)
    if rope is not None:
        from second_opt.vos.attention_3d import set_fov_norm_rope

        set_fov_norm_rope(model, True, ref_hw=tuple(rope["rope_ref_hw"]))
        _check_u1_rope(model, rope)
    if dustbin is not None:
        _restore_dustbin(model, dustbin)


def _sink_attention(qm, queries, keys, values, coarse):
    return _provider()._g28b2_qm_sink_cross_attn(qm, queries, keys, values, coarse)


def _register_sink_attention():
    _provider().register_approved_qm_sink_attn(_sink_attention)


_register_sink_attention()


def _validate_ablation_value(t, name, d_q=256, *, device=None):
    shapes = ((d_q,),) if name == _ABLATION_KEYS[0] else ((), (1,))
    if (not torch.is_tensor(t) or t.layout != torch.strided or t.is_meta or not t.is_floating_point()
            or t.shape not in shapes or (device is not None and t.device != device)):
        raise ValueError(f"{name} must be a finite floating tensor with shape in {shapes} on the model device")
    _provider()._validate_ablation_tensor(t, name)


def _validate_ablation_state(state, d_q=256):
    sink, scale, bias = _ABLATION_KEYS
    if (scale in state) != (bias in state):
        raise ValueError(f"{scale} and {bias} must be supplied together")
    for name in _ABLATION_KEYS:
        if name in state:
            _validate_ablation_value(state[name], name, d_q)


def _sink_lr_scale(qm, metadata=None):
    token = getattr(qm, "absent_null_sink", None)
    default = getattr(qm, "_g65_absent_null_sink_lr_scale", getattr(token, "_lr_scale", 1.))
    scale = (metadata or {}).get("qm_absent_null_sink_lr_scale", default)
    if isinstance(scale, bool) or not isinstance(scale, Real) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("qm_absent_null_sink_lr_scale must be finite and > 0")
    return float(scale)


def _tag_sink(qm, scale):
    # Parameter attributes alone do not survive deepcopy or assign=True.
    qm._g65_absent_null_sink_lr_scale = scale
    token = qm.absent_null_sink
    token._no_weight_decay = token._g65_ablation_param = True
    token._lr_scale = token._muon_lr_scale = scale


def _validate_freeze_lr_scale_value(scale):
    if isinstance(scale, bool) or not isinstance(scale, Real) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("gdn2_l5_occ_freeze_lr_scale must be finite and > 0")
    return float(scale)


def _freeze_lr_scale(mixer, metadata=None, *, default=None):
    if metadata is not None and "gdn2_l5_occ_freeze_lr_scale" in metadata:
        return _validate_freeze_lr_scale_value(metadata["gdn2_l5_occ_freeze_lr_scale"])
    if default is not None:
        return _validate_freeze_lr_scale_value(default)
    seen = []
    if mixer is not None and hasattr(mixer, "_g65_occ_freeze_lr_scale"):
        seen.append(_validate_freeze_lr_scale_value(mixer._g65_occ_freeze_lr_scale))
    for name in _ABLATION_ATTRS[1:]:
        param = getattr(mixer, name, None)
        if param is not None:
            for attr in ("_lr_scale", "_muon_lr_scale"):
                if hasattr(param, attr):
                    seen.append(_validate_freeze_lr_scale_value(getattr(param, attr)))
    if seen and any(v != seen[0] for v in seen[1:]):
        raise ValueError("inconsistent gdn2_l5_occ_freeze_lr_scale across occ_freeze tags")
    return seen[0] if seen else 1.


def _tag_freeze(mixer, scale):
    scale = _validate_freeze_lr_scale_value(scale)
    # Parameter attributes alone do not survive deepcopy or assign=True.
    mixer._g65_occ_freeze_lr_scale = scale
    for name in _ABLATION_ATTRS[1:]:
        param = getattr(mixer, name)
        param._no_weight_decay = param._g65_ablation_param = True
        param._lr_scale = param._muon_lr_scale = scale


def _validate_state_schema(state, expected, label):
    """Check source weights before strict loading can cast or reshape them."""
    if state.keys() != expected.keys():
        raise ValueError(f"{label} keys differ from model state")
    sink = _ABLATION_KEYS[0]
    _validate_ablation_state(state, expected[sink].numel() if sink in expected else 256)
    for name, template in expected.items():
        if name in _ABLATION_KEYS:
            continue
        t = state[name]
        if (not torch.is_tensor(t) or t.layout != torch.strided or t.is_meta
                or t._is_zerotensor() or t.is_inference()):
            raise ValueError(f"{label}.{name} must be a materialized non-inference tensor")
        if t.shape != template.shape or t.is_floating_point() != template.is_floating_point():
            raise ValueError(f"{label}.{name} expected shape {tuple(template.shape)} and dtype family "
                             f"of {template.dtype}, got {tuple(t.shape)} and {t.dtype}")
        if template.is_floating_point() and (
                not t.isfinite().all() or not t.to(dtype=template.dtype).isfinite().all()):
            raise ValueError(f"nonfinite checkpoint weight at {label}.{name}")


def _check_ablation_weights(state, model, label):
    actual = model.state_dict()
    for name in _ABLATION_KEYS:
        if name in state and (name not in actual or not _bitwise(state[name], actual[name].to(state[name].device))):
            raise RuntimeError(f"{label} changed ablation weight {name}")


def _checkpoint_ablations(state):
    # Leave a lone scale or bias unexpected for strict load and the tensor audit.
    sink, has_scale, has_bias = (key in state for key in _ABLATION_KEYS)
    return dict(qm_absent_null_sink=sink, gdn2_l5_soft_occ_freeze=has_scale and has_bias)


def _ablation_parts(model):
    blocks = getattr(model, "blocks", ())
    block = blocks[5] if len(blocks) > 5 else None
    return getattr(model, "qm_refiner", None), block, getattr(block, "mixer", None)


def _model_ablations(model):
    qm, block, mixer = _ablation_parts(model)
    sink = hasattr(qm, "absent_null_sink")
    if sink or (qm is not None and "_cross_attn" in vars(qm)):
        _register_sink_attention()
        if not sink or not _provider()._valid_sink_attention(qm):
            raise RuntimeError("invalid ablations: expected bound absent_null_sink attention")
    freeze = getattr(mixer, "use_occ_freeze", False)
    accepts = getattr(block, "_gdn2_accepts_occ_freeze", False)
    qkv = getattr(block, "_gdn2_qkv_accepts_occ_freeze", False)
    if type(freeze) is not bool or type(accepts) is not bool or type(qkv) is not bool or accepts != freeze:
        raise RuntimeError("invalid ablations: inconsistent occupancy flags")
    flags = dict(qm_absent_null_sink=sink, gdn2_l5_soft_occ_freeze=freeze)
    if sink or freeze:
        state = model.state_dict()
        _validate_ablation_state(state, qm.d_q if sink else 256)
        if _checkpoint_ablations(state) != flags:
            raise RuntimeError("invalid ablations: missing or inactive registrations")
    return flags


def _ablation_snapshot(model):
    qm, block, mixer = _ablation_parts(model)
    flags = (getattr(mixer, "use_occ_freeze", None), getattr(block, "_gdn2_accepts_occ_freeze", None),
             getattr(block, "_gdn2_qkv_accepts_occ_freeze", None))
    mid = getattr(model, "mid_corr_block", None)
    idx = getattr(model, "mid_requery_idx", None)
    # Reject tensor-valued policies before tuple equality could synchronize CUDA.
    if type(idx) is not int or any(f is not None and type(f) is not bool for f in flags):
        raise RuntimeError("student changed, rebuild streamer")
    midpoint = (idx, type(idx), id(mid), id(getattr(mid, "mf_bank", None)))
    tensors = []
    for name, attr, owner in zip(_ABLATION_KEYS, _ABLATION_ATTRS, (qm, mixer, mixer), strict=True):
        t = getattr(owner, attr, None)
        if t is not None:
            if not torch.is_tensor(t) or t.layout != torch.strided or t.is_inference():
                raise RuntimeError("student changed, rebuild streamer")
            tensors.append((name, id(t), t.data_ptr(), t._version, t.shape, t.dtype))
    return (tuple(tensors), tuple((type(f), f) for f in flags), midpoint, _provider()._attention_key(qm))


def _mid_occ_reduce_forward(self, x, prompt_mask, *args, valid_objects=None, **kwargs):
    # Match the PR-2K mem_quality reduction for multi-object GDN2 L5.
    out = type(self).forward(self, x, prompt_mask, *args, valid_objects=valid_objects, **kwargs)
    occ = out.get("occ_logit_mid")
    if occ is not None and prompt_mask.ndim == 4 and prompt_mask.shape[1] > 1:
        b, t = x.shape[0], x.shape[1]
        k = int(prompt_mask.shape[1])
        if occ.shape == (b, t, k):
            occ_k = occ.float().transpose(1, 2)
        elif occ.shape[0] == b * k and occ.numel() == b * k * t:
            occ_k = occ.float().reshape(b, k, t)
        else:
            return out
        if valid_objects is not None:
            weights = valid_objects.to(occ_k).unsqueeze(-1)
            reduced = (occ_k * weights).sum(1) / weights.sum(1).clamp_min(1.)
        else:
            reduced = occ_k.mean(1)
        out = dict(out, occ_logit_mid=reduced)
    return out


_mid_occ_reduce_forward._g65_mid_occ_reduced = True


def _restore_ablations(model, ablations, state=None):
    if state is not None and any(ablations.values()):
        _validate_ablation_state(state, model.qm_refiner.d_q if ablations["qm_absent_null_sink"] else 256)
    if ablations["qm_absent_null_sink"]:
        qm = model.qm_refiner
        scale = _sink_lr_scale(qm, getattr(state, "_metadata", {}).get(""))
        if not hasattr(qm, "absent_null_sink"):
            token = qm.base_queries.new_zeros(qm.d_q)
            if state is not None:
                token = token.to(state[_ABLATION_KEYS[0]].dtype)
            qm.register_parameter("absent_null_sink", torch.nn.Parameter(token))
        _tag_sink(qm, scale)
        _register_sink_attention()
        qm._cross_attn = MethodType(_sink_attention, qm)
    if ablations["gdn2_l5_soft_occ_freeze"]:
        if (len(model.blocks) <= 5 or model.blocks[5].kind != "G"
                or getattr(getattr(model, "mid_corr_block", None), "mf_bank", None) is None):
            raise ValueError("soft freeze requires GDN2 block 5 and midpoint occupancy")
        block = model.blocks[5]
        block._gdn2_accepts_occ_freeze = True
        block._gdn2_qkv_accepts_occ_freeze = True
        mixer = block.mixer
        mid = model.mid_corr_block
        if getattr(mid, "mem_quality", None) is None and not getattr(mid.forward, "_g65_mid_occ_reduced", False):
            mid.forward = MethodType(_mid_occ_reduce_forward, mid)
        mixer.use_occ_freeze = True
        scale = _freeze_lr_scale(mixer, getattr(state, "_metadata", {}).get(""),
                                 default=1. if state is not None else None)
        for name, default in (("occ_freeze_scale", 1.), ("occ_freeze_bias", 0.)):
            param = mixer._parameters.get(name)
            if param is None:
                value = mixer._buffers.get(name)
                if value is None:
                    value = mixer.d_skip.new_tensor(default)
                if state is not None:
                    src = state[f"blocks.5.mixer.{name}"]
                    value = value.to(src.dtype).reshape(src.shape)
                if name in mixer._buffers:
                    delattr(mixer, name)
                param = torch.nn.Parameter(value)
                mixer.register_parameter(name, param)
        _tag_freeze(mixer, scale)
    if any(ablations.values()):
        model._g65_ablations = dict(qm_absent_null_sink=bool(ablations["qm_absent_null_sink"]),
                                   gdn2_l5_soft_occ_freeze=bool(ablations["gdn2_l5_soft_occ_freeze"]))


def _check_ablations(model, ablations):
    actual = _model_ablations(model)
    if actual != ablations:
        raise RuntimeError(f"model ablations {actual} differ from checkpoint {ablations}")


def _select_native(ev, payload, which):
    """Audit all checkpoint containers before selecting raw or EMA weights."""
    from gb300_speedup_lab.walnut_h4k4_lab.run_g63b_certify_128m_ckpt import _state_siblings, _tensor_paths

    if not isinstance(payload, Mapping):
        raise ValueError("expected a checkpoint mapping")
    siblings = _state_siblings(payload)
    for key, sibling in siblings.items():
        if not sibling:
            raise ValueError(f"expected nonempty {key}")
        _validate_ablation_state(sibling)
        if not all(isinstance(k, str) and torch.is_tensor(v) for k, v in sibling.items()):
            raise ValueError(f"{key} must map names to tensors")
    for path in _tensor_paths(payload):
        if len(path) != 2 or path[0] not in siblings or path[1] not in siblings[path[0]]:
            raise ValueError(f"unexpected checkpoint tensor at {path}")
    state = siblings[ev.STATE_DICT_KEYS[which]]
    for key, sibling in siblings.items():
        if sibling.keys() != state.keys():
            raise ValueError(f"{key} keys differ from selected checkpoint state")
    tensors = ev.load_checkpoint_state_dict(payload, which=which)
    meta = getattr(state, "_metadata", None)
    if meta is not None:
        root_meta = meta.get("") if isinstance(meta, Mapping) else None
        if isinstance(root_meta, Mapping):
            if "qm_absent_null_sink_lr_scale" in root_meta:
                _sink_lr_scale(None, root_meta)
            if "gdn2_l5_occ_freeze_lr_scale" in root_meta:
                _validate_freeze_lr_scale_value(root_meta["gdn2_l5_occ_freeze_lr_scale"])
        if not isinstance(tensors, OrderedDict):
            tensors = OrderedDict(tensors)
        tensors._metadata = deepcopy(meta)
    return tensors, siblings, _checkpoint_dustbin(payload, state), _checkpoint_u1_rope(payload, state)


def _load_native(ev, load, *args, observe_checkpoint=None, **kwargs):
    """Keep PR-2K's strict loader and capture its actual raw/EMA selection."""
    from second_opt.vos import models

    policy = rope_policy = None
    ablations = _checkpoint_ablations({})
    source = {}
    siblings = {}
    owner = threading.current_thread()
    handles = []

    def select(payload, which):
        nonlocal policy, rope_policy, ablations, siblings
        tensors, siblings, policy, rope_policy = _select_native(ev, payload, which)
        source.update((k, tensors[k]) for k in _ABLATION_KEYS if k in tensors)
        ablations = _checkpoint_ablations(tensors)
        if observe_checkpoint is not None:
            observe_checkpoint(payload, tensors, policy, rope_policy)
        return tensors

    def restore(model, state, *unused):
        # The evaluator mounts QM after construction and before strict loading.
        _restore_ablations(model, _checkpoint_ablations(state), state)
        expected = model.state_dict()
        for key, sibling in siblings.items():
            _validate_state_schema(sibling, expected, key)

    def build_with_hook(*args, **kwargs):
        model = build(*args, **kwargs)
        if threading.current_thread() is owner and models.build_vos_model is build_with_hook:
            handles.append(model.register_load_state_dict_pre_hook(restore))
        return model

    native = g62._bind(load, load_checkpoint_state_dict=select)
    # The evaluator imports the factory inside load_streaming_model. Read the
    # original under the same lock that protects patching and restoration.
    with _FACTORY_LOCK:
        build = models.build_vos_model
        try:
            with patch.object(models, "build_vos_model", build_with_hook):
                model, meta = native(*args, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
    if source:
        _check_ablation_weights(source, model, "native loader")
    _restore_dustbin(model, policy)
    _restore_u1_rope(model, rope_policy)
    _check_ablations(model, ablations)
    if policy is not None:
        meta["g65_dustbin"] = policy
    if rope_policy is not None:
        meta["g65_u1_rope"] = rope_policy
    if any(ablations.values()):
        meta["g65_ablations"] = ablations
    return model, meta


def _student(device, size, *, scale_norm_dustbin=False, dustbin_ref_tokens=1024):
    settings = _dustbin_settings(scale_norm_dustbin, dustbin_ref_tokens)
    # Same SlimB+IC2 overrides as G34/G54. Mount the evaluator's native
    # QM-K2 from the outset. The carry rule is not a state_dict tensor.
    from second_opt.vos import models
    from second_opt.vos.sm103_speedups import query_mask_k2_sm103 as qm

    backend = "triton" if torch.device(device).type == "cuda" else "pytorch"
    model = models.build_vos_model(
        _PRESET, d_model=1024, d_ff=5120, kernel_groups=128, img_size=size, t_len=16,
        causal_temporal=True, spatial_temporal_mode="2d_plus_1d_causal", num_registers=0,
        delta_num_anchors=0, mfbank_causal_best=True, ic2_causal_proto=True,
        **settings,
        hyena_backend=backend, grad_checkpoint=False)
    qm.patch_walnut_h4k4_query_mask_k2(model, strict_pattern=False, iter1_aux=False)
    return model.to(device)


def _load_eval(path, device):
    """Execute the checked-out evaluator with its strict raw checkpoint loader."""
    import cv2

    name = f"_g63b_pr2i_eval_{threading.get_ident()}_{next(_EVAL_SEQ)}"
    spec = importlib.util.spec_from_file_location(name, _eval_path(_verify()))
    module = importlib.util.module_from_spec(spec)
    # Importing the evaluator changes process-wide OpenCV settings.
    with _EVAL_LOCK:
        threads = cv2.getNumThreads()
        opencl = cv2.ocl.useOpenCL()
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            return _load_native(module, module.load_streaming_model, path, which="raw", device=device,
                                hyena_backend="triton" if device.type == "cuda" else "pytorch")
        finally:
            sys.modules.pop(name, None)
            cv2.setNumThreads(threads)
            cv2.ocl.setUseOpenCL(opencl)


def _bitwise(a, b):
    return _provider()._tensors_bitwise_equal(a, b)


def _certify_export(raw, clean, frames, prompt):
    device = frames.device
    raw_abl, clean_abl = _model_ablations(raw), _model_ablations(clean)
    if raw_abl != clean_abl:
        raise RuntimeError("raw and clean ablations differ")
    raw_state, state = raw.state_dict(), clean.state_dict()
    _check_ablation_weights(raw_state, clean, "clean")
    if (raw_state.keys() != state.keys() or any("writer_aux" in key for key in state)
            or clean.mid_corr_block.mid_q_norm._forward_hooks):
        raise RuntimeError("unclean G54 student export")
    strict = _student(device, clean.config.img_size, **_module_dustbin(clean.config)).eval()
    policy = _checkpoint_dustbin({"model_config": clean.config.to_dict()}, state) or _module_dustbin(clean.config)
    ablations = _checkpoint_ablations(state)
    if clean_abl != ablations:
        raise RuntimeError("export ablations differ from checkpoint")
    _check_dustbin(raw, policy)
    _check_dustbin(clean, policy)
    rope_policy = _checkpoint_u1_rope({}, state)
    _check_u1_rope(raw, rope_policy)
    _check_u1_rope(clean, rope_policy)
    _restore_u1_rope(strict, rope_policy)
    _restore_dustbin(strict, policy)
    _restore_ablations(strict, ablations, state)
    strict.load_state_dict(state, strict=True)
    _check_ablations(strict, ablations)
    _check_ablation_weights(raw_state, strict, "strict")
    _check_dustbin(strict, policy)
    _check_u1_rope(strict, rope_policy)
    _WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_WORK) as scratch:
        path = Path(scratch) / "student.pt"
        torch.save(dict(model_preset=clean.config.preset_name, model_config=clean.config.to_dict(),
                        model_state_dict=state, g3_qm_cfg=clean.qm_refiner.cfg.to_dict(),
                        rgb_norm=g62.RGB_NORM, router_rev=g62.ROUTER_REV), path)
        loaded, meta = _load_eval(path, device)
    _check_dustbin(loaded, policy)
    _check_u1_rope(loaded, rope_policy)
    _check_ablations(loaded, ablations)
    _check_ablation_weights(raw_state, loaded, "eval")
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        ref = raw.eval()(frames, prompt, return_aux=False)
        fields = [k for k, v in ref.items() if torch.is_tensor(v)]
        if not set(_LOGITS).issubset(fields) or not all(torch.isfinite(ref[k]).all() for k in fields):
            raise RuntimeError("invalid reference logits")

        def check_bitwise(label, model, reference):
            out = model(frames, prompt, return_aux=False)
            for k in fields:
                if not _bitwise(reference[k], out[k]):
                    raise RuntimeError(f"{label} changed {k}")

        check_bitwise("export", clean, ref)
        strict_ref = ref
        if (ablations["qm_absent_null_sink"] and frames.is_cuda
                and clean.qm_refiner._cross_attn.__func__ is not _sink_attention):
            # Native G65 and fused inference round the foreground reduction differently.
            with patch.dict(clean._modules, qm_refiner=_provider()._inference_qm(clean.qm_refiner)):
                strict_ref = clean(frames, prompt, return_aux=False)
            for k in fields:
                atol = 5e-3 if ref[k].dtype == torch.bfloat16 else 1e-4
                if not torch.isfinite(strict_ref[k]).all() or not torch.allclose(
                        strict_ref[k].float(), ref[k].float(), atol=atol, rtol=1e-3):
                    raise RuntimeError(f"inference sink changed {k}")
        check_bitwise("strict", strict, strict_ref)
        check_bitwise("eval", loaded, strict_ref)
        # Also probe causality on the exact device and geometry used for
        # certification. The FP32 window check separately tests every cut.
        changed = frames.clone()
        changed[:, 8:].neg_()
        perturbed = clean(changed, prompt, return_aux=False)
        leak = _delta({k: ref[k][:, :8] for k in _LOGITS},
                      {k: perturbed[k][:, :8] for k in _LOGITS})
        _gate(leak, 0., "export future-frame leakage")
    return dict(extra_tensors=len(state) - len(raw.state_dict()), bitwise_max_abs=0.,
                future_frame_max_abs=float(leak.max()), suffix_cut=8, device=device.type,
                fields=fields, tensors=len(state), parameters=sum(p.numel() for p in clean.parameters()),
                build_vos_model_strict=True, eval_vos_streaming_strict=True, which=meta["which"],
                checkpoint_sha256=meta["ckpt_sha256"], preset=meta["model_preset"],
                dustbin=_dustbin_policy(clean), u1_rope_policy=_u1_rope_policy(clean), forward_shape=list(frames.shape))


def _active_gates(student):
    gates = student.qm_refiner.delta_gates
    count = int(gates.count_nonzero())
    if not count or not torch.isfinite(gates).all():
        raise RuntimeError("inactive or nonfinite QM delta gates")
    return count


def export_clean_student(checkpoint=SOUP7, *, device="cpu", size=512, train_step=False,
                         allow_live_repo=True, scale_norm_dustbin=False, dustbin_ref_tokens=1024):
    """Return (clean eval model, certificate). Optionally run two endpoint KD updates."""
    _verify(allow_live_repo)
    device = torch.device(device)
    settings = _dustbin_settings(scale_norm_dustbin, dustbin_ref_tokens)
    raw = _student(device, size, **settings).train()
    frames, prompt, truth = g62.procedural_batch(1, size, 1, device=device, seed=_SEED)
    training = dict(steps=0)
    with g62.build_pr2i_realsoup_stage3_bridge(
            checkpoint=checkpoint, device=device, student=raw, fast=False,
            allow_live_repo=allow_live_repo) as bridge:
        if train_step:
            # Step one opens out_gate. Only then can the KD loss reach delta_gates.
            # Normalize just these two gradients so their SGD updates survive
            # rounding in the BF16 recurrence, keeping the original G62 loss.
            gates = (raw.qm_refiner.out_gate, raw.qm_refiner.delta_gates)
            other = [p for p in bridge.trainable.parameters() if all(p is not gate for gate in gates)]
            opt = torch.optim.SGD([dict(params=other), dict(params=gates, lr=0.25)], lr=1e-4, foreach=True)
            for step in (1, 2):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = bridge(frames, prompt, target_masks=truth).loss
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(bridge.trainable.parameters(), 1., error_if_nonfinite=True)
                training = dict(steps=step, loss=float(loss.detach()), grad_norm=float(norm),
                                lr=opt.defaults["lr"], qm_gate_step_l2=opt.param_groups[1]["lr"])
                if not math.isfinite(training["loss"]) or training["grad_norm"] <= 0:
                    raise RuntimeError("invalid G62 training step")
                for gate in gates:
                    gate.grad.div_(gate.grad.norm().clamp_min(1e-12))
                opt.step()
                opt.zero_grad(set_to_none=True)
        writer_tensors = len(bridge.writer_aux.state_dict())
    clean = bridge.export_clean_student(bare=_student(device, size, **settings))
    if train_step:
        training["delta_gates_nonzero"] = _active_gates(clean)
    cert = _certify_export(raw, clean, frames, prompt)
    cert.update(training=training, removed_writer_tensors=writer_tensors)
    return clean.requires_grad_(False), cert


def _pack_convolutions(student):
    """Copy just the paths to Conv2d weights. Preserve caller storage and strides."""
    def pack(module):
        if isinstance(module, torch.nn.Conv2d):
            packed = copy(module)
            packed._parameters = module._parameters.copy()
            packed.weight = torch.nn.Parameter(
                module.weight.detach().to(memory_format=torch.channels_last, copy=True),
                requires_grad=False)
            return packed
        children = {name: pack(child) if child is not None else None
                    for name, child in module._modules.items()}
        if all(child is module._modules[name] for name, child in children.items()):
            return module
        packed = copy(module)
        packed._modules = children
        return packed

    # Match PR-2I enable_channels_last_conv on the spatial paths. The
    # temporal blocks already use the T=1 engine's prepacked matrices.
    packed = copy(student)
    packed._modules = student._modules.copy()
    for name in ("stem", "patch_embed", "corr_enc", "mid_corr_block", "decoder"):
        packed._modules[name] = pack(student._modules[name])
    packed.stem._channels_last_input = True
    return packed


class _StudentStreams:
    def __init__(self):
        self.lock = threading.RLock()
        self.owners = weakref.WeakSet()
        self.generation = 0


_STUDENT_STREAMERS = weakref.WeakKeyDictionary()
_LIVE_STORAGE_OWNERS = {}
_LIVE_STREAMERS = weakref.WeakSet()
_REGISTRY_LOCK = threading.RLock()


def _storage_keys(weights):
    return frozenset((str(t.device), t.untyped_storage().data_ptr()) for t in weights
                     if t.numel() and not t.is_meta)


def _tensor_byte_interval(t):
    lo = hi = 0
    for stride, size in zip(t.stride(), t.shape):
        if size > 1:
            delta = (size - 1) * stride
            if delta < 0:
                lo += delta
            else:
                hi += delta
    base = t.data_ptr()
    step = t.element_size()
    return str(t.device), base + lo * step, base + (hi + 1) * step


def _weight_intervals(weights):
    raw = sorted(_tensor_byte_interval(t) for t in weights
                 if t.layout == torch.strided and t.numel() and not t.is_meta and not t._is_zerotensor())
    merged = []
    for device, start, end in raw:
        if merged and merged[-1][0] == device and start <= merged[-1][2]:
            prev_dev, prev_start, prev_end = merged[-1]
            if end > prev_end:
                merged[-1] = (prev_dev, prev_start, end)
        else:
            merged.append((device, start, end))
    return tuple(merged)


def _intervals_overlap(a, b):
    i = j = 0
    while i < len(a) and j < len(b):
        da, la, ha = a[i]
        db, lb, hb = b[j]
        if da < db or (da == db and ha <= lb):
            i += 1
        elif db < da or hb <= la:
            j += 1
        else:
            return True
    return False


def _prune_storage_owners(keys):
    with _REGISTRY_LOCK:
        for key in keys:
            owners = _LIVE_STORAGE_OWNERS.get(key)
            if owners is not None and not any(True for _ in owners):
                del _LIVE_STORAGE_OWNERS[key]


def _validate_swap_destinations(student):
    # Include nonpersistent buffers and repeated registrations. Detached state_dict
    # entries alone cannot tell us whether the registered tensors are leaves.
    intervals = []
    for tensors in (student.named_parameters(remove_duplicate=False),
                    student.named_buffers(remove_duplicate=False)):
        for name, dst in tensors:
            if (dst.layout != torch.strided or dst.is_meta or not dst.is_leaf or dst.is_inference()
                    or dst._is_zerotensor() or dst.is_neg() or dst.is_conj()):
                raise RuntimeError(f"destination {name} is not writable for in-place swap")
            if not dst.numel():
                continue
            span = 1
            for stride, size in sorted((s, n) for s, n in zip(dst.stride(), dst.shape) if n > 1):
                if stride < span:
                    raise RuntimeError(f"destination {name} has internally overlapping or invalid strides")
                span += (size - 1) * stride
            # Absolute half-open byte intervals also catch distinct storage wrappers.
            start = dst.data_ptr()
            intervals.append((str(dst.device), start, start + span * dst.element_size()))
    intervals.sort()
    for (device, _, end), (other, start, _) in zip(intervals, intervals[1:]):
        if device == other and start < end:
            raise RuntimeError("destination parameters share overlapping storage; cannot swap weights in place")
    return tuple(intervals)


def _student_locked(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._shared.lock:
            return method(self, *args, **kwargs)
    return locked


def _same_weight_view(src, dst):
    return (src.device == dst.device and src.dtype == dst.dtype and src.shape == dst.shape
            and src.stride() == dst.stride() and src.storage_offset() == dst.storage_offset()
            and src.is_neg() == dst.is_neg() and src.is_conj() == dst.is_conj()
            and src.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr())


class PR2ICUDAGraph128MStreamer:
    """One prompt, fourteen history slots and one current slot per attention layer.

    Freezes the supplied student. Reuses G28's T=1 Hyena, GDN2, attention, IC2 and QM
    operators. A graph per KV length keeps invalid slots out of SDPA, even
    on the first step. The graphs share scratch and never execute concurrently.
    The eager path executes the very same transition, including its KV policy.
    """

    def __init__(self, student, *, k_mem=16, dtype=None, cuda_graph=None, allow_live_repo=True,
                 kv_policy="fifo", protect_recent: int = 0, quality_mode=None, min_commit_qual=0.12,
                 qm_prompt_alpha=0., qm_vis_gate=False, ic2_dyn_decay=1.,
                 ic2_slot_aligned=False, mf_delayed_rel=False, pool_kv=False, zero_copy_kv=False,
                 area_rescue: bool = False, anchor_warp_min_dice: float = 0., share_video_stem: bool = False):
        _verify(allow_live_repo)
        if type(share_video_stem) is not bool:
            raise TypeError("share_video_stem must be bool")
        self._share_video_stem = share_video_stem
        self._stem_graph = self._stem = None
        self._stem_keys = self._stem_slots = None
        self.stem_cache_hits = self.stem_cache_misses = self.stem_replays = 0
        g28 = _provider()
        cfg = student.config
        if k_mem != 16 or cfg.t_len != 16:
            raise ValueError("G62 requires k_mem=16 and T=16")
        # Optional G65 tensors can be parameters or buffers. Pin the base model independently.
        self._ablations = _model_ablations(student)
        optional = set()
        if self._ablations["qm_absent_null_sink"]:
            optional.add(_ABLATION_KEYS[0])
        if self._ablations["gdn2_l5_soft_occ_freeze"]:
            optional.update(_ABLATION_KEYS[1:])
        base_params = sum(p.numel() for name, p in student.named_parameters() if name not in optional)
        if (cfg.preset_name != _PRESET or tuple(cfg.layer_pattern) != tuple("HGAAHGAA")
                or not cfg.mfbank_causal_best or not cfg.ic2_causal_proto
                or not hasattr(student, "qm_refiner") or hasattr(student, "writer_aux")
                or base_params != 128840476):
            raise ValueError("expected a clean G62 SlimB+IC2 QM-K2 student")
        if any(m.training for m in student.modules()) or g28._model_has_any_hooks(student):
            raise ValueError("close training hooks and use student.eval() before streaming")
        self.device = next(student.parameters()).device
        cuda = self.device.type == "cuda"
        self.dtype = dtype if dtype is not None else (torch.bfloat16 if cuda else torch.float32)
        self.cuda_graph = cuda if cuda_graph is None else cuda_graph
        if self.cuda_graph and not cuda:
            raise ValueError("CUDA graphs require CUDA weights")
        if self.dtype not in ((torch.bfloat16, torch.float32) if cuda else (torch.float32,)):
            raise ValueError("expected CUDA BF16 or FP32")
        # _model_ablations validated these scalar shapes and FP32 finiteness.
        # The occupancy gate always converts its coefficients to FP32.
        freeze_keys = _ABLATION_KEYS[1:] if self._ablations["gdn2_l5_soft_occ_freeze"] else ()
        if any(p.device != self.device or (name not in freeze_keys and p.dtype not in (self.dtype, torch.float32))
               for name, p in student.named_parameters()):
            raise ValueError("model parameters must match stream device and precision")
        g28._validate_protect_recent(protect_recent, k_mem - 2)
        self._protect_recent = protect_recent
        self.k_mem = k_mem
        if kv_policy not in ("fifo", "spread", "transformed_age_qual"):
            raise ValueError("unsupported G63B kv_policy")
        if quality_mode is None:
            quality_mode = "occ_fg_conf" if kv_policy == "transformed_age_qual" else "fg_conf"
        self.dustbin = _dustbin_policy(student)
        self.u1_rope_policy = _u1_rope_policy(student)
        self._blocks = student.blocks
        self._n_blocks = len(self._blocks)
        self._config = cfg
        self._policy_links, self._rope_owners, self._dustbin_owners = _policy_owners(student)
        self._cross_attn = vars(student.qm_refiner).get("_cross_attn")
        stream_cfg = g28.G28B2StreamConfig(
            k_mem=k_mem, kv_policy=kv_policy, protect_recent=protect_recent,
            quality_mode=quality_mode, min_commit_qual=min_commit_qual,
            qm_prompt_alpha=qm_prompt_alpha, qm_vis_gate=qm_vis_gate, ic2_dyn_decay=ic2_dyn_decay,
            ic2_slot_aligned=ic2_slot_aligned, mf_delayed_rel=mf_delayed_rel,
            area_rescue=area_rescue, anchor_warp_min_dice=anchor_warp_min_dice,
            mf_num_mature=4 if mf_delayed_rel else 0, zero_copy_kv=zero_copy_kv,
            asym_kv_mode="pool_t_gt_0" if pool_kv else "match_causal_full",
            compile_regions=False, cuda_graph=False)
        with _REGISTRY_LOCK:
            self._shared = _STUDENT_STREAMERS.setdefault(student, _StudentStreams())
        # Serialize packing with swaps even for distinct students using assign=True.
        with self._shared.lock, _REGISTRY_LOCK:
            self._initialize(student, stream_cfg)
            self._weight_gen = self._shared.generation
            self._shared.owners.add(self)
            self._storage_keys = _storage_keys(self._weights)
            self._weight_intervals = _weight_intervals(self._weights)
            self._storage_cleanup = weakref.finalize(self, _prune_storage_owners, self._storage_keys)
            _LIVE_STREAMERS.add(self)
            for key in self._storage_keys:
                _LIVE_STORAGE_OWNERS.setdefault(key, weakref.WeakSet()).add(self)

    def _initialize(self, student, stream_cfg):
        g28 = _provider()
        self._ablation_sig = _ablation_snapshot(student)
        self._student = student.requires_grad_(False)
        model = _pack_convolutions(student) if self.dtype == torch.bfloat16 else student
        self._engine = g28.G28B2SlimB128MStreamEngine(model, stream_cfg)
        # Hold the model storage for the entire graph lifetime. Check
        # versions before reset can invalidate any packed weight caches.
        self._weights = (*student.parameters(), *student.buffers())
        self._versions = tuple(g28._safe_version(p) for p in self._weights)
        self._engines = (self._engine,)
        self._cache_keys = self._cache_keys_now()
        self._graphs = []
        self._owner = self._input = self._outputs = self._pointers = None
        self._shape = None
        self.step_idx = 0
        self.replays = 0
        self.logical_frames = self.gdn2_gluon_calls = self.gdn2_wave6_calls = 0
        self._dispatch = []

    def _counts(self):
        return (sum(e.gdn2_gluon_calls for e in self._engines),
                sum(e.gdn2_wave6_calls for e in self._engines))

    def _cache_keys_now(self):
        # The signature tuple is immutable and reused by identity between resets.
        return tuple((e, e._cache_gen, e._last_model_sig) for e in self._engines)

    def _storage_pointers(self):
        def packed(e):
            for cache in (e._lin_w_cache, e._gdn2_w_qkv, e._fa3d_w_kv):
                for entry in cache.values():
                    for t in entry[1:]:
                        if t is not None:
                            yield t.data_ptr()
            for hw in e._hyena_w_cache.values():
                for value in vars(hw).values():
                    for t in value if isinstance(value, tuple) else (value,):
                        if torch.is_tensor(t):
                            yield t.data_ptr()

        return (tuple(t.data_ptr() for t in self._weights),
                tuple(m.weight.data_ptr() for m in self._engine.model.modules() if isinstance(m, torch.nn.Conv2d)),
                tuple(t.data_ptr() for t in self._stem) if self._stem_graph is not None else (),
                tuple((e._anchor_ptr_sig(), tuple(packed(e))) for e in self._engines))

    def _pointers_now(self):
        return self._cache_keys_now(), _ablation_snapshot(self._student), self._storage_pointers()

    def _dispatch_delta(self, before):
        gluon, wave6 = self._counts()
        return gluon - before[0], wave6 - before[1]

    @property
    def fifo_step(self):
        """Borrowed prompt-relative integer history, oldest first, -1 for empty slots."""
        steps = [next(iter(e.kv_banks.values())).step for e in self._engines]
        return steps[0] if len(steps) == 1 else torch.cat(steps)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def graph_active(self):
        return bool(self._graphs)

    @property
    def share_video_stem(self):
        return self._share_video_stem

    def state_breakdown(self):
        sizes = [e.state_breakdown() for e in self._engines]
        return {key: sum(row[key] for row in sizes) for key in sizes[0]}

    def _check_student(self):
        if self._engine is None:
            raise RuntimeError("streamer closed")
        if self._weight_gen != self._shared.generation:
            raise RuntimeError("stale student weight generation, rebuild streamer")
        if getattr(self._student, "blocks", None) is not self._blocks or len(self._blocks) != self._n_blocks:
            raise RuntimeError("student changed u1_rope policy, rebuild streamer")
        if getattr(self._student, "config", None) is not self._config:
            raise RuntimeError("student changed dustbin policy, rebuild streamer")
        # Follow cached registration keys from the live student, without
        # creating an iterator or resolving dotted paths during replay.
        links = self._policy_links
        i = 0
        while i < len(links):
            parent, attr, child, policy = links[i]
            if parent is None:
                parent = self._student
            if parent._modules.get(attr) is not child:
                raise RuntimeError(f"student changed {policy} policy, rebuild streamer")
            i += 1
        if (self._student.training
                or vars(self._student.qm_refiner).get("_cross_attn") is not self._cross_attn
                or _ablation_snapshot(self._student) != self._ablation_sig):
            raise RuntimeError("student changed, rebuild streamer")
        # Avoid rebuilding signatures or allocating generators on replay.
        for engine, generation, signature in self._cache_keys:
            if engine._dirty_epoch or engine._cache_gen != generation or engine._last_model_sig is not signature:
                raise RuntimeError("student changed, rebuild streamer")
            recent = engine.cfg.protect_recent
            if type(recent) is not int or recent != self._protect_recent:
                raise RuntimeError("protect_recent changed, rebuild streamer")
        # Native tuples pass by identity. Compare mutable lists and rebound
        # pairs against the immutable snapshot without allocating on replay.
        for mixer, enabled, ref, use_3d, use_2d in self._rope_owners:
            current = getattr(mixer, "_rope_ref_hw", _MISSING)
            if (getattr(mixer, "use_3d_rope", _MISSING) is not use_3d
                    or getattr(mixer, "use_2d_rope", _MISSING) is not use_2d
                    or getattr(mixer, "_fov_norm_rope", _MISSING) is not enabled
                    or (current is not ref and not _matches_rope_ref(current, ref))):
                raise RuntimeError("student changed u1_rope policy, rebuild streamer")
        for obj, enabled, ref in self._dustbin_owners:
            tokens = getattr(obj, "dustbin_ref_tokens", None)
            if (getattr(obj, "scale_norm_dustbin", None) is not enabled
                    or type(tokens) is not int or tokens != ref):
                raise RuntimeError("student changed dustbin policy, rebuild streamer")
        if self._owner is not None and self._owner != torch.cuda.current_stream(self.device):
            raise RuntimeError("use the same CUDA stream for the entire session")

    def _check(self, frame):
        self._check_student()
        if (frame.device != self.device or frame.dtype not in (torch.float32, torch.bfloat16)
                or frame.ndim != 4 or frame.shape[:2] != (1, 3)
                or any(n < 16 or n % 16 for n in frame.shape[-2:])):
            raise ValueError("expected device-local RGB [1,3,H,W], H/W positive multiples of 16")
        if self._shape is not None and frame.shape != self._shape:
            raise ValueError("frame geometry changed, rebuild streamer")

    def _amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16,
                              enabled=self.dtype == torch.bfloat16, cache_enabled=False)

    def _check_frozen(self):
        version = _provider()._safe_version
        current = (*self._student.parameters(), *self._student.buffers())
        if (any(p.requires_grad for p in self._student.parameters())
                or any(m.training for m in self._student.modules())
                or _dustbin_policy(self._student) != self.dustbin
                or len(current) != len(self._weights)
                or any(old is not new for old, new in zip(self._weights, current, strict=True))
                or tuple(version(p) for p in self._weights) != self._versions):
            raise RuntimeError("student changed, rebuild streamer")

    def swap_weights_inplace(self, state_dict):
        """Replace checkpoint weights between episodes, retaining all captured storage."""
        self._swap_shared_weights(state_dict, (self,))

    @staticmethod
    def _swap_shared_weights(state_dict, streams):
        streams = tuple(streams)
        if not streams:
            raise ValueError("expected at least one streamer")
        with streams[0]._shared.lock, _REGISTRY_LOCK:
            streams[0]._swap_locked(state_dict, streams)

    def _swap_locked(self, state_dict, streams):
        for stream in streams:
            stream._check_student()
            stream._check_frozen()
            if stream._student is not self._student:
                raise RuntimeError("expected streams sharing one student")
            if stream._graphs and stream._pointers_now() != stream._pointers:
                raise RuntimeError("graph storage changed before swap")
        if len(streams) != len(self._shared.owners) or set(streams) != set(self._shared.owners):
            raise RuntimeError("use _swap_shared_weights with all live streamers sharing this student")
        intervals = _validate_swap_destinations(self._student)
        keys = _storage_keys(self._weights)
        if (any(owner not in streams for key in keys for owner in _LIVE_STORAGE_OWNERS.get(key, ()))
                or any(owner not in streams and _intervals_overlap(intervals, owner._weight_intervals)
                       for owner in _LIVE_STREAMERS)):
            raise RuntimeError("another live G63B streamer shares weight storage with this student")
        if keys != self._storage_keys or _weight_intervals(self._weights) != self._weight_intervals:
            raise RuntimeError("student storage changed, rebuild streamer")
        if not isinstance(state_dict, Mapping):
            raise TypeError("swap_weights_inplace requires a state dict mapping")
        expected = self._student.state_dict()
        _validate_state_schema(state_dict, expected, "swap_weights_inplace")
        for key in _ABLATION_KEYS:
            if key in expected and (state_dict[key].shape != expected[key].shape
                                    or state_dict[key].dtype != expected[key].dtype):
                raise ValueError(f"swap_weights_inplace incompatible ablation tensor {key}")
        if self.device.type == "cuda":
            owner = torch.cuda.current_stream(self.device)
            for stream in streams:
                if stream._owner is None:
                    stream._owner = owner
            owner.synchronize()
        pointers = [stream._storage_pointers() for stream in streams]
        with torch.inference_mode(False), torch.no_grad():
            # A state_dict may alias any destination, including a later source in a cycle.
            staged = []
            for name, dst in expected.items():
                src = state_dict[name]
                if not _same_weight_view(src, dst):
                    value = src.to(device=dst.device, dtype=dst.dtype, non_blocking=dst.is_cuda, copy=True)
                    staged.append((dst, value, dst.clone()))
            if self._owner is not None:
                self._owner.synchronize()
            written = 0
            try:
                for dst, value, _ in staged:
                    written += 1
                    dst.copy_(value)
                for stream, before in zip(streams, pointers, strict=True):
                    stream._refresh_after_swap(before)
                if self._owner is not None:
                    self._owner.synchronize()
            except BaseException as failure:
                rollback_error = None
                try:
                    # Restore even the failing destination if copy_ wrote before raising.
                    for i in reversed(range(written)):
                        dst, _, backup = staged[i]
                        try:
                            torch.ops.aten.copy_.default(dst, backup)
                        except Exception as exc:
                            if rollback_error is None:
                                rollback_error = exc
                finally:
                    for stream in streams:
                        stream.close()
                if rollback_error is not None:
                    raise failure from rollback_error
                raise
            self._shared.generation += 1
            for stream in streams:
                stream._weight_gen = self._shared.generation

    def _refresh_after_swap(self, before):
        if self._stem_keys is not None:
            self._stem_keys[:] = [None] * len(self._stem_keys)
        if self._stem_graph is None:
            self._stem = None
        # Kernel generation must round exactly as it did at capture, including under BF16 AMP.
        with self._amp():
            packed = self._engine.model
            if packed is not self._student:
                modules = dict(self._student.named_modules())
                for name, dst in packed.named_modules():
                    if isinstance(dst, torch.nn.Conv2d):
                        src = modules[name]
                        if dst.weight.data_ptr() != src.weight.data_ptr():
                            dst.weight.copy_(src.weight.detach())
            for engine in self._engines:
                engine.refresh_weight_caches_inplace()
        self.step_idx = 0
        self._versions = tuple(_provider()._safe_version(t) for t in self._weights)
        self._ablation_sig = _ablation_snapshot(self._student)
        self._cache_keys = self._cache_keys_now()
        if self._storage_pointers() != before:
            raise RuntimeError("weight refresh moved graph storage")
        if self._graphs:
            self._pointers = self._pointers_now()

    @contextmanager
    def video_stem_scope(self, capacity):
        """Share absolute frame indices across object resets for exactly one video."""
        with self._shared.lock:
            self._check_student()
            if not self.share_video_stem or self._stem_keys is not None:
                raise RuntimeError("video stem sharing is disabled or already active")
            if type(capacity) is not int or capacity < 1:
                raise ValueError("invalid video stem capacity")
            self.step_idx = 0
            self._stem_keys = [None] * capacity
            try:
                yield
            finally:
                self.step_idx = 0
                self._stem_keys = self._stem_slots = None
                if self._stem_graph is None:
                    self._stem = None

    def _encode_stem(self):
        # Match G28's T=1 layout, patch-linear dispatch and FP32 normalization.
        # The window encoder may change the CPU batch or CUDA normalization.
        self._engine._ensure_compiled_helpers(self.device, self.dtype)
        return self._engine._stem_prop_fn(self._input[:, 0], raw_patch=True)

    def _stage_stem(self, frame_idx):
        keys = self._stem_keys
        if keys is not None:
            if type(frame_idx) is not int or frame_idx < 0:
                raise ValueError("expected an absolute video frame index")
            slot = frame_idx % len(keys)
            if keys[slot] == frame_idx:
                for dst, src in zip(self._stem, self._stem_slots[slot], strict=True):
                    dst.copy_(src)
                self.stem_cache_hits += len(self._engines)
                return
        if self._stem_graph is None:
            self._stem = self._encode_stem()
        else:
            self._stem_graph.replay()
            self.stem_replays += 1
        if keys is not None:
            if self._stem_slots is None:
                # First prompt only. Preserve channels-last strides and keep
                # video-owned storage out of the prefix graphs' address sets.
                self._stem_slots = [tuple(torch.empty_like(t) for t in self._stem) for _ in keys]
            keys[slot] = None
            for dst, src in zip(self._stem_slots[slot], self._stem, strict=True):
                dst.copy_(src)
            keys[slot] = frame_idx
        self.stem_cache_misses += 1
        self.stem_cache_hits += len(self._engines) - 1

    def _seed(self, prompt):
        self._check_frozen()
        outputs = []
        for i, e in enumerate(self._engines):
            e.reset()
            if e.step_t is None:
                e.step_t = torch.zeros(1, device=self.device, dtype=torch.int64)
            mask = e._bind_prompt_mask(prompt[i:i+1], target_device=self.device)
            outputs.append(e._run_tick_body(self._input, mask, is_step0=True, dt=self.dtype,
                                            cached_rgb_stem=self._stem))
        return {key: torch.cat([out[key] for out in outputs], dim=0).transpose(0, 2)
                for key in _LOGITS}

    def _transition(self):
        for i, engine in enumerate(self._engines):
            out = engine._run_tick_body(self._input, None, is_step0=False, dt=self.dtype,
                                        cached_rgb_stem=self._stem)
            for key in _LOGITS:
                self._outputs[key][:, :, i:i+1].copy_(out[key].transpose(0, 2))

    def _capture(self, prompt):
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(self._owner)
        try:
            with torch.cuda.stream(side):
                # Materialize all recurrent buffers, shape specializations,
                # library workspaces and packed weights outside the graph pool.
                for _ in range(self.k_mem):
                    self._transition()
                self._seed(prompt)
                if self.share_video_stem:
                    # Separate pool: these outputs are the static inputs of all
                    # 15 prefix graphs and must survive their scratch reuse.
                    prompt_stem = self._stem
                    self._stem_graph = torch.cuda.CUDAGraph()
                    self._stem_graph.capture_begin()
                    try:
                        self._stem = self._encode_stem()
                    finally:
                        self._stem_graph.capture_end()
                    # Capture records, but does not run, the encoder. Seed its
                    # static outputs from the already encoded first prompt.
                    for dst, src in zip(self._stem, prompt_stem, strict=True):
                        dst.copy_(src)
                self._pointers = self._pointers_now()
                pool = torch.cuda.graph_pool_handle()
                for _ in range(self.k_mem - 1):
                    graph = torch.cuda.CUDAGraph()
                    before = self._counts()
                    graph.capture_begin(pool=pool)
                    try:
                        self._transition()
                    finally:
                        graph.capture_end()
                    self._dispatch.append(self._dispatch_delta(before))
                    self._graphs.append(graph)
                if self._pointers_now() != self._pointers:
                    raise RuntimeError("state moved during graph capture")
        finally:
            self._owner.wait_stream(side)

    @_student_locked
    @torch.no_grad()
    def reset(self, prompt_frame, prompt_mask, *, frame_idx=None):
        """Start a video. Reset never carries KV, queries or temporal state across videos."""
        self._check(prompt_frame)
        h, w = prompt_frame.shape[-2:]
        if (prompt_mask.device != self.device or prompt_mask.ndim != 4
                or prompt_mask.shape[0] != 1 or prompt_mask.shape[1] not in (1, 2)
                or prompt_mask.shape[-2:] != (h, w) or prompt_mask.is_complex()):
            raise ValueError("expected [1,K,H,W] prompt with K=1 or 2")
        k = prompt_mask.shape[1]
        if self._shape is not None and k != len(self._engines):
            raise ValueError("object count changed, rebuild streamer")
        self.step_idx = 0
        with torch.inference_mode(False), torch.no_grad(), self._amp():
            if self._shape is None:
                self._shape = prompt_frame.shape
                if self.device.type == "cuda":
                    self._owner = torch.cuda.current_stream(self.device)
                # Batch-dependent BF16 kernels can round differently for K=2.
                # Capture both K=1 transitions in one graph, sharing RGB and
                # packed weights but no recurrent storage.
                self._input = torch.empty(1, 1, 3, h, w, device=self.device, dtype=self.dtype)
                if k == 2:
                    second = _provider().G28B2SlimB128MStreamEngine(self._engine.model, self._engine.cfg)
                    self._engines = (self._engine, second)
            # Clean the private RGB buffer before seeding and capture warmup.
            self._input.copy_(prompt_frame).nan_to_num_(nan=0., posinf=0., neginf=0.)
            mask = prompt_mask.reshape(k, 1, h, w)
            try:
                if self.share_video_stem:
                    self._stage_stem(frame_idx)
                before = self._counts()
                out = self._seed(mask)
                # Count logical frames only, excluding warmup and capture.
                gluon, wave6 = self._dispatch_delta(before)
                if self._outputs is None:
                    self._outputs = {key: torch.empty_like(out[key]) for key in _LOGITS}
                if self.cuda_graph and not self._graphs:
                    with torch.cuda.device(self.device):
                        self._capture(mask)
                    # Capture advances host-side KV lengths. Re-seed all state
                    # in place so neither warmup nor capture consumes a frame.
                    out = self._seed(mask)
                if self._graphs and self._pointers_now() != self._pointers:
                    raise RuntimeError("reset moved graph inputs or invalidated packed weights")
                self._cache_keys = self._cache_keys_now()
                for key in _LOGITS:
                    self._outputs[key].copy_(out[key])
            except BaseException:
                self.close()
                raise
        self.logical_frames += 1
        self.gdn2_gluon_calls += gluon
        self.gdn2_wave6_calls += wave6
        self.step_idx = 1
        return dict(self._outputs)

    @_student_locked
    @torch.no_grad()
    def step(self, frame_t, *, frame_idx=None):
        """Consume one frame. Take ownership with .clone() outside the replay path."""
        self._check(frame_t)
        if not self.step_idx:
            raise RuntimeError("call reset(prompt_frame, prompt_mask) first")
        self._input.copy_(frame_t).nan_to_num_(nan=0., posinf=0., neginf=0.)
        if self.cuda_graph:
            if self.share_video_stem:
                self._stage_stem(frame_idx)
            index = min(self.step_idx, self.k_mem - 1) - 1
            self._graphs[index].replay()
            gluon, wave6 = self._dispatch[index]
            self.replays += 1
        else:
            with torch.inference_mode(False), torch.no_grad(), self._amp():
                if self.share_video_stem:
                    self._stage_stem(frame_idx)
                before = self._counts()
                self._transition()
                gluon, wave6 = self._dispatch_delta(before)
        self.logical_frames += 1
        self.gdn2_gluon_calls += gluon
        self.gdn2_wave6_calls += wave6
        self.step_idx += 1
        return dict(self._outputs)

    @_student_locked
    def close(self):
        if self._engine is not None:
            if self._owner is not None:
                self._owner.synchronize()
            self._graphs.clear()
            self._stem_graph = self._stem = None
            self._stem_keys = self._stem_slots = None
            for engine in self._engines:
                engine.close()
            self._engines = ()
            self._shared.owners.discard(self)
            with _REGISTRY_LOCK:
                _LIVE_STREAMERS.discard(self)
                self._weight_intervals = ()
                for key in self._storage_keys:
                    _LIVE_STORAGE_OWNERS[key].discard(self)
                self._storage_cleanup()
            self._student = self._cross_attn = None
            self._cache_keys = ()
            self._weights = ()
            self._blocks = self._config = None
            self._policy_links = self._dustbin_owners = self._rope_owners = ()
            self._engine = self._owner = self._input = self._outputs = self._pointers = None
            self.step_idx = 0

    restore = close


def build_pr2i_128m_o1_cudagraph_streamer(student, *, k_mem=16, dtype=None, cuda_graph=None,
                                        allow_live_repo=True, protect_recent: int = 0, **controller):
    return PR2ICUDAGraph128MStreamer(student, k_mem=k_mem, dtype=dtype, cuda_graph=cuda_graph,
                                    allow_live_repo=allow_live_repo, protect_recent=protect_recent, **controller)


_MODES = {"O3": ("-O3",), "RA2": ("-O3", "-lineinfo", "--regAllocOptLevel=2"),
          "RUL2": ("-O3", "--register-usage-level=2")}


def _audit_ptx(name, ptx):
    from gb300_speedup_lab.walnut_h4k4_lab import ptx_barrier_scan as scan

    code = re.sub(r"//[^\n]*", "", ptx)
    counts = dict(atomics=len(re.findall(r"\b(?:atom|red)\.", code)),
                  div64=len(re.findall(r"\b(?:div|rem)\.(?:\w+\.)*[usf]64\b", code)),
                  pred_barriers=len(re.findall(r"@!?%p\d+\s+(?:bar|barrier)\.", code)) + len(scan.scan(ptx)))
    if (any(counts.values()) or not re.search(r"\.target\s+sm_103a\b", code)
            or not re.search(r"\.entry\s+" + re.escape(name) + r"\b", code)):
        raise RuntimeError(f"unsafe or missing {name} {counts}")
    stats = {}
    _WORK.mkdir(parents=True, exist_ok=True)
    for mode, flags in _MODES.items():
        regs, stack, stores, loads = scan.ptxas_stats(ptx, (flags,), arch="sm_103a", tmp_dir=str(_WORK))
        if not regs or stack or stores or loads:
            raise RuntimeError(f"{name} {mode} regs/stack/spill stores/loads {regs, stack, stores, loads}")
        stats[mode] = dict(registers=regs, stack_B=stack, spill_stores_B=stores, spill_loads_B=loads)
    return dict(kernel=name, target="sm_103a", ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(),
                by_mode=stats, **counts)


def audit_sm103a():
    """Assemble each executed specialization of the custom T=1 Triton kernels."""
    kernels = _provider().get_runtime_compiled_manifest()
    rows = {}
    for name, obj in kernels.values():
        ptx = obj.asm["ptx"]
        if obj.n_spills:
            raise RuntimeError(f"{name} runtime spills")
        if ptx not in rows:
            rows[ptx] = _audit_ptx(name, ptx)
    if not rows or not any("kv_bank_commit" in v["kernel"] for v in rows.values()):
        raise RuntimeError("missing T=1 KV ring kernels")
    return sorted(rows.values(), key=lambda x: (x["kernel"], x["ptx_sha256"]))


def _delta(left, right):
    return torch.stack([(left[key].float() - right[key].float()).abs().amax() for key in _LOGITS])


def _gate(diff, tol, label):
    if not torch.isfinite(diff).all() or diff.max() > tol:
        raise RuntimeError(f"{label} exceeded {tol}: {diff.tolist()}")
    return dict(zip(_LOGITS, diff.tolist(), strict=True))


def _qm_state(stream):
    states = [e.qm_state for e in stream._engines]
    return states[0] if len(states) == 1 else torch.cat(states)


@torch.no_grad()
def _qm_probe(stream, frame0, mask, queries):
    """Replay an identical prefix with only the first query's QM update suppressed."""
    stream.reset(frame0, mask)
    seed = _qm_state(stream).clone()
    stream.step(queries[0])
    first = _qm_state(stream).clone()
    out = stream.step(queries[1])
    active = {k: out[k].clone() for k in ("qm_coarse_logits", "mask_logits")}
    second = _qm_state(stream)
    change = (second.float() - first.float()).abs().amax((1, 2))

    stream.reset(frame0, mask)
    stream.step(queries[0])
    # Keep the prompt and all other recurrent state, including the KV history.
    for i, engine in enumerate(stream._engines):
        engine.qm_state.copy_(seed[i:i+1])
    suppressed = stream.step(queries[1])
    effect = {k: (v.float() - suppressed[k].float()).abs().amax((0, 1, 3, 4))
              for k, v in active.items()}
    return first, change, effect


@torch.no_grad()
def check_causal_window(student, *, size=64, objects=1, seed=_SEED):
    """Independent, full T=16 native PR-2I FP32 forward. Check every prefix."""
    frames, prompt, _ = g62.procedural_batch(1, size, objects, seed=seed)
    inputs = frames.expand(objects, -1, -1, -1, -1).contiguous()
    masks = prompt.transpose(0, 1).contiguous()

    def batch(x):
        out = student(x, masks, return_aux=False)
        return {key: out[key].transpose(0, 2) for key in _LOGITS}

    full = batch(inputs)
    with PR2ICUDAGraph128MStreamer(student, cuda_graph=False) as stream:
        probe = _qm_probe(stream, frames[:, 0], prompt, frames[:, 1:3].unbind(1))
        errors = []
        for t in range(16):
            out = stream.reset(frames[:, 0], prompt) if t == 0 else stream.step(frames[:, t])
            errors.append(_delta(out, {k: v[:, t:t+1] for k, v in full.items()}))
        qm = _ring_check(stream, 15, probe)
    leaks = []
    for cut in range(1, 16):
        changed = inputs.clone()
        changed[:, cut:].neg_()
        perturbed = batch(changed)
        leaks.append(_delta({k: v[:, :cut] for k, v in full.items()},
                            {k: v[:, :cut] for k, v in perturbed.items()}))
    errors, leaks = torch.stack(errors), torch.stack(leaks)
    _gate(leaks.amax(0), 0., "future-frame leakage")
    return dict(device="cpu", dtype="float32", size=size, objects=objects, frames=16,
                max_abs=_gate(errors.amax(0), 1e-5, "full window"),
                per_frame_max_abs=errors.amax(1).tolist(), future_frame_max_abs=float(leaks.max()),
                suffix_cuts=len(leaks), qm=qm)


def _video(size, count, dtype, objects, device, seed):
    # Independent frames make stale inputs, skipped replays and frozen KV
    # writes visible. Neither RNG nor H2D transfer is part of step timing.
    rng = torch.Generator(device=device).manual_seed(seed)
    frames = torch.empty(count + 1, 1, 3, size, size, device=device, dtype=dtype)
    frames.uniform_(-1, 1, generator=rng)
    prompt = torch.zeros(1, objects, size, size, device=device)
    for k in range(objects):
        x = (2*k + 1)*size // (2*objects)
        prompt[:, k, size//4:3*size//4, x-size//6:x+size//6] = 1.
    return frames.unbind(), prompt


def _check_history(stream, count):
    for engine in stream._engines:
        _check_engine_history(engine, count, stream.device)


def _check_engine_history(engine, count, device):
    if (int(engine.step_t) != count + 1 or len(engine.gdn2_states) != 2 or len(engine.kv_banks) != 4
            or not all(torch.isfinite(t).all() and t.count_nonzero() for t in engine.gdn2_states.values())):
        raise RuntimeError("missing or stale temporal state")
    first_bank = next(iter(engine.kv_banks.values()))
    cfg = engine.cfg
    for bank in engine.kv_banks.values():
        if (bank.buf_k.size(2) != bank.L0 + 15 * bank.L or bank.buf_k.shape != bank.buf_v.shape
                or (cfg.asym_kv_mode == "match_causal_full" and bank.L0 != bank.L)):
            raise RuntimeError("wrong KV bank geometry")
        if (not torch.equal(first_bank.step, bank.step) or bank.step.dtype != torch.int64
                or (bank.step > count).any() or ((bank.step[..., 1:] > 0)
                & (bank.step[..., 1:] <= bank.step[..., :-1])).any()):
            raise RuntimeError("invalid or divergent KV timestamps")
        if cfg.kv_policy == "fifo" and count >= 14 and not getattr(cfg, "anchor_warp_min_dice", 0.):
            history = torch.arange(count - 13, count + 1, device=device)
            if not torch.equal(bank.step, history.expand_as(bank.step)):
                raise RuntimeError("wrong KV history after wraparound")


def _ring_check(stream, count, probe):
    state = _qm_state(stream)
    nonzero = _active_gates(stream._student)
    first, change, effect = probe
    if state is None or state.shape != first.shape:
        raise RuntimeError("missing QM state")
    final_change = (state.float() - first.float()).abs().amax((1, 2))
    # Require both motion and a causal effect on the logits for every object.
    activity = torch.stack((change, final_change, *effect.values()))
    if not (activity.isfinite() & (activity > 0)).all():
        raise RuntimeError(f"inactive QM carry: {activity.tolist()}")
    _check_history(stream, count)
    return dict(delta_gates_nonzero=nonzero, query_1_to_2_max_abs=change.tolist(),
                query_1_to_last_max_abs=final_change.tolist(),
                suppressed_logits_max_abs={k: v.tolist() for k, v in effect.items()})


@torch.no_grad()
def _parity(eager, graph, frames, mask):
    if len(frames) < 65:
        raise ValueError("need a prompt and 64 query frames")
    tol = 1e-3 if graph.dtype == torch.bfloat16 else 1e-5
    frames = frames[:65]
    eager_probe = _qm_probe(eager, frames[0], mask, frames[1:3])
    graph_probe = _qm_probe(graph, frames[0], mask, frames[1:3])
    a = eager.reset(frames[0], mask)
    b = graph.reset(frames[0], mask)
    before = graph.replays
    original = [{k: v.clone() for k, v in b.items()}]
    diffs = [_delta(a, b)]
    qm_diffs = []
    ptrs = graph._pointers_now()
    ids = [id(g) for g in graph._graphs]
    for x in frames[1:]:
        a, b = eager.step(x), graph.step(x)
        diffs.append(_delta(a, b))
        qm_diffs.append((_qm_state(eager).float() - _qm_state(graph).float()).abs().amax())
        original.append({k: v.clone() for k, v in b.items()})
    qm = dict(graph=_ring_check(graph, 64, graph_probe), eager=_ring_check(eager, 64, eager_probe))
    qm_max_abs = float(torch.stack(qm_diffs).max())
    if not math.isfinite(qm_max_abs) or qm_max_abs > tol:
        raise RuntimeError(f"graph vs eager QM state exceeded {tol}: {qm_max_abs}")
    if graph.replays - before != 64:
        raise RuntimeError("expected graph replay on every query")
    parity = _gate(torch.stack(diffs).amax(0), tol, "graph vs eager")
    history = next(iter(graph._engine.kv_banks.values())).step.reshape(-1, 14)[0].tolist()
    # Interpose another video with a different anchor, fill its bank, then
    # compare every output of the original episode, including the prompt.
    graph.reset(frames[-1], 1. - mask)
    for x in frames[-2:-22:-1]:
        graph.step(x)
    repeated = graph.reset(frames[0], mask)
    leaks = [_delta(original[0], repeated)]
    for ref, x in zip(original[1:], frames[1:], strict=True):
        leaks.append(_delta(ref, graph.step(x)))
    _gate(torch.stack(leaks).amax(0), 0., "cross-video leak")
    # Re-run the same prefix with a perturbed suffix in the input storage.
    changed = torch.stack(frames)
    changed[33:].neg_()
    future = [_delta(original[0], graph.reset(changed[0], mask))]
    for i in range(1, 65):
        observed = graph.step(changed[i])
        if i <= 32:
            future.append(_delta(original[i], observed))
    _gate(torch.stack(future).amax(0), 0., "future-frame leakage")
    if graph._pointers_now() != ptrs or ids != [id(g) for g in graph._graphs]:
        raise RuntimeError("reset replaced graph or state")
    return dict(dtype=str(graph.dtype), size=mask.size(-1), objects=mask.size(1),
                frames=64, replays=64, tolerance=tol, max_abs=parity, cross_video_max_abs=float(torch.stack(leaks).max()),
                graph_count=len(ids), persistent_reset=True, kv_history=history,
                future_frame_max_abs=float(torch.stack(future).max()),
                state_bytes=graph.state_breakdown(), qm=qm, qm_state_max_abs=qm_max_abs)


def check_graph_parity(student, *, size, dtype, objects=1):
    frames, mask = _video(size, 64, dtype, objects, next(student.parameters()).device, _SEED)
    with (PR2ICUDAGraph128MStreamer(student, dtype=dtype, cuda_graph=False) as eager,
          PR2ICUDAGraph128MStreamer(student, dtype=dtype, cuda_graph=True) as graph):
        return _parity(eager, graph, frames, mask)


def _allocations():
    stats = torch.cuda.memory_stats()
    return {key: stats[key] for key in ("allocation.all.allocated", "allocated_bytes.all.allocated",
                                        "allocated_bytes.all.current", "reserved_bytes.all.current")}


def _frame_percentiles(samples_ms):
    """Inclusive sample quantiles, with FPS computed from individual frame durations."""
    if len(samples_ms) < 2 or not all(math.isfinite(t) and t > 0 for t in samples_ms):
        raise RuntimeError("invalid frame timings")
    fps = [1000 / t for t in samples_ms]
    return dict(median_ms=statistics.median(samples_ms),
                p95_ms=statistics.quantiles(samples_ms, n=20, method="inclusive")[-1],
                median_fps=statistics.median(fps),
                p95_fps=statistics.quantiles(fps, n=20, method="inclusive")[-1])


def _measure(stream, frames, mask, warmup, iters):
    queries = frames[warmup+1:]
    if len(queries) != iters:
        raise ValueError("wrong timed frame count")
    probe = _qm_probe(stream, frames[0], mask, queries[:2])
    stream.reset(frames[0], mask)
    for x in frames[1:warmup+1]:
        stream.step(x)
    # Never time prefix graphs or a partially occupied, quality-gated bank.
    if warmup < 14 or any(not bank.valid.all() for e in stream._engines for bank in e.kv_banks.values()):
        raise RuntimeError("timing requires 14 committed history frames per object")
    initial_history = stream.fifo_step.tolist()
    # Materialize lazy CUDA event handles outside the timed interval.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(iters + 1)]
    for event in events:
        event.record()
    before = stream.replays
    stream_ptrs = stream._pointers_now()
    output_ptrs = [t.data_ptr() for t in stream._outputs.values()]
    torch.cuda.synchronize()
    stats = _allocations()
    prev = torch.cuda.get_sync_debug_mode()
    if stream.cuda_graph:
        torch.cuda.set_sync_debug_mode("error")
    try:
        start = time.perf_counter()
        events[0].record()
        for i, x in enumerate(queries, 1):
            out = stream.step(x)
            events[i].record()
    finally:
        if stream.cuda_graph:
            torch.cuda.set_sync_debug_mode(prev)
    events[-1].synchronize()
    wall = (time.perf_counter() - start) * 1000 / iters
    ms = events[0].elapsed_time(events[-1]) / iters
    samples = [left.elapsed_time(right) for left, right in zip(events, events[1:])]
    delta = {k: v - stats[k] for k, v in _allocations().items()}
    replays = stream.replays - before
    if stream.cuda_graph and (any(delta.values()) or replays != iters
                              or stream_ptrs != stream._pointers_now()
                              or output_ptrs != [v.data_ptr() for v in out.values()]):
        raise RuntimeError(f"non-static graph replay {delta}, {replays=}")
    qm = _ring_check(stream, warmup + iters, probe)
    if not all(torch.isfinite(x).all() for x in out.values()):
        raise RuntimeError("nonfinite timing result")
    return dict(ms_per_frame=ms, fps=1000/ms, wall_ms_per_frame=wall, wall_fps=1000/wall,
                **_frame_percentiles(samples),
                initial_history=initial_history, replays=replays, allocator_deltas=delta, sync_debug=stream.cuda_graph, qm=qm)


def _paired(student, size, warmup, iters):
    dtype = torch.bfloat16
    frames, mask = _video(size, warmup+iters, dtype, 1, next(student.parameters()).device, _SEED + size)
    pairs = {}
    with (PR2ICUDAGraph128MStreamer(student, dtype=dtype, cuda_graph=False) as eager,
          PR2ICUDAGraph128MStreamer(student, dtype=dtype, cuda_graph=True) as graph):
        parity = _parity(eager, graph, frames, mask)
        arms = {"eager": eager, "g63b": graph}
        for direction, order in (("fwd", ("eager", "g63b")), ("rev", ("g63b", "eager"))):
            pair = {}
            for arm in order:
                pair[arm] = _measure(arms[arm], frames, mask, warmup, iters)
                print(size, direction, arm, pair[arm], flush=True)
            pair["speedup"] = pair["g63b"]["fps"] / pair["eager"]["fps"]
            pair["order"] = list(order)
            _gate(_delta(graph._outputs, eager._outputs), 1e-3, "paired final frame")
            pairs[direction] = pair
    avgs = {arm: statistics.fmean(pair[arm]["ms_per_frame"] for pair in pairs.values()) for arm in arms}
    fps, limit = _TARGETS[size]
    passed = all(p["g63b"]["fps"] >= fps and p["g63b"]["ms_per_frame"] <= limit for p in pairs.values())
    return dict(size=size, batch=1, objects=1, k_mem=16, warmup=warmup, iters=iters,
                parity=parity, paired=pairs, eager_fps=1000/avgs["eager"], g63b_fps=1000/avgs["g63b"],
                speedup=avgs["eager"]/avgs["g63b"], target_fps=fps, limit_ms=limit, passed=passed)


def _environment():
    import triton

    expected = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="1",
                    TRITON_DEFAULT_FP_FUSION="1", PYTHONDONTWRITEBYTECODE="1",
                    TMPDIR=str(_WORK))
    if any(os.environ.get(k) != v for k, v in expected.items()):
        raise RuntimeError("use the guarded GPU1 benchmark environment")
    _verify()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (10, 3):
        raise RuntimeError("benchmark requires a single visible GB300")
    return dict(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__), triton=triton.__version__, **expected)


def _hygiene():
    if _MODULE.stat().st_mtime_ns >= _TESTS.stat().st_mtime_ns:
        raise RuntimeError("tests must postdate implementation")
    if subprocess.check_output(["git", "diff", "--name-only", "HEAD"], cwd=_REPO):
        raise RuntimeError("tracked files changed")
    if any(next(p.rglob("*.pyc"), None) for p in (_REPO, _WORK, _verify())):
        raise RuntimeError("unexpected bytecode")


def benchmark(*, warmup=32, iters=128):
    """Run both orders in a single process with identical weights and staged input."""
    if (warmup, iters) != (32, 128):
        raise ValueError("release requires --warmup 32 --iters 128")
    env = _environment()
    _hygiene()
    hashes = files_sha256()
    torch.manual_seed(_SEED)
    student, export = export_clean_student(device="cuda", size=512, train_step=True)
    print("G62 export", export, flush=True)
    gc.collect()
    cpu = _student("cpu", student.config.img_size).eval().requires_grad_(False)
    cpu.load_state_dict(student.state_dict(), strict=True)
    window = check_causal_window(cpu)
    print("Causal window", window, flush=True)
    del cpu
    _provider().reset_runtime_compiled_manifest()
    bench = {str(size): _paired(student, size, warmup, iters) for size in _TARGETS}
    fp32 = check_graph_parity(student, size=512, dtype=torch.float32)
    multi = check_graph_parity(student, size=256, dtype=torch.bfloat16, objects=2)
    audit = audit_sm103a()
    _hygiene()
    if hashes != files_sha256():
        raise RuntimeError("source or checkpoint changed during run")
    report = dict(wave=_WAVE, version=_VERSION, commit=_COMMIT, g62_version=g62._VERSION,
                  stale_sections=[], files_sha256=hashes, source=str(_verify()), allow_live_repo=True,
                  environment=env, seed=_SEED, export=export, causal_window=window,
                  fp32_parity=fp32, k2_parity=multi, ptx_audit=audit, warmup=warmup, iters=iters,
                  timing="CUDA events around step including input copy, excluding prompt reset. "
                         "Each arm starts a new 128-query video after warmup.",
                  kv_policy="full-resolution pinned prompt + FIFO + current",
                  bf16_conv_layout="channels_last",
                  bench=bench, passed=all(row["passed"] for row in bench.values()))
    with tempfile.TemporaryDirectory(dir=_WORK) as tmp:
        stage = Path(tmp) / BENCH_JSON.name
        stage.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.replace(BENCH_JSON)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", required=True)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--iters", type=int, default=128)
    args = parser.parse_args(argv)
    report = benchmark(warmup=args.warmup, iters=args.iters)
    for size, row in report["bench"].items():
        print(size, "eager FPS", row["eager_fps"], "G63B FPS", row["g63b_fps"])
    if not report["passed"]:
        raise SystemExit("G63B FPS gate missed")


if __name__ == "__main__":
    main()
