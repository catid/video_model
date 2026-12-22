"""CPU coverage for per-parameter learning rates in Muon and auxiliary AdamW."""
from pathlib import Path

import pytest
import torch
from torch import nn

with pytest.MonkeyPatch.context() as imports:
    imports.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from src.optim.muon import build_muon_optimizer, build_muon_param_groups


def test_ablation_groups_and_backbone_scaling():
    model = nn.Module()
    model.backbone = nn.Linear(32, 32)
    model.absent_null_sink = nn.Parameter(torch.zeros(32))
    model.occ_freeze_scale = nn.Parameter(torch.ones(()))
    model.occ_freeze_bias = nn.Parameter(torch.zeros(()))
    for param in model.parameters(recurse=False):
        param._no_weight_decay = True
    model.absent_null_sink._muon_lr_scale = 25.
    model.backbone.weight._lr_scale = 3.
    groups = build_muon_param_groups(model, lr=.001, muon_lr=.01, backbone_lr_scale=.5,
                                     weight_decay=.2, respect_param_lr_scale=True)
    by_id = {id(p): group for group in groups for p in group["params"]}
    assert len(by_id) == sum(len(group["params"]) for group in groups) == 5
    for param in model.parameters(recurse=False):
        group = by_id[id(param)]
        assert not group["use_muon"] and group["weight_decay"] == 0.
        assert group["lr"] == group["base_lr"] == (.025 if param is model.absent_null_sink else .001)
    assert len(by_id[id(model.absent_null_sink)]["params"]) == 1
    weight = by_id[id(model.backbone.weight)]
    assert weight["use_muon"] and weight["lr"] == weight["base_lr"] == .015
    assert by_id[id(model.backbone.bias)]["lr"] == .0005


def test_default_scale_preserves_groups():
    model = nn.Linear(32, 32)
    baseline = build_muon_param_groups(model)
    for param in model.parameters():
        param._lr_scale = 1.
    assert build_muon_param_groups(model) == baseline


@pytest.mark.parametrize("bad", [0, -1., float("inf"), float("nan"), True, False, "2", None])
@pytest.mark.parametrize("attribute", ["_muon_lr_scale", "_lr_scale"])
def test_invalid_parameter_scale(bad, attribute):
    model = nn.Linear(32, 32)
    setattr(model.bias, attribute, bad)
    with pytest.raises(ValueError, match="_lr_scale"):
        build_muon_param_groups(model, respect_param_lr_scale=attribute == "_lr_scale")


def test_zero_lr_preserves_scaled_group_order_and_resume():
    model = nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 32))
    projector = nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 32))
    for module in (model, projector):
        for param in module[1].parameters():
            param._muon_lr_scale = 25.

    def groups(lr):
        return build_muon_param_groups(model, projectors=projector, lr=lr, muon_lr=lr)

    warmup, positive = groups(0.), groups(.001)
    assert len(warmup) == len(positive) == 8
    for zero, live in zip(warmup, positive, strict=True):
        assert zero["lr"] == zero["base_lr"] == 0.
        assert [id(p) for p in zero["params"]] == [id(p) for p in live["params"]]
        assert zero["_lr_scale_applied"] and live["_lr_scale_applied"]
    torch.optim.AdamW(warmup).load_state_dict(torch.optim.AdamW(positive).state_dict())


def test_generic_lr_scale_is_opt_in_and_muon_scale_wins():
    model = nn.Linear(32, 32)
    model.bias._lr_scale = 3.

    def bias_lr(**options):
        opt = build_muon_optimizer(model, lr=.001, **options)
        return next(group["lr"] for group in opt.param_groups if group["params"][0] is model.bias)

    assert bias_lr() == .001
    assert bias_lr(respect_param_lr_scale=True) == .003
    model.bias._muon_lr_scale = 25.
    assert bias_lr() == bias_lr(respect_param_lr_scale=True) == .025


def test_stock_128m_populated_legacy_muon_resume(monkeypatch):
    import subprocess
    from types import ModuleType

    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root.parent / "cache/walnut_pr2k_src/src"))
    from gb300_speedup_lab.walnut_h4k4_lab import g65_pr2i_g62_stage3_train_accel_sm103 as g

    # Execute the frozen optimizer in memory so the checkpoint layout is
    # independent of any changes to the current group builder.
    legacy = ModuleType("legacy_muon")
    path = "1b93ba2:hyena_attn_128m/src/optim/muon.py"
    source = subprocess.check_output(["git", "show", path], cwd=root)
    exec(compile(source, path, "exec"), vars(legacy))
    raw = g._student(torch.device("cpu"), 64)
    assert sum(hasattr(p, "_lr_scale") for p in raw.parameters()) == 8
    opt = legacy.build_muon_optimizer(raw, lr=.001, fused_adamw=False)
    restored = build_muon_optimizer(raw, lr=.001, fused_adamw=False)
    assert [(group["use_muon"], group["weight_decay"], len(group["params"]))
            for group in restored.param_groups] == [(True, .05, 75), (False, 0., 197), (False, .05, 51)]
    for before, after in zip(opt.param_groups, restored.param_groups, strict=True):
        assert [id(p) for p in before["params"]] == [id(p) for p in after["params"]]
        assert before["lr"] == after["lr"] == .001
        param = min(before["params"], key=torch.Tensor.numel)
        param.grad = torch.ones_like(param)
    opt.step()
    assert len(opt.state) == 3
    restored.load_state_dict(opt.state_dict())
    for param, moments in opt.state.items():
        for key, value in moments.items():
            torch.testing.assert_close(restored.state[param][key], value)
    g.prepare_g65_student_for_ddp(raw, qm_absent_null_sink=True, qm_absent_null_sink_lr_scale=25.)
    groups = build_muon_optimizer(raw, lr=.001).param_groups
    sink = raw.qm_refiner.absent_null_sink
    assert len(groups) == 4 and next(gr["lr"] for gr in groups if gr["params"][0] is sink) == .025
