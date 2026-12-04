# ruff: noqa: F811 - pytest fixture arguments intentionally shadow imported fixtures
import copy
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from galaxy35.common import initialize
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint
from test_features_models import network_data, observed  # noqa: F401 - shared fixtures

from galaxy35r2.common import put
from galaxy35r2.learning import normalized_inputs, reserve_fit
from galaxy35r2.models import CONFIGS, DualPredictor


def test_fold_normalization_cannot_see_holdout(network_data):
    _, data = network_data
    raw = {k: v for k, v in data.items()}
    raw["auxiliary_train"] = torch.zeros(4, 2, 8)
    raw["auxiliary_check"] = torch.zeros(4, 2, 8)
    train = np.array([True, True, False, False])
    _, scales = normalized_inputs(raw, train, "cpu")
    changed = copy.deepcopy(raw)
    for name in ("functional", "receiver", "resources", "gradients", "tabular"):
        changed[name][2:] += 100
    _, other = normalized_inputs(changed, train, "cpu")
    assert scales == other


def test_evaluator_resume_exact_and_finite_budget(tmp_path, monkeypatch, network_data):
    from galaxy35r2 import learning

    _, data = network_data
    inputs = {
        k: {kk: vv.repeat(3, *([1] * (vv.ndim - 1))) for kk, vv in v.items()}
        if isinstance(v, dict)
        else v.repeat(3, *([1] * (v.ndim - 1)))
        for k, v in data.items()
    }
    inputs["auxiliary_train"] = torch.zeros(12, 2, 8)
    inputs["auxiliary_check"] = torch.zeros(12, 2, 8)
    dataset = {
        "inputs": inputs,
        "targets": torch.tensor([[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0], [2.0, -1.0]] * 3),
        "folds": torch.arange(3).repeat_interleave(4),
        "pool_ids": torch.arange(3).repeat_interleave(4),
    }
    monkeypatch.setattr(learning, "initialize_worker", lambda _: initialize())
    monkeypatch.setitem(learning.HYPER, "epochs", 2)

    def setup(root):
        monkeypatch.setattr(learning, "ART", root)
        put(root / "learning/freeze.json", {"technical_test": True})
        save_checkpoint(root / "learning/dataset.json", dataset)

    setup(tmp_path / "whole")
    result = learning.fit_member((CONFIGS[4], 1, 3511, "cpu", float("inf")))
    assert result["status"] == "COMPLETE", result
    whole = load_checkpoint(
        tmp_path / "whole/learning/C4_fold1_seed3511/checkpoint.json",
        device=torch.device("cpu"),
    )
    setup(tmp_path / "resumed")
    counter = iter(range(20))
    monkeypatch.setattr(
        learning, "time", SimpleNamespace(perf_counter=lambda: next(counter))
    )
    paused = learning.fit_member((CONFIGS[4], 1, 3511, "cpu", 1.5))
    assert paused["status"] == "PAUSED_RESUMABLE"
    monkeypatch.setattr(learning, "time", time)
    result = learning.fit_member((CONFIGS[4], 1, 3511, "cpu", float("inf")))
    assert result["status"] == "COMPLETE", result
    resumed = load_checkpoint(
        tmp_path / "resumed/learning/C4_fold1_seed3511/checkpoint.json",
        device=torch.device("cpu"),
    )
    assert all(torch.equal(v, resumed["model"][k]) for k, v in whole["model"].items())
    with pytest.raises(RuntimeError, match="budget"):
        reserve_fit("forbidden_extra", "supervised", limit=1)


def test_cuda_attention_backward(network_data):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dims, data = network_data
    inputs = {
        k: {kk: vv.cuda() for kk, vv in v.items()} if isinstance(v, dict) else v.cuda()
        for k, v in data.items()
    }
    model = DualPredictor(CONFIGS[6], dims).cuda()
    result = model(inputs)
    result.square().mean().backward()
    assert torch.isfinite(result).all()
