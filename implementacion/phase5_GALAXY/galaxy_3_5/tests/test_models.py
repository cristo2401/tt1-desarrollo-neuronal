import copy

import numpy as np
import pytest
import torch
from galaxy35.analysis import choose, uniform
from galaxy35.common import initialize
from galaxy35.learning import (
    export_estimator,
    fit_member,
    fold_indices,
    predict_exported,
)
from galaxy35.models import CONFIGS, PairPredictor, graph_batch, normalizer, objective
from sklearn.ensemble import ExtraTreesRegressor


def small_graph():
    return {
        "nodes": [[1, 0, 0.2], [0, 1, 0.1], [1, 1, 0.4]],
        "edges": [[0, 2, 0], [1, 2, 1], [2, 1, 3]],
    }


@pytest.mark.parametrize("config", CONFIGS[3:])
def test_predictor_budget_and_node_permutation(config):
    initialize()
    torch.manual_seed(34)
    model = PairPredictor(config, 8, 3).eval()
    assert sum(p.numel() for p in model.parameters()) <= 100_000
    graph = small_graph()
    permutation = [2, 0, 1]
    reverse = {old: new for new, old in enumerate(permutation)}
    reordered = {
        "nodes": [graph["nodes"][i] for i in permutation],
        "edges": [[reverse[a], reverse[b], k] for a, b, k in graph["edges"]],
    }
    x = torch.randn(2, 8)
    with torch.inference_mode():
        a = model(x, graph_batch([(graph, graph)] * 2))
        b = model(x, graph_batch([(reordered, reordered)] * 2))
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)


def test_folds_have_new_blocks_and_new_streams():
    pools = [
        {"query": {"block": f"pilot_SET_{b:02d}", "data_replica": d}}
        for b in range(4)
        for d in range(2)
    ]
    observed = []
    for fold in range(3):
        train, test = fold_indices(pools, fold)
        assert all(pools[i]["query"]["data_replica"] == 0 for i in train)
        assert all(pools[i]["query"]["data_replica"] == 1 for i in test)
        assert not (
            {pools[i]["query"]["block"] for i in train}
            & {pools[i]["query"]["block"] for i in test}
        )
        observed.extend(test)
    assert len(observed) == len(set(observed)) == 4


def test_normalizer_and_missing_head_loss():
    center, scale = normalizer(np.array([[1, 2], [1, 4]], np.float32))
    np.testing.assert_array_equal(center, [1, 3])
    np.testing.assert_array_equal(scale, [1, 1])
    prediction = torch.ones(2, 3, requires_grad=True)
    target = torch.tensor([[0, 0, float("nan")], [0, 0, float("nan")]])
    objective(prediction, target).backward()
    assert torch.equal(prediction.grad[:, 2], torch.zeros(2))


def test_portable_tree_matches_sklearn():
    rng = np.random.default_rng(35)
    x, y = rng.normal(size=(50, 5)).astype(np.float32), rng.normal(size=(50, 3))
    estimator = ExtraTreesRegressor(n_estimators=4, max_depth=3, random_state=3).fit(
        x, y
    )
    np.testing.assert_allclose(
        predict_exported(export_estimator(estimator, "tree"), x), estimator.predict(x)
    )


def test_predictor_resume_exact(tmp_path):
    initialize()
    rng = np.random.default_rng(25)
    x, y = (
        rng.normal(size=(8, 8)).astype(np.float32),
        rng.normal(size=(8, 3)).astype(np.float32),
    )
    graphs = [(small_graph(), small_graph())] * 8
    kwargs = {
        "config": {"name": "test", "kind": "attention", "recycles": 1},
        "x_train": x,
        "y_train": y,
        "g_train": graphs,
        "x_test": x,
        "g_test": graphs,
        "seed": 37,
        "epochs": 5,
    }
    uninterrupted = fit_member(**kwargs, directory=tmp_path / "complete")
    interrupted = fit_member(**kwargs, directory=tmp_path / "resume", pause_after=2)
    assert interrupted["status"] == "PAUSED"
    resumed = fit_member(**kwargs, directory=tmp_path / "resume")
    np.testing.assert_array_equal(
        uninterrupted["prediction_pp"], resumed["prediction_pp"]
    )
    changed = copy.deepcopy(kwargs)
    changed["seed"] = 36
    with pytest.raises(ValueError, match="identity"):
        fit_member(**changed, directory=tmp_path / "resume")


def test_internal_choice_and_failures_not_outer_oracle():
    pool = {
        "P": {
            "inner": {"accuracy": 0.6},
            "outer": {"A": {"accuracy": 0.8}, "B": {"accuracy": 0.5}},
        },
        "candidates": [
            {"valid": True, "inner": 0.6, "outer_B": 1.0, "outer_A": 1.0},
            {"valid": False, "inner": None, "outer_B": None, "outer_A": None},
            {"valid": True, "inner": 0.7, "outer_B": 0.4, "outer_A": 0.7},
            {"valid": True, "inner": 0.8, "outer_B": 0.9, "outer_A": 0.6},
        ],
    }
    assert choose(pool, [0, 1, 3])["choice"] is None
    assert choose(pool, [2, 0])["choice"] == 2
    assert uniform(pool)["B"] == pytest.approx((0.5 * 2 + 0.4 * 4 + 0.9 * 6) / 12)
