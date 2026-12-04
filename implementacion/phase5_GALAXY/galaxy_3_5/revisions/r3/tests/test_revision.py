import copy
import numpy as np
import pytest
import torch
from galaxy35.common import initialize
from galaxy35r2.models import DualPredictor
from neurodev_galaxy2.durability import load_checkpoint
from galaxy35r3.models import PAIRS, Predictor, SpatialEncoder, slate_probabilities, slate_utilities, decision_objective
from galaxy35r3.spatial import maps_for, compute
from galaxy35r3.data import normalize
from galaxy35r3.common import put


@pytest.fixture
def dataset():
    initialize()
    torch.manual_seed(71)
    raw = {n: torch.randn(12, d) for n, d in (("resources", 20), ("tabular", 450), ("gradients", 16))}
    raw.update(functional=torch.randn(12, 16, 15), receiver=torch.randn(12, 4, 18),
               functional_mask=torch.ones(12, 16), receiver_mask=torch.ones(12, 4),
               auxiliary_train=torch.zeros(12, 2, 8), auxiliary_check=torch.zeros(12, 2, 8),
               graph={"nodes": torch.randn(12, 2, 3, 186), "mask": torch.ones(12, 2, 3, dtype=torch.bool),
                      "adjacency": torch.zeros(12, 2, 10, 3, 3)})
    return {"inputs": raw, "folds": torch.arange(3).repeat_interleave(4),
            "targets": torch.randn(12, 2), "pool_ids": torch.arange(3).repeat_interleave(4),
            "utilities": torch.randn(3, 12), "source_indices": torch.arange(12),
            "maps": torch.randn(12, 48, 2, 4), "map_mask": torch.ones(12, 48, 1, 1, dtype=torch.bool)}


def test_slate_probabilities_exact():
    scores = torch.zeros(5, 4, requires_grad=True)
    p = slate_probabilities(scores)
    assert torch.allclose(p, torch.full_like(p, 1 / 12))
    assert torch.allclose(p.sum(-1), torch.ones(5))
    assert torch.equal(p, slate_probabilities(scores + 13))
    extreme = slate_probabilities(torch.tensor([[1e4, -1e4, 0., 1.]]))
    assert torch.isfinite(extreme).all() and extreme.sum() == 1


def test_slate_utility_obeys_inner_ties_and_noop():
    pool = {"P": {"inner": {"accuracy": .6}, "outer": {"B": {"accuracy": .5}, "A": {"accuracy": .9}}},
            "candidates": [{"inner": inner, "outer_B": outer, "outer_A": .8, "valid": valid}
                           for inner, outer, valid in ((.6, .9, True), (.7, .8, True), (.7, .4, True), (.99, 1., False))]}
    u = dict(zip(PAIRS, slate_utilities(pool)))
    assert u[(0, 3)] == 0
    assert u[(1, 2)] == pytest.approx(30)
    assert u[(2, 1)] == pytest.approx(-10)
    assert u[(3, 1)] == pytest.approx(30)


def test_decision_gradient_prefers_useful_candidate():
    prediction = torch.zeros(4, 2, requires_grad=True)
    utility = torch.tensor([[10. if 0 in pair else 0. for pair in PAIRS]])
    loss = decision_objective(prediction, torch.zeros_like(prediction), utility)
    loss.backward()
    assert prediction.grad[0, 0] < 0 and (prediction.grad[1:, 0] > 0).all()
    with pytest.raises(ValueError):
        decision_objective(prediction, prediction, torch.zeros(1, 6))


@pytest.mark.parametrize("name", ["D_MLP", "D_ATTN", "G_BASE", "G_MLP", "G_CNN"])
def test_models_finite_and_all_parameters_active(dataset, name):
    from galaxy35r3.training import dimensions
    data, _ = normalize(dataset, np.arange(12) < 8, "cpu")
    model = Predictor(name, dimensions(data))
    out = model(data)
    decision_objective(out, dataset["targets"], dataset["utilities"]).backward()
    assert torch.isfinite(out).all() and model.parameter_count < 100000
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("name,config", [("D_MLP", {"kind": "mlp"}), ("D_ATTN", {"kind": "dual", "recycles": 0})])
def test_same_architecture_as_prior(dataset, name, config):
    from galaxy35r3.training import dimensions
    data, _ = normalize(dataset, np.arange(12) < 8, "cpu")
    torch.manual_seed(3511)
    old = DualPredictor(config, dimensions(data))
    torch.manual_seed(3511)
    new = Predictor(name, dimensions(data))
    assert old.parameter_count == new.parameter_count
    assert torch.equal(old(data), new(data))


def test_map_encoders_same_inputs_similar_capacity():
    a, b = SpatialEncoder("mlp"), SpatialEncoder("cnn")
    na, nb = [sum(p.numel() for p in m.parameters()) for m in (a, b)]
    assert abs(na - nb) / na < .05
    assert a(torch.randn(2, 48, 2, 4)).shape == b(torch.randn(2, 48, 2, 4)).shape == (2, 32)
    with pytest.raises(ValueError):
        a(torch.randn(2, 48, 4, 2))


def test_maps_preserve_geometry_not_channel_order():
    x, p, q, g = [torch.randn(10, 8, 48) for _ in range(4)]
    original = maps_for(x, p, q, g)
    ix = torch.randperm(48)
    assert torch.allclose(original, maps_for(x[:, :, ix], p[:, :, ix], q[:, :, ix], g[:, :, ix]), atol=1e-6)
    sites = torch.tensor([7, 0, 4, 2, 5, 1, 6, 3])
    moved = maps_for(x[:, sites], p[:, sites], q[:, sites], g[:, sites])
    assert torch.allclose(original.flatten(1)[:, sites], moved.flatten(1))
    assert torch.isfinite(maps_for(torch.zeros_like(x), torch.zeros_like(p), torch.zeros_like(q), torch.zeros_like(g))).all()


def test_normalization_never_uses_heldout(dataset):
    train = np.arange(12) < 8
    dataset["map_mask"][:, 12:24] = False
    a, scales = normalize(dataset, train, "cpu")
    other = copy.deepcopy(dataset)
    for n in ("resources", "tabular", "functional", "receiver", "gradients"):
        other["inputs"][n][8:] += 10000
    other["maps"][8:] += 10000
    b, more = normalize(other, train, "cpu")
    assert scales == more and torch.equal(a["maps"][:8], b["maps"][:8])
    assert not a["maps"][:, 12:24].any()


def test_checkpoint_resume_exact_and_idempotent(dataset, tmp_path, monkeypatch):
    from galaxy35r3 import training
    monkeypatch.setattr(training, "EPOCHS", 3)
    def setup(path):
        monkeypatch.setattr(training, "ART", path)
        put(path / "freeze.json", {"fixture": True})
    setup(tmp_path / "whole")
    whole = training.fit("D_ATTN", 1, 3511, dataset, "cpu", float("inf"), lambda: False)
    expected = load_checkpoint(tmp_path / "whole/fits/D_ATTN_fold1_seed3511/checkpoint.json", device=torch.device("cpu"))
    setup(tmp_path / "resumed")
    checks = iter((False, True))
    paused = training.fit("D_ATTN", 1, 3511, dataset, "cpu", float("inf"), lambda: next(checks))
    assert paused["status"] == "PAUSED_RESUMABLE" and paused["epoch"] == 1
    final = training.fit("D_ATTN", 1, 3511, dataset, "cpu", float("inf"), lambda: False)
    actual = load_checkpoint(tmp_path / "resumed/fits/D_ATTN_fold1_seed3511/checkpoint.json", device=torch.device("cpu"))
    assert all(torch.equal(v, actual["model"][k]) for k, v in expected["model"].items())
    assert whole["predictions_pp"] == final["predictions_pp"]
    assert training.fit("D_ATTN", 1, 3511, dataset, "cpu", 0, lambda: True) == final


def test_training_is_independent_of_heldout_labels(dataset, tmp_path, monkeypatch):
    from galaxy35r3 import training
    monkeypatch.setattr(training, "EPOCHS", 2)
    results = []
    for i in range(2):
        path = tmp_path / str(i)
        monkeypatch.setattr(training, "ART", path)
        put(path / "freeze.json", {"fixture": True})
        if i:
            dataset["targets"][4:8] += 500
            dataset["utilities"][1] += 10000 * torch.arange(12)
        results.append(training.fit("D_MLP", 1, 3511, dataset, "cpu", float("inf"), lambda: False))
    assert results[0]["predictions_pp"] == results[1]["predictions_pp"]


@pytest.fixture(scope="module")
def spatial_parent():
    from galaxy35r3.data import load_base
    from galaxy35r2.experiment import parent_for, data_for
    _, pools = load_base()
    pool = next(p for p in pools if p["query"]["mechanism"] == "GRID_EPISODIC")
    parent, panels = parent_for(pool["query"]), data_for(pool["query"])
    return pool, parent, {k: panels[k] for k in ("a_qual", "b_train")}


def test_spatial_probe_purity_episode_and_bound(spatial_parent):
    pool, parent, support = spatial_parent
    parent.gates["P"].grad = torch.tensor(.7)
    rng = torch.get_rng_state().clone()
    result = compute(pool["query"], pool["p_program"], [c["program"] for c in pool["candidates"]], parent, support)
    assert torch.equal(rng, torch.get_rng_state()) and parent.gates["P"].grad == .7
    assert result["parent_unchanged"] and np.asarray(result["maps"]).shape == (4, 48, 2, 4)
    assert result["moment_mask"] == [1, 0, 1, 1]
    assert result["meter"]["backwards"] == 3
    # b_train stores flattened episode calls: 64 rows = 32 complete episodes.
    assert result["meter"]["organism_example_calls"] == 128
    assert result["meter"]["piece_example_calls"] == 512
    assert not np.asarray(result["maps"])[:, 12:24].any()


def test_spatial_rejects_exterior_restores_rng_on_failure(spatial_parent, monkeypatch):
    pool, parent, support = spatial_parent
    with pytest.raises(ValueError):
        compute(pool["query"], pool["p_program"], [c["program"] for c in pool["candidates"]], parent, {**support, "b_eval": support["b_train"]})
    from galaxy35r3 import spatial
    rng = torch.get_rng_state().clone()
    def fail(*args):
        torch.randn(3)
        raise RuntimeError("injected")
    monkeypatch.setattr(spatial, "maps_for", fail)
    with pytest.raises(RuntimeError, match="injected"):
        compute(pool["query"], pool["p_program"], [c["program"] for c in pool["candidates"]], parent, support)
    assert torch.equal(rng, torch.get_rng_state())
