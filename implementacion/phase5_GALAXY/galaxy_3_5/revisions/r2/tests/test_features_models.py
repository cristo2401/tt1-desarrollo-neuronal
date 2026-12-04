import copy

import numpy as np
import pytest
import torch
from galaxy2_r14.core import panels
from galaxy35.common import capture_rng, initialize
from galaxy35.graph import encode
from neurodev_galaxy2.twins import module_sha256
from test_core import piece

from galaxy35r2.common import settings
from galaxy35r2.contracts import ProbeMeter, validate_effects
from galaxy35r2.features import compute
from galaxy35r2.models import (
    CONFIGS,
    CrossRefine,
    DualPredictor,
    batch,
    fit_normalizers,
    row_features,
)
from galaxy35r2.runtime import EstablishedCarrier


@pytest.fixture(scope="module")
def observed():
    initialize()
    p = piece()
    p["graph"] = encode(p)
    q = {"layout": "SET", "insertion": "PRE_BODY", "regime": "E_PLASTIC", "init": 0}
    host = EstablishedCarrier(5, "PRE_BODY", layout="SET").install("P", p, seed=6)
    with torch.no_grad():
        host.gates["P"].fill_(0.2)
    data = panels(352016, "SET_EPISODIC", settings())
    support = {k: data[k] for k in ("a_qual", "b_train")}
    return q, p, host, support


def test_established_probe_purity_and_budget(observed):
    q, p, host, support = observed
    before = module_sha256(host)
    host.gates["P"].grad = torch.tensor(0.7)
    rng = capture_rng()
    features = compute(q, p, [p] * 4, host, support)
    assert module_sha256(host) == before
    assert torch.equal(host.gates["P"].grad, torch.tensor(0.7))
    assert torch.equal(rng["torch"], torch.get_rng_state())
    assert features["meter"] == {
        "organism_example_calls": 640,
        "piece_example_calls": 960,
        "backwards": 16,
    }
    assert all(
        r["gradients"][0] == 1 and r["gradients"][8] == 1
        for r in features["candidates"]
    )
    frozen = copy.deepcopy(host)
    frozen.freeze_slot("P")
    f = compute({**q, "regime": "E_FROZEN"}, p, [p] * 4, frozen, support)
    assert all(
        r["gradients"][0] == 0 and r["gradients"][8] == 0 for r in f["candidates"]
    )
    assert all(
        r["gradients"][4] == 1 and r["gradients"][12] == 1 for r in f["candidates"]
    )


def test_probes_reject_exterior_and_restore_after_failure(observed, monkeypatch):
    q, p, host, support = observed
    with pytest.raises(ValueError):
        compute(q, p, [p] * 4, host, {**support, "b_eval": support["b_train"]})
    import galaxy35r2.features as module

    before, rng = module_sha256(host), torch.get_rng_state().clone()

    def failure(*args):
        torch.randn(10)
        raise RuntimeError("injected failure")

    monkeypatch.setattr(module, "gradient_probe", failure)
    with pytest.raises(RuntimeError, match="injected"):
        compute(q, p, [p] * 4, host, support)
    assert module_sha256(host) == before and torch.equal(rng, torch.get_rng_state())


@pytest.fixture(scope="module")
def network_data(observed):
    q, p, host, support = observed
    f = compute(q, p, [p] * 4, host, support)
    pair = (p["graph"], p["graph"])
    rows = [row_features(pair, r) for r in f["candidates"]]
    scales = fit_normalizers(rows)
    d = batch(rows, [pair] * 4, scales)
    dims = {
        k: d[k].shape[-1]
        for k in ("functional", "receiver", "resources", "gradients", "tabular")
    }
    dims["nodes"] = d["graph"]["nodes"].shape[-1]
    return dims, d


@pytest.mark.parametrize(
    "configuration",
    [c for c in CONFIGS if c["kind"] != "ridge"],
    ids=lambda c: c["name"],
)
def test_architectures_finite_bounded_and_recycles(network_data, configuration):
    dims, d = network_data
    torch.manual_seed(1)
    model = DualPredictor(configuration, dims)
    result = model(d)
    assert result.shape == (4, 2) and torch.isfinite(result).all()
    assert model.parameter_count <= 100000
    if configuration["kind"] != "mlp":
        assert model.mixes_last_call == 1 + configuration.get("recycles", 0)
    result.square().mean().backward()


def test_node_permutation_padding_and_zero_refinement(network_data):
    dims, d = network_data
    torch.manual_seed(2)
    m = DualPredictor(CONFIGS[6], dims).eval()
    reference = m(d)
    other = copy.deepcopy(d)
    g = other["graph"]
    order = torch.arange(g["nodes"].shape[2] - 1, -1, -1)
    g["nodes"], g["mask"] = g["nodes"][:, :, order], g["mask"][:, :, order]
    g["adjacency"] = g["adjacency"][:, :, :, order][:, :, :, :, order]
    assert torch.allclose(reference, m(other), atol=1e-6, rtol=1e-6)
    g["nodes"] = torch.nn.functional.pad(g["nodes"], (0, 0, 0, 3), value=99)
    g["mask"] = torch.nn.functional.pad(g["mask"], (0, 3))
    g["adjacency"] = torch.nn.functional.pad(g["adjacency"], (0, 3, 0, 3))
    assert torch.allclose(reference, m(other), atol=1e-6, rtol=1e-6)
    refiner = CrossRefine(32)
    q, k = torch.randn(2, 3, 32), torch.randn(2, 5, 32)
    assert torch.equal(
        q, refiner(q, k, torch.ones(2, 5, dtype=torch.bool), correction_scale=0)
    )


def test_E_bounds_and_meter_fail_closed():
    assert validate_effects([[100, -100]]).shape == (1, 2)
    for invalid in ([[101, 0]], [[np.nan, 0]], [[1, 2, 3]]):
        with pytest.raises(ValueError):
            validate_effects(invalid)
    with pytest.raises(ValueError):
        ProbeMeter(backwards=17).validate()


def test_train_only_N1_constants(network_data):
    from galaxy35r1n.numerics import normalizer

    x = np.full((10000, 2), 0.1, dtype=np.float32)
    center, scale = normalizer(x)
    assert np.all((x - center) / scale == 0)
