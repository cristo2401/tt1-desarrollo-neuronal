import copy

import numpy as np
import pytest
import torch
from galaxy3r2.catalog import queries
from galaxy3r2.common import ART as R2
from galaxy3r2.common import query_key, seeds
from galaxy3r2.experiment import data_for, load_parent
from galaxy3r3.benchmark import expected_uniform
from galaxy3r3.identity import FunctionalIndex, compare_programs
from galaxy3r3.service import CompatibilityService, FrozenPredictor, validate_support
from galaxy3r3.uncertainty import SupportGeometry, grouped_radius, support_distance
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.twins import module_sha256

from galaxy3.common import initialize


@pytest.fixture(scope="module")
def case():
    initialize()
    qs = queries(load_json(R2 / "catalog.json"))
    q = next(
        q
        for q in qs
        if q["regime"] == "transfer"
        and q["mechanism"] == "SET_COPY"
        and any(g["kind"] == "LINEAR" for g in q["genome"]["genes"])
    )
    return q, load_parent(q), data_for(q)


@pytest.fixture(scope="module", params=("v1", "r1"))
def service(request):
    return CompatibilityService(request.param)


def test_query_preserves_modes_weights_gradients_rng_and_masks(case, service):
    q, original, data = case
    parent = copy.deepcopy(original).train()
    parent.head["readout"].eval()  # Deliberately mixed modes must survive consultation.
    for p in parent.parameters():
        p.grad = torch.ones_like(p)
    before, rng = module_sha256(parent), torch.get_rng_state().clone()
    modes = [m.training for m in parent.modules()]
    result = service.query(
        q, parent, {k: data[k] for k in ("a_qual", "b_train")}, piece_seed=seeds(q)["piece"]
    )
    assert not result["automatic_deployment_allowed"] and result["optimizer_steps"] == 0
    assert result["effects"]["repair_auc_delta"]["mean"] is None
    assert result["effects"]["natural_minus_reset"]["mean"] is None
    assert [m.training for m in parent.modules()] == modes
    assert module_sha256(parent) == before and torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in parent.parameters())


@pytest.mark.parametrize("bound", [float("nan"), float("inf"), -1, True, "100"])
def test_invalid_limits_fail_closed(case, service, bound):
    q, parent, _ = case
    with pytest.raises(ValueError, match="resource limit"):
        service.query(q, parent, {}, piece_seed=1, resource_limits={"resident_parameters": bound})


def test_resource_rejection_precedes_probes(case, service, monkeypatch):
    import galaxy3r3.service as api

    q, parent, _ = case
    monkeypatch.setattr(api, "compute", lambda *a: pytest.fail("no probe after hard rejection"))
    r = service.query(q, parent, {}, piece_seed=1, resource_limits={"resident_parameters": 0})
    assert r["recommendation"] == "REJECT_RESOURCE_LIMIT" and not r["hard_valid"]


def test_no_future_lesion_in_any_prelesion_effect_or_ood(case, service):
    q, _, _ = case
    f = load_json(R2 / "features" / (query_key(q) + ".json"))["features"]
    altered = {**f, "d_accuracy": float("nan"), "d_logits_max": 1e100}
    assert service.predictor.predict(f) == service.predictor.predict(altered)
    assert service.predictor.distance(f) == service.predictor.distance(altered)


def test_final_panels_cannot_be_relabelled_as_support(case):
    q, _, data = case
    for support in (
        {"a_qual": data["a_eval"], "b_train": data["b_train"]},
        {"a_qual": data["a_qual"], "b_train": data["b_eval"]},
        {k: data[k] for k in ("a_qual", "b_train", "b_eval")},
    ):
        with pytest.raises(ValueError):
            validate_support(support, q["genome"]["layout"])


def test_mutated_panel_hash_is_rejected(case):
    q, _, data = case
    panel = copy.deepcopy(data["b_train"])
    panel.device_tensors(torch.device("cpu"))[0][0, 0, 0] += 1
    with pytest.raises(ValueError, match="provenance hash"):
        validate_support({"a_qual": data["a_qual"], "b_train": panel}, q["genome"]["layout"])


@pytest.mark.parametrize(
    "options", [{"adaptation_updates": 1024}, {"optimizer": "SGD"}, {"profile": "repair"}]
)
def test_unsupported_training_regime(case, service, options):
    q, parent, _ = case
    with pytest.raises(ValueError):
        service.query(q, parent, {}, piece_seed=1, **options)


def test_receiver_mismatch_and_modified_architecture(case, service):
    q, parent, _ = case
    with pytest.raises(ValueError, match="does not match"):
        service.query({**q, "width": 999}, parent, {}, piece_seed=1)
    changed = copy.deepcopy(parent)
    changed.head["body"][1] = torch.nn.ReLU()
    with pytest.raises(ValueError, match="architecture"):
        service.query(q, changed, {}, piece_seed=1)


def test_numerical_failure_on_clone_preserves_original(case, service, monkeypatch):
    import galaxy3r3.service as api

    q, original, data = case
    parent = copy.deepcopy(original).train()
    before, rng = module_sha256(parent), torch.get_rng_state().clone()

    def fail(q, shadow, *args):
        with torch.no_grad():
            next(shadow.parameters()).add_(1)
        torch.rand(10)
        raise FloatingPointError("synthetic technical exception")

    monkeypatch.setattr(api, "compute", fail)
    with pytest.raises(FloatingPointError):
        service.query(q, parent, {k: data[k] for k in ("a_qual", "b_train")}, piece_seed=1)
    assert parent.training and module_sha256(parent) == before
    assert torch.equal(rng, torch.get_rng_state())


def test_insufficient_finite_calibration_quantile():
    assert grouped_radius([[0.1]] * 8)["radius"] is None
    assert grouped_radius([[0.1]] * 9)["radius"] == 0.1
    assert grouped_radius([])["radius"] is None
    with pytest.raises(ValueError):
        grouped_radius([[float("nan")]])
    with pytest.raises(ValueError, match="future lesion"):
        support_distance({"d_accuracy": 1}, ["d_accuracy"], [0], [1])


def test_program_identity_is_not_instance_merge(case):
    q, _, _ = case
    result = compare_programs(q, copy.deepcopy(q))
    assert result["exact_canonical_program_match"] and not result["safe_to_merge_trained_instances"]
    references = [
        {"id": n, "partition": "development", "features": {"s_x": 1.0}}
        for n in ("different_program_A", "different_program_B")
    ]
    index = FunctionalIndex(references)
    neighbors = index.neighbors({"s_x": 1.0})
    assert len(neighbors) == 2 and all(not n["delete_or_merge_allowed"] for n in neighbors)
    with pytest.raises(ValueError, match="development"):
        FunctionalIndex([{**references[0], "partition": "reserved"}])


def test_uniform_expectation_integrates_ties_without_looking_at_outer():
    rows = [
        {
            "key": "a",
            "group": "g",
            "noop": False,
            "failure": None,
            "innerB": 0.1,
            "labels": [0.4, -100],
        },
        {
            "key": "b",
            "group": "g",
            "noop": False,
            "failure": None,
            "innerB": 0.1,
            "labels": [-0.2, 100],
        },
        {"key": "noop", "group": "g", "noop": True, "failure": None, "innerB": 0, "labels": [0, 0]},
    ]
    assert np.isclose(expected_uniform(rows)["g"], 0.1)
    rows[0]["labels"][1] = 100000
    assert np.isclose(expected_uniform(rows)["g"], 0.1)


def test_r2_not_silently_promoted():
    with pytest.raises(ValueError, match="no promoted"):
        FrozenPredictor("r2")


def test_novel_constant_cannot_inflate_distance_threshold():
    geometry = SupportGeometry(
        ["p_variable", "p_constant"], [0, 0], [1, 1e-6], [{"p_variable": 1.0, "p_constant": 1.0}]
    )
    assert geometry.limit == 5.0 and geometry.calibration_novel_rows == 1
    assert geometry.status({"p_variable": 0.0, "p_constant": 1.0})["ood"]
    assert geometry.status({"p_variable": 6.0, "p_constant": 0.0})["ood"]
    assert not geometry.status({"p_variable": 1.0, "p_constant": 0.0})["ood"]


def test_head_predictions_match_frozen_models(case, service):
    from galaxy3r1.common import ART as R1
    from galaxy3r1.features import compute

    from galaxy3.common import ART as V1
    from galaxy3.models import load_predictor

    q, parent, data = case
    f, failure = compute(q, copy.deepcopy(parent), data, seeds(q)["piece"], seeds(q)["host"])
    assert failure is None
    version = service.predictor.version
    saved = load_predictor((V1 if version == "v1" else R1) / "learning/learned/model.json")
    if version == "v1":
        original = saved[0].predict(np.array([[f[n] for n in saved[0].names]]))[0]
    else:
        original = saved.predict(np.array([[f[n] for n in saved.names]]))[0][0]
    reviewed = service.predictor.predict(f)
    assert np.allclose([reviewed[i] for i in (0, 1, 2, 4, 5)], original[[0, 1, 2, 4, 5]])
