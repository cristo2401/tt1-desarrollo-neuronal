import copy

import pytest
import torch
from compatibility_r1 import CompatibilityEvaluatorR1
from galaxy3r1.catalog import queries
from galaxy3r1.common import ART, initialize
from galaxy3r1.trials import data_for, load_parent, trial_seeds
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.twins import module_sha256


def test_frozen_consultation_never_changes_parent_and_checks_contract():
    initialize()
    if not (ART / "reserved_freeze.json").exists():
        pytest.skip("R1 model not yet sealed")
    q = next(q for q in queries(load_json(ART / "catalog.json"), "development") if q["trainable"])
    parent, data = load_parent(q), data_for(q)
    for p in parent.parameters():
        p.grad = torch.ones_like(p)
    rng, before = torch.get_rng_state().clone(), module_sha256(parent)
    state = copy.deepcopy(parent.state_dict())
    model = CompatibilityEvaluatorR1()
    options = {"piece_seed": trial_seeds(q)["piece"], "lesion_seed": trial_seeds(q)["host"]}
    support = {k: data[k] for k in ("a_qual", "b_train")}
    for profile in ("acquisition", "balanced", "conservative"):
        result = model.query(q, parent, support, profile=profile, **options)
        assert not result["automatic_deployment_allowed"]
        assert len(result["effects"]) == 6 and result["optimizer_steps"] == 0
    assert torch.equal(torch.get_rng_state(), rng) and module_sha256(parent) == before
    assert all(torch.equal(v, parent.state_dict()[k]) for k, v in state.items())
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in parent.parameters())
    result = model.query(q, parent, support, resource_limits={"resident_parameters": 0}, **options)
    assert result["recommendation"] == "REJECT_RESOURCE_LIMIT"
    with pytest.raises(ValueError, match="invalid resource"):
        model.query(
            q, parent, support, resource_limits={"resident_parameters": float("nan")}, **options
        )
    with pytest.raises(ValueError, match="does not match"):
        model.query({**q, "width": 999}, parent, support, **options)
