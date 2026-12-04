import copy

import pytest
import torch
from compatibility import CompatibilityEvaluator
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.twins import module_sha256

from galaxy3.catalog import queries
from galaxy3.common import ART, initialize
from galaxy3.trials import data_for, load_parent, trial_seeds


def test_read_only_frozen_query_and_resource_rejection():
    initialize()
    if not (ART / "reserved_freeze.json").exists():
        pytest.skip("reserved model not sealed yet")
    q = next(
        q
        for q in queries(load_json(ART / "catalog.json"), "development")
        if any(g["kind"] == "LINEAR" for g in q["genome"]["genes"])
    )
    parent = load_parent(q)
    data = data_for(q)
    support = {k: data[k] for k in ("a_qual", "b_train")}
    state = copy.deepcopy(parent.state_dict())
    before = module_sha256(parent)
    rng = torch.get_rng_state().clone()
    model = CompatibilityEvaluator()
    kwargs = {"piece_seed": trial_seeds(q)["piece"], "lesion_seed": trial_seeds(q)["host"]}
    prediction = model.query(q, parent, support, **kwargs)
    assert not prediction["automatic_deployment_allowed"]
    assert len(prediction["effects"]) == 6
    assert module_sha256(parent) == before
    assert all(torch.equal(v, parent.state_dict()[k]) for k, v in state.items())
    assert torch.equal(torch.get_rng_state(), rng)
    rejected = model.query(q, parent, support, resource_limits={"resident_parameters": 0}, **kwargs)
    assert rejected["recommendation"] == "REJECT_RESOURCE_LIMIT"
