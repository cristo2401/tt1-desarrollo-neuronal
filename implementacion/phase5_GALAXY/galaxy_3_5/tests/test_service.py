import copy

import numpy as np
import pytest
import torch
from galaxy35.catalog import queries
from galaxy35.common import ART, initialize
from galaxy35.experiment import data_for, load_parent
from galaxy35.service import ShadowService
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.twins import module_sha256


@pytest.fixture
def consultation():
    initialize()
    output = ART / "pilot"
    if not (output / "learning/results.json").exists():
        pytest.skip("integration needs the completed pilot, never trains it implicitly")
    catalog = load_json(output / "catalog.json")
    q = queries(catalog)[0]
    block = next(b for b in catalog["blocks"] if b["id"] == q["block"])
    data = data_for(q)
    return (
        output,
        q,
        block,
        load_parent(q, output, "cpu"),
        {k: data[k] for k in ("a_qual", "b_train")},
    )


@pytest.mark.parametrize("config", ["ridge", "tree", "attention_1"])
def test_shadow_is_readonly_uncalibrated_and_reloadable(consultation, config):
    output, q, block, parent, support = consultation
    rng = torch.get_rng_state().clone()
    service = ShadowService(output / "learning", config=config)
    assert torch.equal(rng, torch.get_rng_state())
    before = module_sha256(parent)
    result = service.query(
        q, block["members"][0], block["members"][1:], parent, support
    )
    assert result["status"] == "SHADOW_DEVELOPMENT_ONLY"
    assert result["calibrated_intervals"] is None and result["ood_calibration"] is None
    assert result["memory_head"] is None and not result["automatic_deployment_allowed"]
    assert module_sha256(parent) == before and torch.equal(rng, torch.get_rng_state())
    assert sorted(result["ranking"]) == [0, 1, 2, 3]
    assert result["required_operational_adaptations"] == 3
    assert np.isfinite([r["marginal_B"] for r in result["effects"]]).all()
    again = service.query(q, block["members"][0], block["members"][1:], parent, support)
    assert result["effects"] == again["effects"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"budget": True},
        {"horizon": 512},
        {"resource_limits": {"resident_parameters": float("nan")}},
        {"resource_limits": {"unverified": 5}},
    ],
)
def test_shadow_rejects_bad_budget_or_limits(consultation, kwargs):
    output, q, block, parent, support = consultation
    service = ShadowService(output / "learning")
    with pytest.raises(ValueError):
        service.query(
            q, block["members"][0], block["members"][1:], parent, support, **kwargs
        )


def test_shadow_rejects_established_extrapolation_and_altered_topology(consultation):
    output, q, block, parent, support = consultation
    service = ShadowService(output / "learning")
    with pytest.raises(ValueError, match="established"):
        service.query(
            {**q, "regime": "E_PLASTIC"},
            block["members"][0],
            block["members"][1:],
            parent,
            support,
        )
    altered = copy.deepcopy(parent)
    altered.head["body"][1] = torch.nn.ReLU()
    with pytest.raises(ValueError, match="topology"):
        service.query(q, block["members"][0], block["members"][1:], altered, support)
    altered = copy.deepcopy(parent)
    altered.head["readout"][0] = torch.nn.Identity()
    with pytest.raises(ValueError, match="readout"):
        service.query(q, block["members"][0], block["members"][1:], altered, support)
    with pytest.raises(ValueError, match="mapping"):
        service.query(
            q,
            block["members"][0],
            block["members"][1:],
            parent,
            support,
            resource_limits=[],
        )
    with torch.no_grad():
        parent.gates["P"].fill_(0.1)
    with pytest.raises(ValueError, match="neutral"):
        service.query(q, block["members"][0], block["members"][1:], parent, support)
