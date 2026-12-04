import copy
from types import SimpleNamespace

import pytest
import torch
from galaxy2_r14.core import panels
from galaxy35.common import initialize
from galaxy35.runtime import transaction
from galaxy35.training import fit
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, verify_program
from neurodev_galaxy2.twins import module_sha256

from galaxy35r2.catalog import design, queries, seeds
from galaxy35r2.common import check_establishment, settings
from galaxy35r2.experiment import controls
from galaxy35r2.runtime import (
    EstablishedCarrier,
    assert_neutral_episode,
    mask_contribution,
    restore_model,
    use_probe,
)


@pytest.fixture(autouse=True)
def deterministic():
    initialize()
    torch.manual_seed(352016)


def piece(layout="SET", linear=True):
    genes = ([Gene(GeneKind.LINEAR, 8)] if linear else []) + [
        Gene(GeneKind.WRITE_STATE),
        Gene(GeneKind.ADD_STATE),
    ]
    g = ProgramGenome(Layout(layout), SearchStratum.CROSS_CALL_STATE, tuple(genes))
    return {
        "genome": g.to_dict(),
        "program_sha256": verify_program(g.to_program()).program_sha256,
    }


@pytest.mark.parametrize("layout", ["SET", "SEQUENCE", "GRID"])
@pytest.mark.parametrize("site", ["PRE_BODY", "POST_BODY"])
def test_E_insertion_preserves_established_P_and_public_state(layout, site):
    p = EstablishedCarrier(2, site, layout=layout).install("P", piece(layout), seed=3)
    with torch.no_grad():
        p.gates["P"].fill_(0.3)
    c = copy.deepcopy(p).install("Q", piece(layout, False), seed=4)
    calls = [torch.randn(8, 8, 48), torch.randn(8, 8, 48)]
    assert assert_neutral_episode(p, c, calls)["public_and_output_neutral"]
    assert module_sha256(p.slots["P"]) == module_sha256(c.slots["P"])
    a, b = {}, {}
    for x in calls:
        _, a, _ = p(x, a)
        with mask_contribution(c, "P"):
            _, b, _ = c(x, b)
        assert all(torch.equal(v, b["public"][k]) for k, v in a["public"].items())
    assert not c.slots["P"]._forward_hooks


def test_output_mask_is_not_gate_zero():
    m = EstablishedCarrier(1, "PRE_BODY", layout="SET").install("P", piece(), seed=5)
    with torch.no_grad():
        m.gates["P"].fill_(0.2)
    with mask_contribution(m, "P"):
        _, s, _ = m(torch.randn(8, 8, 48), {})
    assert (
        s["public"]
        and not s["private"]
        and float(m.gates["P"].detach()) == pytest.approx(0.2)
    )


def test_restore_and_transaction(tmp_path):
    m = EstablishedCarrier(3, "PRE_BODY", layout="SET").install("P", piece(), seed=7)
    before = module_sha256(m)
    rng = torch.get_rng_state().clone()
    with transaction(m):
        m.install("Q", piece(), seed=8)
        torch.randn(3)
    assert (
        module_sha256(m) == before
        and set(m.slots) == {"P"}
        and torch.equal(rng, torch.get_rng_state())
    )
    clone = EstablishedCarrier.from_description(m.description())
    clone.load_state_dict(m.state_dict())
    assert module_sha256(clone) == before


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_resume_and_frozen_P_exact(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    q = {"mechanism": "SET_EPISODIC", "data_replica": 20001, "init": 0}
    data = panels(seeds(q)["data"], q["mechanism"], settings())
    initial = EstablishedCarrier(3, "PRE_BODY", layout="SET").install(
        "P", piece(), seed=9
    )
    with torch.no_grad():
        initial.gates["P"].fill_(0.2)
    initial.freeze_slot("P")
    initial.install("Q", piece(), seed=10)
    before = module_sha256(initial.slots["P"])
    whole, paused = copy.deepcopy(initial), copy.deepcopy(initial)
    kwargs = {"updates": 8, "seed": 123, "device": device, "cfg": settings()}
    fit(whole, data["b_train"], data["b_qual"], directory=tmp_path / "whole", **kwargs)
    fit(
        paused,
        data["b_train"],
        data["b_qual"],
        directory=tmp_path / "paused",
        pause_after=4,
        **kwargs,
    )
    resumed = copy.deepcopy(initial)
    fit(
        resumed,
        data["b_train"],
        data["b_qual"],
        directory=tmp_path / "paused",
        **kwargs,
    )
    assert module_sha256(resumed) == module_sha256(whole)
    restored, saved = restore_model(tmp_path / "paused/checkpoint.json", device)
    assert module_sha256(restored) == module_sha256(whole)
    assert module_sha256(resumed.slots["P"]) == before
    assert not resumed.gates["P"].requires_grad and saved["episode_boundary"]
    assert saved["state"] == {}


def test_independent_controls():
    c = controls(SimpleNamespace(resident_parameters=768, forward_macs_per_example=1))
    assert c == {"PARAMETER_STATIC": 768, "MAC_STATIC": None}


def test_design_folds_and_counts():
    rows = design()
    for f in range(3):
        bs = [b for b in rows if b["fold"] == f]
        assert len(bs) == 18
        assert len({(b["layout"], b["p_category"], b["pool_type"]) for b in bs}) == 18
    catalog = {"blocks": rows}
    assert len(queries(catalog)) == 288
    assert len(queries(catalog, pilot=False)) == 1728
    assert len(queries(catalog, frozen=True)) == 288
    with pytest.raises(ValueError):
        queries(catalog, pilot=False, frozen=True)


def test_establishment_gate_cannot_be_rescued_by_used_failures():
    rows = [
        {"query": {"layout": l}, "qualified": False, "use": {"used": True}}
        for l in ("SET", "SEQUENCE", "GRID")
    ]
    assert not check_establishment(rows)["passed"]
    for r in rows:
        r["qualified"] = True
    assert check_establishment(rows)["passed"]


def test_use_probe_does_not_mutate_parent():
    m = EstablishedCarrier(3, "PRE_BODY", layout="SET").install("P", piece(), seed=8)
    data = panels(352016, "SET_COMPOSITION", settings())
    before = module_sha256(m)
    result = use_probe(m, data["a_qual"])
    assert not result["used"] and module_sha256(m) == before
    assert all(r["state_identical"] for r in result["halves"])
