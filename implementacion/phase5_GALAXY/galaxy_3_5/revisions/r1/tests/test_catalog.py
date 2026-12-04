from collections import Counter

import pytest
import torch
from galaxy3.catalog import structural_signature
from galaxy35.catalog import history, parent_key, piece_seed, seeds
from galaxy35r1.catalog import key, queries
from galaxy35r1.common import ART
from galaxy35r1.diagnostics import selected_queries
from galaxy35r1.runtime import BootstrapCarrier
from neurodev_galaxy2.durability import load_json


@pytest.fixture
def catalog():
    if not (ART / "catalog.json").exists():
        pytest.skip("outcome-blind catalogue not yet prepared")
    return load_json(ART / "catalog.json")


def test_catalog_new_roots_and_exact_parameter_controls(catalog):
    roots = [r for b in catalog["blocks"] for r in b["members"]]
    hashes = {r["program_sha256"] for r in roots}
    shapes = {structural_signature(r["genome"]) for r in roots}
    old_hashes, old_shapes, _ = history()
    assert len(hashes) == len(shapes) == len(roots) == 90
    assert not (hashes & old_hashes) and not (shapes & old_shapes)
    assert Counter(r["category"] for r in roots) == {
        "temporal": 42,
        "read_only": 24,
        "stateless": 24,
    }
    for block in catalog["blocks"]:
        for r in block["members"]:
            if r["category"] == "temporal":
                assert r["temporal_probe"]["temporal_transport"]
            if r["category"] == "read_only":
                assert all(
                    m["writes"] == 0 and m["injected_reset_rms"] >= 1e-4
                    for m in r["temporal_probe"]["measurements"]
                )
        if block["pool_type"] == "matched":
            assert {
                r["graph"]["costs"]["resident_parameters"] for r in block["members"][1:]
            } == {block["matched_Q_parameters"]}


def test_query_twins_and_outcome_blind_panel(catalog):
    rows = queries(catalog)
    assert len(rows) == len({key(q) for q in rows}) == 1152
    assert len({parent_key(q) for q in rows}) == 96
    by_key = {key(q): q for q in rows}
    for q in rows:
        twin = {**q, "policy": "strict" if q["policy"] == "private" else "private"}
        assert by_key[key(twin)] == twin and seeds(q) == seeds(twin)
        assert piece_seed(q, catalog["blocks"][0]["members"][0]) == piece_seed(
            twin, catalog["blocks"][0]["members"][0]
        )
    assert len(selected_queries(catalog)) == 36


def test_discovered_cold_temporal_root_bootstraps(catalog):
    root = next(
        r
        for b in catalog["blocks"]
        for r in b["members"]
        if r["category"] == "temporal" and r["temporal_probe"]["cold_identity"]
    )
    rng = torch.Generator().manual_seed(3517)
    x, y = torch.randn(8, 8, 48, generator=rng), torch.randn(8, 8, 48, generator=rng)
    for policy in ("strict", "private"):
        model = BootstrapCarrier(
            1, "PRE_BODY", layout=root["genome"]["layout"], policy=policy
        ).install("Q", root, seed=3518)
        _, state, _ = model(x, {})
        output, _, _ = model(y, state)
        output.square().mean().backward()
        grad = float(model.gates["Q"].grad)
        assert (grad == 0) == (policy == "strict")
