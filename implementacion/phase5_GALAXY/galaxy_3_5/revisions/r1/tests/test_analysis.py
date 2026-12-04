import copy

from galaxy35.experiment import arm_specs
from galaxy35r1 import analysis
from galaxy35r1.catalog import key
from galaxy35r1.common import put
from test_contract import piece


def test_factorial_labels_and_failed_arm_not_imputed(tmp_path, monkeypatch):
    q = {
        "block": "b_0",
        "layout": "SET",
        "mechanism": "SET_EPISODIC",
        "cohort": "unit_test",
        "regime": "F",
        "data_replica": 0,
        "init": 0,
        "insertion": "PRE_BODY",
        "policy": "private",
        "pool_type": "matched",
    }
    block = {"id": "b_0", "members": [piece()] * 5}
    monkeypatch.setattr(analysis, "ART", tmp_path)
    monkeypatch.setattr(analysis, "queries", lambda _catalog: [q])
    values = {
        "NOOP": 0.4,
        "P": 0.5,
        **{f"Q{i}": 0.6 for i in range(4)},
        **{f"PQ{i}": 0.8 for i in range(4)},
    }
    for name, spec in arm_specs(block)[0].items():
        accuracy = values.get(name, 0.7)
        measured = {
            "inner": {"accuracy": accuracy},
            "outer": {"A": {"accuracy": 0.9}, "B": {"accuracy": accuracy}},
            "gates": {"P": 0.1, "Q": 0.2},
        }
        result = {
            "query": q,
            "arm": name,
            "spec": spec,
            "failure": None,
            "training": {"horizons": {"64": measured, "256": measured}},
        }
        if name == "PQ0":
            result["failure"], result["training"] = "injected late failure", None
            result["partial_horizons"] = {"64": copy.deepcopy(measured)}
        put(tmp_path / "contexts" / key(q) / name / "result.json", result)
    features = {
        "P": [0.0],
        "context": [0.0],
        "candidates": [{"Q": [0.0], "relation": [0.0]} for _ in range(4)],
    }
    put(tmp_path / "features" / (key(q) + ".json"), {"query": q, "features": features})
    short = analysis.collect({"blocks": [block]}, 64)[0]
    long = analysis.collect({"blocks": [block]}, 256)[0]
    assert short["candidates"][0]["valid"] and not long["candidates"][0]["valid"]
    assert long["candidates"][0]["marginal_B"] is None
    c = long["candidates"][1]
    assert abs(c["solo_B"] - 0.2) < 1e-12
    assert abs(c["marginal_B"] - 0.3) < 1e-12
    assert abs(c["interaction_B"] - 0.1) < 1e-12
    assert long["numerical_failures"] == {"PQ0": "injected late failure"}
    # Failed proposals still consume their slot; selecting only it keeps P.
    assert analysis.choose(long, [0], k=1)["choice"] is None
