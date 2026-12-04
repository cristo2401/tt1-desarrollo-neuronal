import copy

import numpy as np
import pytest
import torch
from galaxy2_r14.core import CarrierModel, LinearAnchor
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout
from neurodev_galaxy2.twins import module_sha256

from galaxy3.catalog import Union, queries, structural_signature
from galaxy3.common import initialize, put, query_key
from galaxy3.dataset import columns
from galaxy3.features import compute
from galaxy3.models import Predictor, TwoEncoder
from galaxy3.selection import choose_from_inner, interval, rank
from galaxy3.trials import ConflictPanel, model_for, trial_seeds


@pytest.fixture(autouse=True)
def deterministic():
    initialize()


def query():
    genome = ProgramGenome(
        Layout.SET, SearchStratum.STATELESS, (Gene(GeneKind.LINEAR, 4), Gene(GeneKind.TANH))
    )
    raw = {"genome": genome.to_dict(), "program_sha256": ""}
    from neurodev_galaxy2.r2_api import verify_program

    raw["program_sha256"] = verify_program(genome.to_program()).program_sha256
    return {
        **raw,
        "cohort": "development",
        "mechanism": "SET_COPY",
        "replica": 0,
        "width": 16,
        "insertion": "POST_BODY",
        "family": "family",
        "source_lineage": "source",
    }


def test_catalog_matrix_counts():
    from neurodev_galaxy2.durability import load_json

    from galaxy3.common import ART

    if not (ART / "catalog.json").exists():
        pytest.skip("no local source catalog")
    c = load_json(ART / "catalog.json")
    assert [len(queries(c, k)) for k in ("development", "reserved", "ambiguity", "noise")] == [
        288,
        768,
        96,
        24,
    ]
    known = list(c["historical_programs"].values()) + c["selected"]["development"]
    assert not ({p["family"] for p in known} & {p["family"] for p in c["selected"]["reserved"]})


def test_family_ignores_width_but_preserves_operations():
    a = query()["genome"]
    b = copy.deepcopy(a)
    b["genes"][0]["value"] = 48
    assert structural_signature(a) == structural_signature(b)
    b["genes"][1]["kind"] = "GELU"
    assert structural_signature(a) != structural_signature(b)
    u = Union()
    u.join("a", "b")
    u.join("b", "c")
    assert u.find("a") == u.find("c")


def test_separate_streams_and_intentional_noise_pairing():
    q = query()
    s = trial_seeds(q)
    assert len(set(s.values())) == 4
    other = trial_seeds({**q, "mechanism": "SET_BINDING"})
    assert not (set(s.values()) & set(other.values()))
    repeated = trial_seeds({**q, "cohort": "noise", "repeat": 1})
    assert all(s[k] == repeated[k] for k in ("host", "data", "schedule"))
    assert s["piece"] != repeated["piece"]
    assert query_key({**q, "repeat": 1}) != query_key({**q, "repeat": 2})


def test_neutral_shadow_and_no_outcome_access():
    q = query()
    parent = CarrierModel(17, 16, "POST_BODY")
    data = {
        "a_qual": LinearAnchor(8, "a", 64, "SET"),
        "b_train": LinearAnchor(9, "b", 64, "SET"),
        "a_eval": object(),
        "b_eval": object(),
    }
    before, rng = module_sha256(parent), torch.get_rng_state().clone()
    features, failure = compute(q, parent, data, 17, 19)
    assert failure is None and all(np.isfinite(v) for v in features.values())
    assert before == module_sha256(parent) and torch.equal(rng, torch.get_rng_state())
    assert not any(k.startswith(("effects", "absolute", "method", "selection")) for k in features)
    candidate = model_for(q, "CANDIDATE")
    candidate.head.load_state_dict(parent.head.state_dict())
    x = data["a_qual"].tokens
    assert torch.equal(candidate(x)[0], parent(x)[0])


def test_damage_features_only_affect_repair_head():
    names = ["p_value", "c_value", "f_value", "d_value", "r_width"]
    for k in range(6):
        assert (3 in columns(names, "full", k)) == (k == 3)
    model = TwoEncoder(names, 32, 11)
    x = torch.randn(8, 5)
    changed = x.clone()
    changed[:, 3] += 100
    a, b = model(x), model(changed)
    assert torch.equal(a[:, [0, 1, 2, 4, 5]], b[:, [0, 1, 2, 4, 5]])
    assert not torch.equal(a[:, 3], b[:, 3])


def test_conflict_cue_is_not_label_and_data_are_paired():
    a = ConflictPanel(11, "b_train", 128, "B", "INDEPENDENT", False)
    b = ConflictPanel(11, "b_train", 128, "B", "INDEPENDENT", True)
    assert torch.equal(a.targets, b.targets)
    assert torch.equal(a.tokens[..., :47], b.tokens[..., :47])
    assert torch.all(a.tokens[..., -1] == 0) and torch.all(b.tokens[..., -1] == 1)
    assert int(a.targets.sum()) == 64
    q = {**query(), "cohort": "ambiguity", "mechanism": "CONFLICT_PARTIAL_CUE"}
    assert trial_seeds(q) == trial_seeds({**q, "mechanism": "CONFLICT_PARTIAL_NO_CUE"})


def test_inner_choice_never_uses_outer_outcome():
    q = query()
    r = {
        "query": q,
        "shadow_failure": None,
        "mean": {"learned": [0.2], "baseline": [0.1]},
        "conservative_eligible": True,
    }
    inner = {"arms": {"CANDIDATE": {"B": 0.7, "A": 0.6}, "NOOP": {"B": 0.6, "A": 0.65}}}
    assert choose_from_inner([r], [inner]) == query_key(q)
    assert choose_from_inner([r], [inner], True) is None
    inner["outer"] = {"B": -1000}
    assert choose_from_inner([r], [inner]) == query_key(q)
    assert choose_from_inner([r], [{"arms": {"NOOP": {"B": 0.6, "A": 0.65}}}]) is None
    assert len(rank([r] * 8, "learned")) == 2


def test_immutable_result_publication(tmp_path):
    put(tmp_path / "a.json", {"value": 1})
    put(tmp_path / "a.json", {"value": 1})
    with pytest.raises(ValueError):
        put(tmp_path / "a.json", {"value": 2})


def test_masked_heads_and_predictor_partial_resume(tmp_path, monkeypatch):
    from galaxy3 import models

    rng = np.random.default_rng(7)
    x = rng.normal(size=(32, 5))
    y = rng.normal(size=(32, 6)) * 0.01
    y[:, 5] = np.nan
    names = ["p_x", "c_x", "f_x", "d_x", "r_width"]
    expected = Predictor("mlp", "full", 32).fit(x, y, names, epochs=6)
    original = models.save_checkpoint

    def cut(path, state):
        original(path, state)
        if state["epoch"] == 2:
            raise KeyboardInterrupt()

    with monkeypatch.context() as scoped:
        scoped.setattr(models, "save_checkpoint", cut)
        with pytest.raises(KeyboardInterrupt):
            Predictor("mlp", "full", 32).fit(
                x, y, names, checkpoint=tmp_path / "fit.json", epochs=6
            )
    actual = Predictor("mlp", "full", 32).fit(
        x, y, names, checkpoint=tmp_path / "fit.json", epochs=6
    )
    assert np.array_equal(expected.predict(x), actual.predict(x), equal_nan=True)
    assert np.isnan(actual.predict(x)[:, 5]).all()


def test_primary_interval_keeps_seed_cells():
    result = interval({str(m): [0.02] * 4 for m in range(12)})
    assert result["independent_seed_cells"] == 48
    assert result["approximate_interval95"] == [0.02, 0.02]


def test_trial_end_to_end_and_idempotent_resume(tmp_path, monkeypatch):
    from galaxy3 import trials

    config = trials.settings()
    config.update(
        pretrain_updates=4,
        adaptation_updates=4,
        return_updates=4,
        lesion_repair_updates=4,
        curve_intervals=2,
        checkpoint_interval_updates=2,
        pretrain_train_examples=64,
        qualification_examples=64,
        evaluation_examples=64,
        adaptation_train_examples=64,
    )
    monkeypatch.setattr(trials, "ART", tmp_path)
    monkeypatch.setattr(trials, "settings", lambda: config)
    q = query()
    trials.parent_job((q, "cpu"))
    trials.reference_job((q, "cpu"))
    result = trials.context_job((q, "cpu"))
    assert set(result["arms"]) == {"CANDIDATE", "NOOP", "PARAMETER_STATIC", "MAC_STATIC"}
    assert result == trials.context_job((q, "cpu"))
    assert all(v is not None for v in trials.labels(result)[:4])


def test_reserved_predictions_cannot_be_created_after_outcomes(tmp_path, monkeypatch):
    from galaxy3 import selection

    path = tmp_path / "reserved/contexts/one/result.json"
    put(path, {"outcome": 1})
    monkeypatch.setattr(selection, "ART", tmp_path)
    with pytest.raises(ValueError, match="after reserved outcomes"):
        selection.predict_reserved({})


def test_real_catalog_partitions_do_not_split_families_or_data(tmp_path, monkeypatch):
    from neurodev_galaxy2.durability import load_json

    from galaxy3 import dataset
    from galaxy3.common import ART
    from galaxy3.features import historical_queries

    catalog = load_json(ART / "catalog.json")
    rows = [
        {"query": q, "seed_group": "historic:" + str(q["source_seed"])}
        for q in historical_queries(catalog)
    ]
    rows += [
        {"query": q, "seed_group": f"development:{q['mechanism']}:{q['replica']}"}
        for q in queries(catalog, "development")
    ]
    monkeypatch.setattr(dataset, "ART", tmp_path)
    split = dataset.partitions(rows, catalog)
    assert len(split["folds"]) == 3 and len(split["calibration"]) == 36
    assert len(split["train"]) > 100
