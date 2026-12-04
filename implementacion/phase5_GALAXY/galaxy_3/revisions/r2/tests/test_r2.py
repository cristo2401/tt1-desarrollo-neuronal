import copy

import numpy as np
import pytest
import torch
from galaxy2_r14.core import CarrierModel, LinearAnchor
from galaxy3r2 import experiment, learning
from galaxy3r2.catalog import distance, fingerprint, queries
from galaxy3r2.common import ART, initialize, parent_key, seeds
from galaxy3r2.learning import choose, columns
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, verify_program
from neurodev_galaxy2.twins import module_sha256


@pytest.fixture(autouse=True)
def setup():
    initialize()


def query(regime="scratch"):
    g = ProgramGenome(
        Layout.SET, SearchStratum.STATELESS, (Gene(GeneKind.LINEAR, 4), Gene(GeneKind.TANH))
    )
    return {
        "genome": g.to_dict(),
        "program_sha256": verify_program(g.to_program()).program_sha256,
        "regime": regime,
        "mechanism": "SET_COPY",
        "replica": 0,
        "init": 0,
        "width": 16,
        "insertion": "PRE_BODY",
    }


def test_catalog_and_folds():
    c = load_json(ART / "catalog.json")
    q = queries(c)
    assert len(c["programs"]) == 48 and len(q) == 3072
    assert len({p["family"] for p in c["programs"]}) == 12
    for fold in range(4):
        a, b = [r for r in q if r["fold"] == fold], [r for r in q if r["fold"] != fold]
        assert not {r["family"] for r in a} & {r["family"] for r in b}
        assert not {(r["mechanism"], seeds(r)["data"]) for r in a} & {
            (r["mechanism"], seeds(r)["data"]) for r in b
        }


def test_cold_warm_twins_and_initialization_repeats():
    q = query()
    assert seeds(q) == seeds({**q, "regime": "transfer"})
    assert seeds(q)["data"] == seeds({**q, "init": 1})["data"]
    assert seeds(q)["host"] != seeds({**q, "init": 1})["host"]
    assert parent_key(q) != parent_key({**q, "regime": "transfer"})


def test_functional_probe_does_not_optimize_or_consume_rng():
    q = query()
    parent = CarrierModel(3, 16, "PRE_BODY")
    for p in parent.parameters():
        p.grad = torch.ones_like(p)
    before, rng = module_sha256(parent), torch.get_rng_state().clone()
    data = {
        "a_qual": LinearAnchor(5, "a_qual", 64, "SET"),
        "b_train": LinearAnchor(5, "b_train", 64, "SET"),
        "a_eval": object(),
        "b_eval": object(),
    }
    f, failure = experiment.features(q, parent, data)
    assert failure is None and f["u_B_parameter_live_fraction"] > 0
    assert module_sha256(parent) == before and torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in parent.parameters())
    assert not any(k.startswith("d_") for k in f)


def test_A_and_outer_labels_cannot_veto_acquisition():
    rows = [
        {
            "group": "one",
            "key": str(i),
            "noop": i == 2,
            "failure": None,
            "innerB": [0.05, 0.02, 0][i],
            "labels": [0.01, -1 if i == 0 else 0, 0],
        }
        for i in range(3)
    ]
    first = choose(rows, [3, 2, 0])
    assert first[0]["chosen"] == 0 and len(first[0]["revealed"]) == 2
    changed = copy.deepcopy(rows)
    for r in changed:
        r["labels"] = [999, 999, 999]
    assert first == choose(changed, [3, 2, 0])


def test_scratch_has_no_A_training_and_results_are_idempotent(tmp_path, monkeypatch):
    cfg = experiment.settings()
    cfg.update(
        pretrain_updates=4,
        adaptation_updates=4,
        curve_intervals=2,
        checkpoint_interval_updates=2,
        pretrain_train_examples=64,
        qualification_examples=64,
        evaluation_examples=64,
        adaptation_train_examples=64,
    )
    monkeypatch.setattr(experiment, "ART", tmp_path)
    monkeypatch.setattr(experiment, "settings", lambda: cfg)
    q = query()
    p = experiment.parent_job(q)
    assert p["training"] is None and not p["mastered"]
    for job in experiment.control_jobs([q]):
        experiment.control_job(job)
    r = experiment.context_job(q)
    assert r == experiment.context_job(q)
    assert r["candidate"]["neutral_verified"] and r["failure"] is None
    warm = experiment.parent_job(query("transfer"))
    assert warm["training"]["updates"] == 4


def test_probe_equivalence_is_not_hash_equivalence():
    a = ProgramGenome(Layout.SET, SearchStratum.STATELESS, (Gene(GeneKind.IDENTITY),))
    b = ProgramGenome(Layout.SET, SearchStratum.STATELESS, (Gene(GeneKind.TANH),))
    assert distance(fingerprint(a), fingerprint(a)) == 0
    assert distance(fingerprint(a), fingerprint(b)) > 1e-4
    stateful = ProgramGenome(
        Layout.SEQUENCE,
        SearchStratum.CROSS_CALL_STATE,
        (Gene(GeneKind.ADD_STATE), Gene(GeneKind.WRITE_STATE)),
    )
    assert torch.isfinite(fingerprint(stateful)).all()


def test_feature_ablations_have_distinct_contracts():
    names = ["p_x", "c_B", "e_gene", "g_A", "u_B", "r_scratch"]
    assert columns(names, "base") == [0, 1, 5]
    assert columns(names, "compact") == [0, 1, 4, 5]
    assert np.array_equal(columns(names, "rich"), np.arange(6))


def test_pair_ranker_checkpoint_resume_is_exact(tmp_path, monkeypatch):
    rng = np.random.default_rng(19)
    x = rng.normal(size=(60, 6))
    y = np.column_stack((x[:, 0] * 0.1, x[:, 1] * 0.03, x[:, 0] * 0.08))
    rows = [{"group": str(i // 5)} for i in range(60)]
    cfg = {"depth": 4, "pairwise": True}
    expected = learning.Predictor(cfg).fit(x, y, rows, tmp_path / "complete")
    save = learning.save_checkpoint

    def interrupted(path, state):
        save(path, state)
        if state["epoch"] == 2:
            raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(learning, "save_checkpoint", interrupted)
        with pytest.raises(KeyboardInterrupt):
            learning.Predictor(cfg).fit(x, y, rows, tmp_path / "resume")
    actual = learning.Predictor(cfg).fit(x, y, rows, tmp_path / "resume")
    assert np.array_equal(expected.predict(x)[1], actual.predict(x)[1])
