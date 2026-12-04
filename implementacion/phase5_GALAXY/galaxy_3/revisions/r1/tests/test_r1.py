import copy

import numpy as np
import pytest
import torch
from galaxy2_r14.core import CarrierModel, LinearAnchor
from galaxy3r1 import evaluation, models, trials
from galaxy3r1.catalog import queries
from galaxy3r1.common import ART, initialize
from galaxy3r1.data import noop_features
from galaxy3r1.evaluation import interval
from galaxy3r1.features import compute
from galaxy3r1.learning import calibrated_intervals
from galaxy3r1.models import Ranker, pair_indices
from galaxy3r1.policy import decide
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, verify_program
from neurodev_galaxy2.twins import module_sha256


@pytest.fixture(autouse=True)
def deterministic():
    initialize()


def query():
    genome = ProgramGenome(
        Layout.SET, SearchStratum.STATELESS, (Gene(GeneKind.LINEAR, 4), Gene(GeneKind.TANH))
    )
    return {
        "genome": genome.to_dict(),
        "program_sha256": verify_program(genome.to_program()).program_sha256,
        "cohort": "development",
        "mechanism": "SET_COPY",
        "replica": 0,
        "width": 16,
        "insertion": "POST_BODY",
    }


def test_catalog_crossing_and_family_disjointness():
    c = load_json(ART / "catalog.json")
    assert [len(queries(c, k)) for k in ("development", "calibration", "reserved")] == [
        1152,
        384,
        768,
    ]
    families = [
        {p["family"] for p in c["selected"][k]} for k in ("development", "calibration", "reserved")
    ]
    assert (
        not families[0] & families[1]
        and not families[1] & families[2]
        and not families[0] & families[2]
    )
    pools = {}
    for q in queries(c, "development"):
        key = q["mechanism"], q["replica"], q["width"]
        pools.setdefault(key, set()).add(q["program_sha256"])
    assert all(len(v) == 8 for v in pools.values())


def test_rich_probes_preserve_model_rng_and_existing_gradients():
    q = query()
    parent = CarrierModel(11, 16, "POST_BODY")
    for p in parent.parameters():
        p.grad = torch.ones_like(p)
    before, rng = module_sha256(parent), torch.get_rng_state().clone()
    data = {
        "a_qual": LinearAnchor(13, "a_qual", 64, "SET"),
        "b_train": LinearAnchor(13, "b_train", 64, "SET"),
        "a_eval": object(),
        "b_eval": object(),
    }
    features, failure = compute(q, parent, data, 17, 19)
    assert failure is None and len(features) > 1000
    assert module_sha256(parent) == before and torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in parent.parameters())
    assert features["e_gene_00_LINEAR"] == 1 and features["e_gene_01_TANH"] == 1
    n = noop_features(features)
    assert (
        n["r_is_noop"] == 1
        and n["g_A_gate"] == 0
        and n["e_B_position_0_00"] == features["e_B_position_0_00"]
    )


def test_policy_uses_inner_only_and_protection():
    rows = [
        {
            "group": "one",
            "key": str(i),
            "noop": i == 2,
            "failure": None,
            "inner": {"B": b, "A": a},
            "labels": [100 * i] * 6,
        }
        for i, (b, a) in enumerate(((0.05, -0.2), (0.02, 0), (0, 0)))
    ]
    means = np.zeros((3, 6))
    scores = np.array([3.0, 2.0, 0.0])
    assert decide(rows, means, scores)[0]["chosen"] == 0
    assert decide(rows, means, scores, balanced=1.0)[0]["chosen"] == 1
    changed = copy.deepcopy(rows)
    for r in changed:
        r["labels"] = [-123] * 6
    assert decide(rows, means, scores) == decide(changed, means, scores)
    assert len(decide(rows, means, scores)[0]["revealed"]) == 2


def test_pairs_do_not_cross_contexts_or_use_ties():
    rows = [{"group": str(i // 4)} for i in range(12)]
    y = np.zeros((12, 6))
    y[:, 0] = np.tile([0.0, 0.001, 0.1, -0.1], 3)
    left, right, sign, weights = pair_indices(rows, y)
    assert all(
        rows[i]["group"] == rows[j]["group"] and abs(y[i, 0] - y[j, 0]) > 0.005
        for i, j in zip(left, right)
    )
    assert np.all(weights > 0) and len(sign) == len(left)


def test_ranker_partial_checkpoint_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "settings", lambda: {"ranker_epochs": 6})
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 5))
    y = np.tile((x[:, 0] / 10)[:, None], (1, 6))
    y[:, 5] = np.nan
    rows = [{"group": str(i // 5)} for i in range(40)]
    names = ["p_x", "c_x", "e_gene_00_LINEAR", "g_A_gate", "d_x"]
    config = {"kind": "mlp", "mode": "rich", "depth": 4}
    expected = Ranker(config).fit(x, y, names, rows, tmp_path / "complete")
    real = models.save_checkpoint

    def cut(path, state):
        real(path, state)
        if state["epoch"] == 2:
            raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(models, "save_checkpoint", cut)
        with pytest.raises(KeyboardInterrupt):
            Ranker(config).fit(x, y, names, rows, tmp_path / "resume")
    actual = Ranker(config).fit(x, y, names, rows, tmp_path / "resume")
    assert np.array_equal(expected.predict(x)[1], actual.predict(x)[1])
    assert 4 not in actual.rank_indices


def test_complete_trial_is_idempotent_and_auxiliary_failure_not_primary(tmp_path, monkeypatch):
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
    original = trials.fit

    def fail_return(model, train, report, updates, seed, role, cfg, directory, device):
        if role == "return_A" and directory.name == "CANDIDATE":
            raise FloatingPointError("injected auxiliary failure")
        return original(model, train, report, updates, seed, role, cfg, directory, device)

    monkeypatch.setattr(trials, "fit", fail_return)
    record = trials.context_job((q, "cpu"))
    assert record == trials.context_job((q, "cpu"))
    assert "CANDIDATE" in record["arms"] and trials.labels(record)[0] is not None
    assert trials.labels(record)[2] is None


def test_primary_resampling_unit():
    r = interval({str(i): [0.02] * 4 for i in range(12)})
    assert r["independent_data_cells"] == 48 and r["interval95"] == [0.02, 0.02]


def test_reserved_predictions_refuse_existing_outcomes(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ART", tmp_path)
    path = tmp_path / "reserved/contexts/one/result.json"
    path.parent.mkdir(parents=True)
    path.touch()
    with pytest.raises(ValueError, match="outcomes already exist"):
        evaluation.predictions({})


def test_calibration_uses_data_cells_not_rows():
    rows = [
        {"noop": False, "query": {"mechanism": str(i // 2), "replica": i % 2}}
        for i in range(24)
        for _ in range(16)
    ]
    y = np.zeros((384, 6))
    y[:, 5] = np.nan
    y[::16, 0] = 0.25
    radii, counts = calibrated_intervals(rows, y, np.zeros_like(y))
    assert counts == [24, 24, 24, 24, 24, 0]
    assert radii[0] == 0.25 and radii[5] is None
