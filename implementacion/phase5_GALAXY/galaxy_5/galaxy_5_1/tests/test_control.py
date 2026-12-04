import copy
import numpy as np
import pytest
import torch
from galaxy35.common import initialize
from galaxy50.runtime import Organism, fingerprint, restore
from galaxy51.common import seed, design, REGIMES
from galaxy51.data import panel, fresh_root
from galaxy51.training import fit
from galaxy51.control import configure, choose, utility, features
from galaxy51.factory import partition, structural_group


@pytest.fixture
def fixture():
    initialize()
    q = dict(id="G51_TECH_TEST", layout="SET", order=0, replica=-1, split="TRAIN")
    m = Organism(seed("test"), "SET").install("P", fresh_root(q, "P"), seed=5)
    m.add_task("B", "A")
    return q, m


@pytest.mark.parametrize("regime", REGIMES)
def test_trainability_and_freeze(fixture, tmp_path, regime):
    q, m = fixture
    m.install("Q1", fresh_root(q, "Q1"), seed=6)
    replay = configure(m, "B", regime, "Q1")
    expected = []
    for name, p in m.named_parameters():
        frozen = (
            regime == "ISOLATE"
            and (
                name.startswith("body.")
                or name.startswith("slots.P.")
                or name.startswith("heads.A.")
                or name.startswith("routes.A.")
            )
        ) or (regime == "BODY8" and name.startswith("slots.P."))
        assert p.requires_grad != frozen, name
        if frozen:
            expected.append((name, p.detach().clone()))
    r = fit(
        m,
        "B",
        panel(q, "B", "train"),
        {"A": panel(q, "A", "inner"), "B": panel(q, "B", "inner")},
        updates=4,
        stream=7,
        directory=tmp_path,
        past={"A": panel(q, "A", "train")} if replay else {},
        q=q,
        replay=replay,
    )
    for name, p in expected:
        assert torch.equal(dict(m.named_parameters())[name], p)
    # Two calls in current episodic units, one call for old A replay.
    assert r["examples"] == 4 * ((32 - replay) * 2 + replay)


@pytest.mark.parametrize("replay", [8, 16])
def test_exact_resume(fixture, tmp_path, replay):
    q, base = fixture
    configure(base, "B", "REPLAY16" if replay == 16 else "REPLAY8")
    args = dict(
        task="B",
        train=panel(q, "B", "train"),
        inners={"B": panel(q, "B", "inner")},
        updates=9,
        stream=8,
        past={"A": panel(q, "A", "train")},
        q=q,
        replay=replay,
        horizons=(9,),
    )
    a, b, c = copy.deepcopy(base), copy.deepcopy(base), copy.deepcopy(base)
    full = fit(a, directory=tmp_path / "full", **args)
    assert fit(b, directory=tmp_path / "resume", pause=3, **args)["status"] == "PAUSED"
    resumed = fit(c, directory=tmp_path / "resume", **args)
    assert fingerprint(a) == fingerprint(c)
    assert full["curves"] == resumed["curves"]
    assert fit(copy.deepcopy(base), directory=tmp_path / "full", **args) == full
    loaded, _ = restore(tmp_path / "resume" / "checkpoint.json")
    assert fingerprint(c) == fingerprint(loaded)
    with pytest.raises(ValueError, match="identity"):
        fit(copy.deepcopy(base), directory=tmp_path / "resume", **{**args, "stream": 9})


def test_splits_and_outer(fixture):
    q, m = fixture
    sets = [{r["id"] for r in design(s)} for s in ("TRAIN", "CAL", "EVAL")]
    assert [len(s) for s in sets] == [32, 16, 32]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    for s in ("TRAIN", "CAL", "EVAL"):
        for layout in ("SET", "GRID"):
            rows = [r for r in design(s) if r["layout"] == layout]
            assert sum(r["order"] for r in rows) == len(rows) // 2
    with pytest.raises(ValueError):
        panel(q, "B", "outer")
    row = fresh_root(q, "candidate")
    changed = copy.deepcopy(row)
    changed["lineage"] = "somewhere_else"
    assert structural_group(row) == structural_group(changed)
    assert partition(row) == partition(changed)


def test_neutral_preparation_and_feature_contract(fixture):
    q, m = fixture
    from galaxy51.experiment import calls
    from galaxy35r1.runtime import assert_neutral_episode

    before = copy.deepcopy(m)
    row = fresh_root(q, "candidate")
    m.install("Q1", row, seed=9)
    assert_neutral_episode(before, m, calls(panel(q, "B", "train")))
    metrics = {"A": dict(accuracy=0.9), "B": dict(accuracy=0.6)}
    from galaxy46r2.behavior import descriptor
    from galaxy46r2.spatial import descriptor as spatial_descriptor

    a = dict(
        program=row,
        regime="ISOLATE",
        behavior=descriptor(row),
        spatial=spatial_descriptor(row),
    )
    x = features(q, "B", a, metrics, metrics, before)
    assert len(x) == 114 and np.isfinite(x).all()
    assert x[80:90] == a["behavior"]["vector"]
    assert any(abs(v) > 0 for v in x[80:90])
    with pytest.raises(KeyError):
        features(q, "B", dict(program=row, regime="ISOLATE"), metrics, metrics, before)
    assert x == features(
        {**q, "id": "different", "replica": 999}, "B", a, metrics, metrics, before
    )


def test_selector_growth_margin():
    rows = [dict(regime=r, program_id=p) for p in ("NOOP", "Q") for r in REGIMES]
    scores = np.array([0.7, 0.65, 0.65, 0.65, 0.704, 0.75, 0.65, 0.65])
    assert choose(rows, scores, "ISOLATE") == 0
    assert choose(rows, scores) == 5
    scores[4] = 0.71
    assert choose(rows, scores, "ISOLATE") == 4
    assert utility([0.8, 0.9, 0.85], 3, 3072) == pytest.approx((0.8 + 1.8) / 3 - 0.002)


def test_learning_excludes_eval():
    from galaxy51.learning import rows_for

    with pytest.raises(ValueError, match="forbidden"):
        rows_for("EVAL")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_resume(fixture, tmp_path):
    q, base = fixture
    configure(base, "B", "REPLAY16")
    args = dict(
        task="B",
        train=panel(q, "B", "train"),
        inners={"B": panel(q, "B", "inner")},
        updates=5,
        stream=10,
        past={"A": panel(q, "A", "train")},
        q=q,
        replay=16,
        device="cuda",
    )
    a, b, c = copy.deepcopy(base), copy.deepcopy(base), copy.deepcopy(base)
    fit(a, directory=tmp_path / "full", **args)
    fit(b, directory=tmp_path / "resume", pause=2, **args)
    fit(c, directory=tmp_path / "resume", **args)
    assert fingerprint(a) == fingerprint(c)
