import copy
import torch
import pytest
from galaxy50.common import seed, capture_rng, restore_rng, initialize_worker
from galaxy50.data import panel, fresh_root
from galaxy50.runtime import (
    Organism,
    fingerprint,
    transaction,
    restore,
    snapshot,
    apply_patch,
    assert_neutral_episode,
)
from galaxy50.training import (
    fit,
    measure_task,
    replay_indices,
    buffer_record,
    loss_batch,
)
from galaxy50.experiment import prune, scratch_model
from galaxy35.common import initialize


@pytest.fixture
def q():
    initialize()
    return dict(id="G50_TECHNICAL_ONLY", layout="SET", order=0, replica=-1)


@pytest.fixture
def m(q):
    return Organism(seed(q["id"], "host"), q["layout"]).install(
        "P", fresh_root(q, "P"), seed=71
    )


def test_neutral_multi_task_episode(q, m):
    m.add_task("B", "A")
    p = panel(q, "B", "train")
    x = p.device_tensors(torch.device("cpu"))[0][:32].reshape(-1, 2, 8, 48)
    parent = copy.deepcopy(m)
    m.install("Q1", fresh_root(q, "Q"), seed=72)
    for t in ("A", "B"):
        parent.active_task = m.active_task = t
        assert assert_neutral_episode(parent, m, (x[:, 0], x[:, 1]))[
            "public_and_output_neutral"
        ]


def test_private_state_not_hidden(q, m):
    m.active_task = "A"
    x = panel(q, "A", "train").tokens[:4]
    a = m(x, {})
    b = m(x, {})
    assert torch.equal(a[0], b[0])
    assert set(a[1]) == {"public", "private"}
    with pytest.raises(ValueError):
        m(x, {"public": {"foreign": torch.zeros(1)}, "private": {}})


def test_stale_and_budget(q, m):
    before = fingerprint(m)
    with torch.no_grad():
        m.gates["P"].add_(0.01)
    with pytest.raises(ValueError, match="stale"):
        apply_patch(m, "Q1", fresh_root(q, "Q"), 1, before)
    m.install("Q1", static_count=3072, seed=1)
    m.install("Q2", static_count=3072, seed=2)
    before = fingerprint(m)
    with pytest.raises(ValueError, match="resource"):
        m.install("Q3", static_count=3072, seed=3)
    assert fingerprint(m) == before


def test_transaction_optimizer_rng(q, m):
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, foreach=False)
    x = panel(q, "A", "train").tokens[:4]
    m(x, {})[0].sum().backward()
    opt.step()
    before = fingerprint(m)
    rng = capture_rng()
    expected = torch.rand(7)
    restore_rng(rng)
    opt_before = copy.deepcopy(opt.state_dict())
    with pytest.raises(RuntimeError, match="deliberate"):
        with transaction(m, opt):
            m.add_task("B", "A")
            m.install("Q1", static_count=768, seed=4)
            torch.rand(11)
            raise RuntimeError("deliberate")
    assert fingerprint(m) == before
    assert torch.equal(torch.rand(7), expected)
    for k, states in opt_before["state"].items():
        for name, v in states.items():
            assert torch.equal(v, opt.state_dict()["state"][k][name])


def test_prune_reactivate(q, m, tmp_path):
    m.install("Q1", static_count=768, seed=1)
    m.install("Q2", static_count=768, seed=2)
    m.add_task("B", "A")
    m.configure("isolate", "B", "Q2")
    before = fingerprint(m)
    ar = m.remove("Q1")
    m.reactivate("Q1", ar)
    assert fingerprint(m) == before
    events = prune(
        m, {"A": panel(q, "A", "inner"), "B": panel(q, "B", "inner")}, tmp_path
    )
    assert all(e["accepted"] for e in events)
    assert list(m.slots) == ["P"]
    with pytest.raises(ValueError):
        m.remove("P")


def test_snapshot_roundtrip(q, m, tmp_path):
    m.add_task("B", "A")
    m.configure("isolate", "B")
    snapshot(tmp_path / "snap.json", m)
    clone, _ = restore(tmp_path / "snap.json")
    assert fingerprint(clone) == fingerprint(m)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fit_resume(q, m, tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    m.add_task("B", "A")
    m.configure("replay", "B")
    train = panel(q, "B", "train")
    past = {"A": panel(q, "A", "train")}
    inners = {t: panel(q, t, "inner") for t in ("A", "B")}
    a, b = copy.deepcopy(m), copy.deepcopy(m)
    args = dict(
        task="B",
        train=train,
        inners=inners,
        updates=20,
        stream=2001,
        past=past,
        q=q,
        horizons=(16, 20),
        device=device,
    )
    one = fit(a, directory=tmp_path / "full", **args)
    fit(b, directory=tmp_path / "split", pause=7, **args)
    b = copy.deepcopy(m)
    two = fit(b, directory=tmp_path / "split", **args)
    assert fingerprint(a) == fingerprint(b)
    assert one["curves"] == two["curves"]
    assert one["examples"] == two["examples"]
    assert two["buffer"]["units"] == 128


def test_isolate_keeps_previous_function(q, m, tmp_path):
    before = measure_task(m, "A", panel(q, "A", "inner"))
    m.add_task("B", "A")
    m.install("Q1", static_count=768, seed=8)
    m.configure("isolate", "B", "Q1")
    fit(
        m,
        "B",
        panel(q, "B", "train"),
        {"B": panel(q, "B", "inner")},
        updates=16,
        stream=33,
        directory=tmp_path,
    )
    assert measure_task(m, "A", panel(q, "A", "inner")) == before


def test_buffer_episode_integrity(q, m):
    p = panel(q, "B", "train")
    ids = replay_indices(q, "B", p)
    assert len(ids) == len(set(ids)) == 128
    assert max(ids) < len(p) // 2
    record = buffer_record(q, {"B": p})
    assert record["examples"] == 256
    m.add_task("B", "A")
    loss, _, n = loss_batch(m, p, ids[:3], torch.device("cpu"))
    assert n == 6 and loss.isfinite()


def test_inference_frozen(q, m):
    before = fingerprint(m)
    measure_task(m, "A", panel(q, "A", "inner"))
    assert fingerprint(m) == before
    with pytest.raises(ValueError):
        panel(q, "A", "outer")


def test_scratch_no_inherited_values(q, m):
    with torch.no_grad():
        m.gates["P"].fill_(0.7)
    sc = scratch_model(m, q, "A")
    assert sc.parameters_count() == m.parameters_count()
    assert sc.gates["P"] == 0
    assert fingerprint(sc) != fingerprint(m)
