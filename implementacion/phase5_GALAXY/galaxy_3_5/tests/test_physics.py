import copy

import pytest
import torch
from galaxy2_r14.core import panels
from galaxy35.common import initialize, settings
from galaxy35.experiment import arm_specs, make_arm
from galaxy35.features import compute
from galaxy35.graph import encode
from galaxy35.runtime import PairCarrier, assert_neutral, transaction
from galaxy35.training import fit, restore_model
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_checkpoint
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, verify_program
from neurodev_galaxy2.twins import module_sha256


@pytest.fixture(autouse=True)
def deterministic():
    initialize()


def piece(layout="SET", state=True):
    genes = [Gene(GeneKind.LINEAR, 16), Gene(GeneKind.TANH)]
    if state:
        genes += [Gene(GeneKind.WRITE_STATE), Gene(GeneKind.ADD_STATE)]
    g = ProgramGenome(
        Layout(layout),
        SearchStratum.CROSS_CALL_STATE if state else SearchStratum.STATELESS,
        tuple(genes),
    )
    v = verify_program(g.to_program())
    return {"genome": g.to_dict(), "program_sha256": v.program_sha256}


@pytest.mark.parametrize("layout", ["SET", "SEQUENCE", "GRID"])
@pytest.mark.parametrize("site", ["PRE_BODY", "POST_BODY"])
def test_neutral_namespace_and_opening(layout, site):
    row = piece(layout)
    parent = PairCarrier(1, site, layout=layout)
    model = copy.deepcopy(parent).install("P", row, seed=2).install("Q", row, seed=3)
    x = torch.randn(4, 8, 48)
    assert_neutral(parent, model, x)
    assert model(x, {})[1] == {}
    model(x, {})[0].square().mean().backward()
    assert model.gates["P"].grad.abs() > 0
    assert model.gates["Q"].grad.abs() > 0
    with torch.no_grad():
        model.gates["P"].fill_(0.3)
    _, state, writes = model(x, {})
    assert writes > 0 and all(k.startswith("P/") for k in state)
    before = {k: v.clone() for k, v in state.items()}
    model(x, state)
    assert all(torch.equal(v, before[k]) for k, v in state.items())
    established = copy.deepcopy(parent).install("P", row, seed=2)
    with torch.no_grad():
        established.gates["P"].fill_(0.3)
    assert_neutral(established, model, x, state)
    with torch.no_grad():
        model.gates["Q"].fill_(0.2)
    _, both, _ = model(x, state)
    assert {k.split("/")[0] for k in both} == {"P", "Q"}
    assert all(
        both[p].data_ptr() != both[q].data_ptr() for p in both for q in both if p != q
    )


def test_structure_roundtrip_and_freeze():
    model = PairCarrier(1, "PRE_BODY", layout="SET").install("P", piece(), seed=3)
    model.freeze_slot("P")
    restored = PairCarrier.from_description(model.description())
    restored.load_state_dict(model.state_dict())
    assert module_sha256(restored) == module_sha256(model)
    assert not restored.gates["P"].requires_grad
    assert not any(p.requires_grad for p in restored.slots["P"].parameters())
    with pytest.raises(ValueError):
        model.install("P", piece(), seed=3)
    with pytest.raises(ValueError):
        PairCarrier(1, "PRE_BODY", layout="SET").install("P", piece("GRID"), seed=3)
    with pytest.raises(ValueError):
        model(torch.randn(2, 8, 48), {"Q/foreign": torch.zeros(2, 48)})


def test_transaction_restores_structure_gradients_modes_and_rng():
    model = PairCarrier(1, "PRE_BODY", layout="SET")
    model.head["body"].eval()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    before, rng = module_sha256(model), torch.get_rng_state().clone()
    with pytest.raises(RuntimeError), transaction(model):
        model.install("Q", piece(), seed=4)
        model.train()
        torch.randn(8)
        with torch.no_grad():
            next(model.parameters()).add_(2)
        raise RuntimeError("injected failure")
    assert not model.slots and not model.head["body"].training
    assert module_sha256(model) == before and torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in model.parameters())


@pytest.mark.parametrize("episodic", [False, True])
def test_resume_is_exact(tmp_path, episodic):
    cfg = {
        **settings(),
        "pretrain_train_examples": 64,
        "qualification_examples": 64,
        "evaluation_examples": 64,
        "adaptation_train_examples": 64,
        "curve_interval": 4,
        "checkpoint_interval": 4,
    }
    data = panels(3500, "SET_EPISODIC" if episodic else "SET_COMPOSITION", cfg)
    base = (
        PairCarrier(1, "POST_BODY", layout="SET")
        .install("P", piece(), seed=3)
        .install("Q", piece(), seed=4)
    )
    full = copy.deepcopy(base)
    result = fit(
        full,
        data["b_train"],
        data["b_qual"],
        updates=8,
        seed=4,
        directory=tmp_path / "full",
        cfg=cfg,
        horizons=[4, 8],
    )
    partial = fit(
        copy.deepcopy(base),
        data["b_train"],
        data["b_qual"],
        updates=8,
        seed=4,
        directory=tmp_path / "resume",
        cfg=cfg,
        horizons=[4, 8],
        pause_after=4,
    )
    assert partial["status"] == "PAUSED"
    resumed = copy.deepcopy(base)
    again = fit(
        resumed,
        data["b_train"],
        data["b_qual"],
        updates=8,
        seed=4,
        directory=tmp_path / "resume",
        cfg=cfg,
        horizons=[4, 8],
    )
    assert result["model_sha256"] == again["model_sha256"]
    assert result["curve"] == again["curve"] and result["horizons"] == again["horizons"]
    loaded, saved = restore_model(tmp_path / "resume/checkpoint.json")
    assert saved["episode_boundary"] and module_sha256(loaded) == module_sha256(full)
    a = load_checkpoint(tmp_path / "full/checkpoint.json", device=torch.device("cpu"))
    b = load_checkpoint(tmp_path / "resume/checkpoint.json", device=torch.device("cpu"))
    for i, values in a["optimizer"]["state"].items():
        for k, value in values.items():
            assert torch.equal(value, b["optimizer"]["state"][i][k])


def test_graph_physical_ports_and_state():
    graph = encode(piece())
    assert len(graph["nodes"]) == graph["physical_node_count"]
    assert any(edge[2] == 3 for edge in graph["edges"])
    assert {0, 1} <= {edge[2] for edge in graph["edges"]}
    assert len({len(row) for row in graph["nodes"]}) == 1


def test_probes_preserve_receiver_and_reject_outer():
    data = panels(35101, "SET_EPISODIC", settings())
    q = {
        "layout": "SET",
        "insertion": "PRE_BODY",
        "regime": "F",
        "cohort": "technical",
        "init": 0,
    }
    p, candidate = piece(state=True), piece(state=False)
    parent = PairCarrier(1, "PRE_BODY", layout="SET")
    parent.head["body"].eval()
    for param in parent.parameters():
        param.grad = torch.ones_like(param)
    before, rng = module_sha256(parent), torch.get_rng_state().clone()
    result = compute(
        q, p, [candidate], parent, {k: data[k] for k in ("a_qual", "b_train")}
    )
    assert not result["outer_panels_used"] and result["optimizer_steps"] == 0
    assert module_sha256(parent) == before and torch.equal(rng, torch.get_rng_state())
    assert not parent.head["body"].training
    assert all(
        torch.equal(param.grad, torch.ones_like(param)) for param in parent.parameters()
    )
    with pytest.raises(ValueError):
        compute(
            q,
            p,
            [candidate],
            parent,
            {"a_qual": data["a_eval"], "b_train": data["b_train"]},
        )
    with pytest.raises(ValueError):
        compute(
            q,
            p,
            [candidate],
            parent,
            {"a_qual": data["a_qual"], "b_train": data["b_eval"]},
        )


def test_paired_initialization_and_incremental_controls():
    p, qs = piece(state=True), [piece(state=False)] * 4
    block = {"members": [p, *qs]}
    arms, refs = arm_specs(block)
    assert len(arms) <= 28 and len(refs) == 9
    q = {"cohort": "test", "init": 0}
    parent = PairCarrier(2, "POST_BODY", layout="SET")
    pair = make_arm(parent, q, arms["PQ0"])
    p_only = make_arm(parent, q, arms["P"])
    q_only = make_arm(parent, q, arms["Q0"])
    assert module_sha256(pair.slots["P"]) == module_sha256(p_only.slots["P"])
    assert module_sha256(pair.slots["Q"]) == module_sha256(q_only.slots["Q"])
    control = make_arm(parent, q, arms[refs["PQ0"]["PARAMETER_STATIC"]])
    assert module_sha256(control.slots["P"]) == module_sha256(pair.slots["P"])
    assert sum(x.numel() for x in control.slots["Q"].parameters()) == sum(
        x.numel() for x in pair.slots["Q"].parameters()
    )


def test_frozen_p_and_gate_cannot_decay(tmp_path):
    cfg = {
        **settings(),
        "pretrain_train_examples": 64,
        "qualification_examples": 64,
        "evaluation_examples": 64,
        "adaptation_train_examples": 64,
    }
    data = panels(3501, "SET_EPISODIC", cfg)
    model = PairCarrier(2, "PRE_BODY", layout="SET").install("P", piece(), seed=1)
    with torch.no_grad():
        model.gates["P"].fill_(0.25)
    model.freeze_slot("P")
    old = module_sha256(model.slots["P"])
    fit(
        model,
        data["b_train"],
        data["b_qual"],
        updates=4,
        seed=2,
        directory=tmp_path,
        cfg=cfg,
    )
    assert module_sha256(model.slots["P"]) == old and float(model.gates["P"]) == 0.25
