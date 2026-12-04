import copy

import pytest
import torch
from galaxy2_r14.core import panels
from galaxy35.common import initialize, settings
from galaxy35.diagnostics import state_panel
from galaxy35.established import adapt, arms, prepare_parent
from galaxy35.runtime import PairCarrier
from galaxy35.training import fit
from neurodev_galaxy2.durability import load_checkpoint
from neurodev_galaxy2.twins import module_sha256
from test_physics import piece


def test_state_interventions_are_separate_and_nonmutating():
    initialize()
    cfg = {**settings(), "qualification_examples": 64, "evaluation_examples": 64}
    data = panels(350015, "SET_EPISODIC", cfg)
    model = (
        PairCarrier(35, "PRE_BODY", layout="SET")
        .install("P", piece(), seed=1)
        .install("Q", piece(), seed=2)
    )
    before = module_sha256(model)
    unavailable = state_panel(model, data["b_eval"], seed=35)
    assert (
        not unavailable["available"]
        and unavailable["reason"] == "no_committed_state_at_checkpoint"
    )
    with torch.no_grad():
        model.gates["P"].fill_(0.2)
        model.gates["Q"].fill_(0.3)
    before = module_sha256(model)
    model.head["body"].eval()
    measured = state_panel(model, data["b_eval"], seed=35)
    assert measured["evaluations"] == 28
    assert set(measured["interventions"]) == {"P", "Q", "BOTH"}
    assert all(len(row["permuted"]) == 8 for row in measured["interventions"].values())
    assert module_sha256(model) == before and not model.head["body"].training
    with pytest.raises(ValueError):
        state_panel(model, data["b_eval"], seed=35, permutations=0)


def test_established_contract_freezes_weights_and_gate(tmp_path):
    initialize()
    cfg = {
        **settings(),
        "pretrain_train_examples": 512,
        "qualification_examples": 128,
        "evaluation_examples": 128,
        "adaptation_train_examples": 64,
        "adaptation_updates": 8,
    }
    data = panels(35, "SET_COMPOSITION", cfg)
    q = {
        "cohort": "technical_E",
        "block": "test",
        "layout": "SET",
        "insertion": "POST_BODY",
        "mechanism": "SET_COMPOSITION",
        "data_replica": 0,
        "init": 0,
        "regime": "E_FROZEN",
    }
    parent, metadata = prepare_parent(
        q, piece(state=False), data, tmp_path / "parent", cfg=cfg
    )
    assert metadata["qualified"]
    candidates = [piece(state=False) for _ in range(4)]
    options, references = arms(parent, q, candidates)
    assert "NOOP" not in options and "P" in options
    model = options["PQ0"]
    before = {
        k: v.clone()
        for k, v in model.state_dict().items()
        if k.startswith("slots.P.") or k == "gates.P"
    }
    assert not model.gates["P"].requires_grad
    for static in references["PQ0"].values():
        assert module_sha256(options[static].slots["P"]) == module_sha256(
            parent.slots["P"]
        )
    result = adapt(parent, model, q, data, tmp_path / "adapt", cfg=cfg)
    assert result["updates"] == 8
    assert all(torch.equal(model.state_dict()[k], v) for k, v in before.items())
    checkpoint = load_checkpoint(
        tmp_path / "adapt/checkpoint.json", device=torch.device("cpu")
    )
    assert all(int(v["step"]) == 8 for v in checkpoint["optimizer"]["state"].values())
    plastic, _ = arms(parent, {**q, "regime": "E_PLASTIC"}, candidates)
    assert plastic["PQ0"].gates["P"].requires_grad


def test_mid_episode_exception_replays_last_atomic_update(tmp_path):
    initialize()
    cfg = {
        **settings(),
        "pretrain_train_examples": 64,
        "qualification_examples": 64,
        "evaluation_examples": 64,
        "adaptation_train_examples": 64,
        "curve_interval": 4,
        "checkpoint_interval": 4,
    }
    data = panels(35101, "SET_EPISODIC", cfg)
    parent = PairCarrier(1, "PRE_BODY", layout="SET").install("P", piece(), seed=3)
    kwargs = {
        "train": data["b_train"],
        "report": data["b_qual"],
        "updates": 8,
        "seed": 35,
        "cfg": cfg,
        "horizons": [4, 8],
    }
    complete = fit(copy.deepcopy(parent), **kwargs, directory=tmp_path / "complete")
    fit(copy.deepcopy(parent), **kwargs, directory=tmp_path / "resume", pause_after=4)
    interrupted = copy.deepcopy(parent)
    original = interrupted.forward
    calls = []

    def crash_second_call(x, state=None):
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("power loss inside second call")
        return original(x, state)

    interrupted.forward = crash_second_call
    with pytest.raises(RuntimeError, match="power loss"):
        fit(interrupted, **kwargs, directory=tmp_path / "resume")
    resumed = fit(copy.deepcopy(parent), **kwargs, directory=tmp_path / "resume")
    assert resumed["model_sha256"] == complete["model_sha256"]
    assert resumed["horizons"] == complete["horizons"]
