import copy

import pytest
import torch
from galaxy2_r14.core import panels
from galaxy35.common import initialize
from galaxy35.runtime import PairCarrier, transaction
from galaxy35.training import fit
from galaxy35r1.catalog import temporal_probe
from galaxy35r1.common import settings
from galaxy35r1.features import compute
from galaxy35r1.runtime import (
    BootstrapCarrier,
    assert_neutral_episode,
    empty_state,
    legacy_clone,
    restore_model,
)
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import load_checkpoint, save_checkpoint
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, verify_program
from neurodev_galaxy2.twins import module_sha256


@pytest.fixture(autouse=True)
def deterministic():
    initialize()
    torch.manual_seed(351)


def piece(layout="SET", kind="pure"):
    kinds = {
        "pure": [Gene(GeneKind.WRITE_STATE), Gene(GeneKind.ADD_STATE)],
        "read": [Gene(GeneKind.ADD_STATE)],
        "dead": [
            Gene(GeneKind.ADD_STATE),
            Gene(GeneKind.WRITE_STATE),
            Gene(GeneKind.SUBTRACT_INPUT),
        ],
        "linear": [
            Gene(GeneKind.LINEAR, 8),
            Gene(GeneKind.WRITE_STATE),
            Gene(GeneKind.ADD_STATE),
        ],
    }
    genome = ProgramGenome(
        Layout(layout), SearchStratum.CROSS_CALL_STATE, tuple(kinds[kind])
    )
    verified = verify_program(genome.to_program())
    return {
        "genome": genome.to_dict(),
        "program_sha256": verified.program_sha256,
        "temporal_probe": temporal_probe(verified),
    }


@pytest.mark.parametrize("layout", ["SET", "SEQUENCE", "GRID"])
@pytest.mark.parametrize("site", ["PRE_BODY", "POST_BODY"])
def test_pure_memory_can_open_without_changing_initial_output(layout, site):
    row = piece(layout)
    parent = BootstrapCarrier(1, site, layout=layout)
    calls = [torch.randn(8, 8, 48), torch.randn(8, 8, 48)]
    for policy in ("strict", "private"):
        model = copy.deepcopy(parent).install("P", row, seed=3)
        model.policy = policy
        evidence = assert_neutral_episode(parent, model, calls)
        assert evidence["public_and_output_neutral"]
        _, state, writes = model(calls[0], {})
        second, _, _ = model(calls[1], state)
        second.square().mean().backward()
        if policy == "strict":
            assert (
                float(model.gates["P"].grad) == 0
                and state == empty_state()
                and writes == 0
            )
        else:
            assert (
                float(model.gates["P"].grad.abs()) > 0
                and state["private"]
                and not state["public"]
                and writes > 0
            )
            assert evidence["private_peak_bytes"] > 0


@pytest.mark.parametrize("gate", [0.0, 0.2])
@pytest.mark.parametrize("site", ["PRE_BODY", "POST_BODY"])
def test_strict_is_exact_legacy(gate, site):
    old = (
        PairCarrier(1, site, layout="SET")
        .install("P", piece(kind="linear"), seed=2)
        .install("Q", piece(), seed=3)
    )
    new = (
        BootstrapCarrier(1, site, layout="SET", policy="strict")
        .install("P", piece(kind="linear"), seed=2)
        .install("Q", piece(), seed=3)
    )
    with torch.no_grad():
        old.gates["P"].fill_(gate)
        old.gates["Q"].fill_(gate)
    new.load_state_dict(old.state_dict())
    a, b = {}, {}
    for _ in range(3):
        x = torch.randn(8, 8, 48)
        za, a, wa = old(x, a)
        zb, b, wb = new(x, b)
        assert torch.equal(za, zb) and wa == wb and not b["private"]
        assert a.keys() == b["public"].keys()
        assert all(torch.equal(v, b["public"][k]) for k, v in a.items())


def test_promotion_reset_and_input_nonmutation():
    model = (
        BootstrapCarrier(1, "PRE_BODY", layout="SET")
        .install("P", piece(), seed=2)
        .install("Q", piece(), seed=3)
    )
    x = torch.randn(8, 8, 48)
    _, state, _ = model(x, {})
    before = {k: v.clone() for k, v in state["private"].items()}
    with torch.no_grad():
        model.gates["P"].fill_(0.2)
    output, after, _ = model(x, state)
    assert all(k.startswith("P/") for k in after["public"])
    assert all(k.startswith("Q/") for k in after["private"])
    assert all(torch.equal(v, state["private"][k]) for k, v in before.items())
    reset = model(x, {})[0]
    assert not torch.equal(output, reset)
    assert torch.equal(reset, model(x, {})[0])
    with pytest.raises(ValueError):
        model(x, {"public": {"foreign": torch.zeros(8, 48)}, "private": {}})
    bad = {
        "public": {},
        "private": {next(iter(before)): torch.full((8, 48), float("nan"))},
    }
    with pytest.raises(ValueError):
        model(x, bad)


def test_inference_checkpoint_private_continuation(tmp_path):
    model = BootstrapCarrier(1, "PRE_BODY", layout="SET").install("P", piece(), seed=2)
    x, y = torch.randn(8, 8, 48), torch.randn(8, 8, 48)
    with torch.no_grad():
        _, state, _ = model(x, {})
        save_checkpoint(
            tmp_path / "episode.json",
            {
                "description": model.description(),
                "model": model.state_dict(),
                "state": state,
                "episode_boundary": False,
            },
        )
        restored, saved = restore_model(tmp_path / "episode.json")
        model.gates["P"].fill_(0.2)
        restored.gates["P"].fill_(0.2)
        assert torch.equal(model(y, state)[0], restored(y, saved["state"])[0])
        assert saved["state"]["private"] and not saved["episode_boundary"]


@pytest.mark.parametrize("policy", ["strict", "private"])
def test_training_resume_exact(tmp_path, policy):
    cfg = {
        **settings(),
        "pretrain_train_examples": 64,
        "qualification_examples": 64,
        "evaluation_examples": 64,
        "adaptation_train_examples": 64,
        "checkpoint_interval": 4,
        "curve_interval": 4,
    }
    data = panels(3510, "SET_EPISODIC", cfg)
    base = BootstrapCarrier(1, "PRE_BODY", layout="SET", policy=policy).install(
        "P", piece(), seed=2
    )
    kwargs = {"updates": 8, "seed": 4, "cfg": cfg, "horizons": [4, 8]}
    full, partial = copy.deepcopy(base), copy.deepcopy(base)
    a = fit(
        full, data["b_train"], data["b_qual"], directory=tmp_path / "full", **kwargs
    )
    fit(
        partial,
        data["b_train"],
        data["b_qual"],
        directory=tmp_path / "resume",
        pause_after=4,
        **kwargs,
    )
    b = fit(
        copy.deepcopy(base),
        data["b_train"],
        data["b_qual"],
        directory=tmp_path / "resume",
        **kwargs,
    )
    assert a["model_sha256"] == b["model_sha256"] and a["horizons"] == b["horizons"]
    sa = load_checkpoint(tmp_path / "full/checkpoint.json", device=torch.device("cpu"))
    sb = load_checkpoint(
        tmp_path / "resume/checkpoint.json", device=torch.device("cpu")
    )
    assert sb["state"] == {} and sb["episode_boundary"]
    assert torch.equal(sa["rng"]["torch"], sb["rng"]["torch"])
    for name, fields in sa["optimizer"]["state"].items():
        for field, value in fields.items():
            assert torch.equal(value, sb["optimizer"]["state"][name][field])


def test_probe_distinguishes_temporal_and_read_only():
    assert piece()["temporal_probe"]["temporal_transport"]
    assert piece()["temporal_probe"]["cold_identity"]
    read = piece(kind="read")["temporal_probe"]
    assert not read["temporal_transport"]
    assert all(r["injected_reset_rms"] > 0 for r in read["measurements"])


def test_probes_no_outer_no_mutation_no_rng_leak():
    data = panels(35101, "SET_EPISODIC", settings())
    q = {
        "layout": "SET",
        "insertion": "PRE_BODY",
        "regime": "F",
        "cohort": "technical",
        "init": 0,
        "policy": "private",
    }
    model = BootstrapCarrier(1, "PRE_BODY", layout="SET")
    model.head["body"].eval()
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    p, candidate = piece(), piece(kind="linear")
    before, rng = module_sha256(model), torch.get_rng_state().clone()
    result = compute(
        q, p, [candidate], model, {k: data[k] for k in ("a_qual", "b_train")}
    )
    assert len(result["candidates"][0]["gradient_probe"]) == 22
    assert result["optimizer_steps"] == 0 and not result["outer_panels_used"]
    assert module_sha256(model) == before and torch.equal(rng, torch.get_rng_state())
    assert not model.head["body"].training
    assert all(torch.equal(p.grad, torch.ones_like(p)) for p in model.parameters())
    assert module_sha256(legacy_clone(model)) == before
    with pytest.raises(ValueError):
        compute(
            q,
            p,
            [candidate],
            model,
            {"a_qual": data["a_eval"], "b_train": data["b_train"]},
        )
    with pytest.raises(ValueError):
        compute(
            q,
            p,
            [candidate],
            model,
            {"a_qual": data["a_qual"], "b_train": data["b_eval"]},
        )


def test_transaction_and_description():
    model = BootstrapCarrier(1, "PRE_BODY", layout="SET")
    before = module_sha256(model)
    with pytest.raises(RuntimeError), transaction(model):
        model.policy = "strict"
        model.install("P", piece(), seed=2)
        raise RuntimeError("injected")
    assert (
        model.policy == "private" and not model.slots and module_sha256(model) == before
    )
    model.install("P", piece(), seed=2).freeze_slot("P")
    restored = BootstrapCarrier.from_description(model.description())
    restored.load_state_dict(model.state_dict())
    assert restored.description() == model.description()
    assert module_sha256(restored) == module_sha256(model)
