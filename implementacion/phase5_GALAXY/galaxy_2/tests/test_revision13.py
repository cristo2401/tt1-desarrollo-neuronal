import pytest
import torch

from neurodev_galaxy2 import runner, twins
from neurodev_galaxy2.arena import ArenaSplit, Mechanism, MechanisticDataset
from neurodev_galaxy2.atlas import AtlasStore, ReplayAtlasStore
from neurodev_galaxy2.contracts import SearchStratum
from neurodev_galaxy2.durability import atomic_text, derived_seed, load_json, save_json, worker_lock
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, ReferenceInterpreter, verify_program
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter


def program(*genes, layout=Layout.SET, state=False):
    return verify_program(
        ProgramGenome(
            layout,
            SearchStratum.CROSS_CALL_STATE if state else SearchStratum.STATELESS,
            tuple(genes),
        ).to_program()
    )


def panels():
    return [
        MechanisticDataset(Mechanism.SET_COPY, split, seed=917, examples=32)
        for split in (
            ArenaSplit.SEARCH_TRAIN,
            ArenaSplit.SEARCH_INNER,
            ArenaSplit.FROZEN_OOD,
            ArenaSplit.ADAPT_TRAIN,
        )
    ]


def test_noop_training_is_bit_exact_across_shadow_programs_and_static_widths(tmp_path):
    verified = [
        program(Gene(GeneKind.IDENTITY)),
        program(Gene(GeneKind.LINEAR, 48)),
        program(Gene(GeneKind.LINEAR, 48), *[Gene(GeneKind.MULTIPLY_INPUT)] * 4),
    ]
    config = twins.TwinConfig(updates=16, evaluation_interval=4, batch_size=8)
    results = [
        twins.evaluate_twins(
            p, *panels(), seed=1427, device=torch.device("cpu"), config=config, cache_root=tmp_path
        ).noop
        for p in verified
    ]
    for width in (4, 48):
        results.append(
            twins.evaluate_static_control(
                "a" * 64,
                width,
                *panels(),
                seed=1427,
                device=torch.device("cpu"),
                config=config,
                cache_root=tmp_path,
            ).noop
        )
    assert all(item == results[0] for item in results)
    assert len(list(tmp_path.glob("*/result.json"))) == 6  # five candidates + ONE shared NOOP


def test_no_fake_retention_or_recovery_and_independent_adaptation_eval():
    evaluation = twins.evaluate_twins(
        program(Gene(GeneKind.IDENTITY)),
        *panels(),
        seed=34,
        device=torch.device("cpu"),
        config=twins.TwinConfig(updates=4, evaluation_interval=2),
    )
    assert evaluation.metrics.frozen_delta is not None
    assert evaluation.metrics.adaptation_auc_delta is not None
    assert evaluation.metrics.retention_delta is None
    assert evaluation.metrics.maximum_damage is None
    assert evaluation.metrics.recovery_auc_delta is None
    assert evaluation.metrics.final_safe is False
    manifests = evaluation.dataset_manifests
    assert manifests[-1]["split"] == "ADAPT_EVAL"
    assert manifests[-1]["dataset_sha256"] != manifests[-2]["dataset_sha256"]
    assert twins.TwinEvaluation.from_dict(evaluation.to_dict()) == evaluation


def test_vertical_shift_breaks_false_grid_row_invariance():
    verified = program(Gene(GeneKind.SHIFT_Y, 1), layout=Layout.GRID)
    model = ReferenceInterpreter(verified)
    x = torch.randn(8, 8, 48, generator=torch.Generator().manual_seed(21))
    swapped = x.reshape(-1, 2, 4, 48).flip(1).reshape_as(x)
    assert not torch.allclose(model(x).output.mean(1), model(swapped).output.mean(1))


def test_pair_register_is_composed_and_state_writes_are_explicit():
    verified = program(
        Gene(GeneKind.PAIR_DOT, 1), Gene(GeneKind.PAIR_NORMALIZE), Gene(GeneKind.PAIR_APPLY)
    )
    x = torch.randn(3, 8, 48)
    out = ReferenceInterpreter(verified)(x).output
    expected = (x @ x.transpose(-1, -2)).softmax(-1) @ x
    torch.testing.assert_close(out, expected)
    readonly = ReferenceInterpreter(program(Gene(GeneKind.ADD_STATE), state=True))(x)
    writable = ReferenceInterpreter(program(Gene(GeneKind.WRITE_STATE), state=True))(x)
    assert readonly.state_writes == 0
    assert writable.state_writes == 1
    torch.testing.assert_close(next(iter(writable.next_state.values())), x.mean(1))


@pytest.mark.parametrize("state", [False, True])
def test_batched_finite_checks_preserve_outputs_gradients_and_state(state):
    genes = [Gene(GeneKind.LINEAR, 12), Gene(GeneKind.GELU)]
    if state:
        genes += [Gene(GeneKind.ADD_STATE), Gene(GeneKind.WRITE_STATE)]
    verified = program(*genes, state=state)
    slow, fast = ReferenceInterpreter(verified), BatchedCheckInterpreter(verified)
    x = torch.randn(4, 8, 48)
    a, b = slow(x), fast(x)
    assert torch.equal(a.output, b.output)
    assert a.state_writes == b.state_writes
    a.output.square().mean().backward()
    b.output.square().mean().backward()
    for p, q in zip(slow.parameters(), fast.parameters(), strict=True):
        assert torch.equal(p.grad, q.grad)
    for key in a.next_state:
        assert torch.equal(a.next_state[key], b.next_state[key])


def test_batched_checks_do_not_hide_bad_intermediates():
    verified = program(Gene(GeneKind.MULTIPLY_INPUT), Gene(GeneKind.TANH))
    with pytest.raises(FloatingPointError, match="intermediate"):
        BatchedCheckInterpreter(verified)(torch.full((2, 8, 48), 1e30))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_optimizer_checkpoint_resume_is_bit_exact(tmp_path, monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    verified = program(Gene(GeneKind.LINEAR, 8), Gene(GeneKind.GELU))
    config = twins.TwinConfig(
        updates=12, evaluation_interval=3, checkpoint_interval=3, batch_size=8
    )
    args = {"seed": 31, "device": torch.device(device), "config": config}
    expected = twins.evaluate_twins(verified, *panels(), **args)
    original = twins.save_checkpoint
    counter = 0

    def interrupted(path, state):
        nonlocal counter
        original(path, state)
        counter += 1
        if counter == 2:
            raise KeyboardInterrupt("simulated power interruption after durable commit")

    with monkeypatch.context() as scoped:
        scoped.setattr(twins, "save_checkpoint", interrupted)
        with pytest.raises(KeyboardInterrupt):
            twins.evaluate_twins(verified, *panels(), **args, cache_root=tmp_path)
    observed = twins.evaluate_twins(verified, *panels(), **args, cache_root=tmp_path)
    assert observed == expected


def test_lineage_replay_resumes_without_duplicate_events(tmp_path, monkeypatch):
    config = runner.LineageConfig.smoke()
    args = {"dependency_lock_sha256": "a" * 64, "device": torch.device("cpu")}
    expected = runner.run_search_lineage(config, tmp_path / "continuous", **args)
    original = ReplayAtlasStore.append

    def interrupted(self, kind, payload):
        event = original(self, kind, payload)
        if event.sequence == 5:
            raise KeyboardInterrupt("power cut")
        return event

    with monkeypatch.context() as scoped:
        scoped.setattr(ReplayAtlasStore, "append", interrupted)
        with pytest.raises(KeyboardInterrupt):
            runner.run_search_lineage(config, tmp_path / "interrupted", **args)
    actual = runner.run_search_lineage(config, tmp_path / "interrupted", **args)
    assert actual == expected


def test_atomic_results_locks_hashes_and_head_crash_recovery(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    from neurodev_galaxy2 import durability

    with monkeypatch.context() as scoped:
        scoped.setattr(durability.os, "link", lambda *a: (_ for _ in ()).throw(OSError("cut")))
        with pytest.raises(OSError):
            atomic_text(path, '{"x":1}', exclusive=True)
    assert not path.exists()
    save_json(path, {"x": 1}, exclusive=True)
    assert load_json(path) == {"x": 1}
    with pytest.raises(FileExistsError):
        save_json(path, {"x": 2}, exclusive=True)
    with (
        worker_lock(tmp_path / "worker.lock"),
        pytest.raises(RuntimeError, match="another worker"),
        worker_lock(tmp_path / "worker.lock"),
    ):
        pass
    atlas = AtlasStore(tmp_path / "atlas")
    atlas.append("A", {"value": 1})
    with monkeypatch.context() as scoped:
        scoped.setattr(
            atlas, "_write_head_locked", lambda *a: (_ for _ in ()).throw(OSError("cut"))
        )
        with pytest.raises(OSError):
            atlas.append("B", {"value": 2})
    recovered = ReplayAtlasStore(tmp_path / "atlas")
    recovered.append("A", {"value": 1})
    recovered.append("B", {"value": 2})
    assert recovered.snapshot(dependency_lock_sha256="b" * 64)["event_count"] == 2


def test_role_seeds_do_not_alias_old_additive_stage_offsets():
    seeds = {
        derived_seed("r13", base, stage, replica)
        for base in (620201001, 620221001)
        for stage in ("short", "medium", "long", "locked")
        for replica in range(8)
    }
    assert len(seeds) == 64


@pytest.mark.parametrize("insertion", ["PRE_BODY", "POST_BODY"])
def test_real_context_probe_uses_different_tasks_and_heldout_return(insertion, tmp_path):
    from neurodev_galaxy2.context_probe import ContextConfig, run_context_probe

    config = ContextConfig(
        width=8,
        insertion=insertion,
        pretrain_updates=4,
        adaptation_updates=4,
        recovery_updates=4,
        examples=32,
        batch_size=8,
    )
    verified = program(Gene(GeneKind.LINEAR, 8), Gene(GeneKind.TANH))
    result = run_context_probe(
        verified, Mechanism.SET_COPY, config, tmp_path, device=torch.device("cpu")
    )
    assert result["anchor_mechanism"] != "SET_COPY"
    panels = result["panels"]
    assert len({p["dataset_sha256"] for p in panels}) == 5
    candidate, noop = result["branches"]["CANDIDATE"], result["branches"]["NOOP"]
    assert (
        result["effects"]["retention_delta"] == candidate["anchor_after_B"] - noop["anchor_after_B"]
    )
    assert (
        result["effects"]["return_A_vs_scratch"]
        == candidate["return_A"]["auc"] - result["scratch_A"]["auc"]
    )
    assert result["galaxy2_advance_allowed"] is False
    assert (
        run_context_probe(
            verified, Mechanism.SET_COPY, config, tmp_path, device=torch.device("cpu")
        )
        == result
    )


def test_stationary_champion_is_frozen_before_any_locked_evaluation(tmp_path):
    run = runner.run_search_lineage(
        runner.LineageConfig.smoke(),
        tmp_path,
        dependency_lock_sha256="a" * 64,
        device=torch.device("cpu"),
    )
    events = AtlasStore(tmp_path / "atlas").read_events()
    freeze = next(e.sequence for e in events if e.kind == "CHAMPION_FREEZE")
    assert all(e.sequence > freeze for e in events if e.kind == "LOCKED_TWIN_EVALUATION")
    assert run["champion_selection_basis"] == "LONG_SEARCH_INNER"
