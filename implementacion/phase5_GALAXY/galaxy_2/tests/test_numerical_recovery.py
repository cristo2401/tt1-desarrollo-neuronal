from dataclasses import replace

import pytest
import torch

from neurodev_galaxy2 import runner, twins
from neurodev_galaxy2.analysis import AnalysisError, _load_run
from neurodev_galaxy2.atlas import AtlasStore
from neurodev_galaxy2.contracts import Rung, SearchStratum
from neurodev_galaxy2.durability import load_json, save_json
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, verify_program


def config():
    return replace(runner.LineageConfig.smoke(seed=919), short_unique=6,
                   maximum_proposals=64, medium_global_top=3, medium_niche_top=0,
                   medium_audit=2, long_top=2, long_audit=1)


ARGS = {"dependency_lock_sha256": "a" * 64, "device": torch.device("cpu")}


@pytest.mark.parametrize("stage", ["MEDIUM", "LONG", "LOCKED"])
def test_candidate_failure_is_retained_without_replacement(tmp_path, monkeypatch, stage):
    original = runner._evaluate
    failed = []

    def evaluate(verified, cfg, rung, **kwargs):
        actual = "LOCKED" if kwargs.get("locked") else rung.value
        if actual == stage and not failed:
            failed.append(verified.program_sha256)
            raise twins.TwinNumericalFailure(twins.TwinBranch.CANDIDATE, "injected instability")
        return original(verified, cfg, rung, **kwargs)

    monkeypatch.setattr(runner, "_evaluate", evaluate)
    result = runner.run_search_lineage(config(), tmp_path, **ARGS)
    assert result["lineage_complete"]
    assert result["runtime_failures"] == 1
    assert result["medium_evaluated"] == 5
    assert result["numerical_failures"][0]["stage"] == stage
    row = next(c for c in result["candidates"] if c["canonical_program_sha256"] == failed[0])
    assert row[{"MEDIUM": "medium", "LONG": "long", "LOCKED": "frozen"}[stage]] is None
    events = AtlasStore(tmp_path / "atlas").read_events()
    assert sum(e.kind == "NUMERICAL_REJECTION" for e in events) == 1
    # Held-out failure cannot change the champion already chosen on discovery.
    freeze = next(e.payload["program_sha256"] for e in events if e.kind == "CHAMPION_FREEZE")
    assert result["static_control_champion_sha256"] == freeze
    if stage != "LOCKED":
        assert freeze != failed[0]


@pytest.mark.parametrize("kind", ["noop", "unattributed", "infrastructure"])
def test_non_candidate_failures_are_not_swallowed(tmp_path, monkeypatch, kind):
    original = runner._evaluate
    error = {
        "noop": twins.TwinNumericalFailure(twins.TwinBranch.NOOP_RESOURCE_SHAM, "control failed"),
        "unattributed": FloatingPointError("unknown source"),
        "infrastructure": RuntimeError("OOM or programming bug"),
    }[kind]

    def evaluate(verified, cfg, rung, **kwargs):
        if rung is Rung.MEDIUM:
            raise error
        return original(verified, cfg, rung, **kwargs)

    monkeypatch.setattr(runner, "_evaluate", evaluate)
    with pytest.raises(type(error), match=str(error)):
        runner.run_search_lineage(config(), tmp_path, **ARGS)
    assert not (tmp_path / "run.json").exists()


def test_no_stable_long_candidate_requires_review(tmp_path, monkeypatch):
    original = runner._evaluate

    def evaluate(verified, cfg, rung, **kwargs):
        if rung is Rung.LONG:
            raise twins.TwinNumericalFailure(twins.TwinBranch.CANDIDATE, "unstable")
        return original(verified, cfg, rung, **kwargs)

    monkeypatch.setattr(runner, "_evaluate", evaluate)
    with pytest.raises(RuntimeError, match="no stable long candidates"):
        runner.run_search_lineage(config(), tmp_path, **ARGS)


def test_failed_frozen_champion_cannot_be_replaced_or_analyzed(tmp_path, monkeypatch):
    original = runner._evaluate

    def evaluate(verified, cfg, rung, **kwargs):
        if kwargs.get("locked"):
            raise twins.TwinNumericalFailure(twins.TwinBranch.CANDIDATE, "locked failure")
        return original(verified, cfg, rung, **kwargs)

    monkeypatch.setattr(runner, "_evaluate", evaluate)
    result = runner.run_search_lineage(config(), tmp_path, **ARGS)
    assert result["lineage_complete"] and not result["frozen_champion_usable"]
    with pytest.raises(AnalysisError, match="frozen champion failed"):
        _load_run(tmp_path / "run.json")


def test_legacy_failure_is_attributed_once_then_cached(tmp_path, monkeypatch):
    verified = verify_program(ProgramGenome(Layout.SET, SearchStratum.STATELESS,
                                          (Gene(GeneKind.IDENTITY),)).to_program())
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise twins.TwinNumericalFailure(twins.TwinBranch.CANDIDATE, "unstable")

    monkeypatch.setattr(runner, "evaluate_twins", fail)
    args = dict(seed=9, device=torch.device("cpu"), repetitions=3, cache_root=tmp_path)
    with pytest.raises(twins.TwinNumericalFailure):
        runner._evaluate(verified, config(), Rung.MEDIUM, **args)
    cache = next((tmp_path / "replicas").glob("*.json"))
    legacy = load_json(cache)
    legacy.pop("failure_branch")
    save_json(cache, legacy)
    with pytest.raises(twins.TwinNumericalFailure):
        runner._evaluate(verified, config(), Rung.MEDIUM, **args)
    with pytest.raises(twins.TwinNumericalFailure):
        runner._evaluate(verified, config(), Rung.MEDIUM, **args)
    assert len(calls) == 2  # not a repeated retry, nor three survivor-only replicas
    assert load_json(cache)["failure_branch"] == "CANDIDATE"


def test_twin_error_records_the_actual_arm(monkeypatch):
    verified = verify_program(ProgramGenome(Layout.SET, SearchStratum.STATELESS,
                                          (Gene(GeneKind.IDENTITY),)).to_program())
    panels = runner._datasets(config(), 17, locked=False)
    original = twins._run_branch

    def fail(model, branch, *args, **kwargs):
        if branch is twins.TwinBranch.NOOP_RESOURCE_SHAM:
            raise FloatingPointError("actual control error")
        return original(model, branch, *args, **kwargs)

    monkeypatch.setattr(twins, "_run_branch", fail)
    with pytest.raises(twins.TwinNumericalFailure) as exc:
        twins.evaluate_twins(verified, *panels, seed=17, device=torch.device("cpu"),
                             config=twins.TwinConfig(updates=2, evaluation_interval=1))
    assert exc.value.branch is twins.TwinBranch.NOOP_RESOURCE_SHAM


def test_failure_event_is_replayed_exactly_after_interruption(tmp_path, monkeypatch):
    from neurodev_galaxy2.atlas import ReplayAtlasStore
    original = runner._evaluate
    target = []

    def evaluate(verified, cfg, rung, **kwargs):
        if rung is Rung.MEDIUM:
            if not target:
                target.append(verified.program_sha256)
            if verified.program_sha256 == target[0]:
                raise twins.TwinNumericalFailure(twins.TwinBranch.CANDIDATE, "reproducible")
        return original(verified, cfg, rung, **kwargs)

    monkeypatch.setattr(runner, "_evaluate", evaluate)
    expected = runner.run_search_lineage(config(), tmp_path / "continuous", **ARGS)
    append = ReplayAtlasStore.append

    def interrupt(self, kind, payload):
        value = append(self, kind, payload)
        if kind == "NUMERICAL_REJECTION":
            raise KeyboardInterrupt("power cut after durable rejection")
        return value

    with monkeypatch.context() as scoped:
        scoped.setattr(ReplayAtlasStore, "append", interrupt)
        with pytest.raises(KeyboardInterrupt):
            runner.run_search_lineage(config(), tmp_path / "resumed", **ARGS)
    actual = runner.run_search_lineage(config(), tmp_path / "resumed", **ARGS)
    assert actual == expected


def test_static_control_failure_is_not_hidden(tmp_path, monkeypatch):
    from neurodev_galaxy2.controls import static_profile
    original_match = runner.match_static_controls

    def fail(*args, **kwargs):
        raise FloatingPointError("static control failed")

    # Ensure this small fixture exercises a control even if none of its random
    # programs has a feasible resource match in the production grid.
    monkeypatch.setattr(runner, "match_static_controls", lambda verified: replace(
        original_match(verified), compute_control=static_profile(4)
    ))
    monkeypatch.setattr(runner, "_evaluate_static_control_macro", fail)
    with pytest.raises(FloatingPointError, match="static control failed"):
        runner.run_search_lineage(config(), tmp_path, **ARGS)
    assert not (tmp_path / "run.json").exists()
