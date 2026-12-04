from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from neurodev_galaxy2.analysis import analyze_search_root
from neurodev_galaxy2.runner import LineageConfig, run_search_lineage
from neurodev_galaxy2.twins import episodic_batch_schedule


def test_episodic_schedule_keeps_calls_aligned_inside_each_update() -> None:
    schedule = episodic_batch_schedule(32, updates=5, batch_size=8, seed=13)
    assert len(schedule) == 5
    for batch in schedule:
        midpoint = len(batch) // 2
        assert all(second == first + 1 for first, second in zip(batch[:midpoint], batch[midpoint:]))


def test_smoke_lineage_is_reconstructible_and_underpowered(tmp_path: Path) -> None:
    run = run_search_lineage(
        LineageConfig.smoke(),
        tmp_path / "run",
        dependency_lock_sha256="a" * 64,
        device=torch.device("cpu"),
    )
    assert run["status"] == "TECHNICAL_SMOKE_ONLY"
    assert run["safe_unique_short"] == 4
    assert run["medium_evaluated"] == 3
    assert run["long_evaluated"] == 2
    assert all(candidate["short"]["recovery_auc_delta"] is None for candidate in run["candidates"])
    assert all(candidate["short"]["locked_observed"] is False for candidate in run["candidates"])
    assert all(
        candidate["frozen"] is None or candidate["frozen"]["locked_observed"] is True
        for candidate in run["candidates"]
    )
    program_path = next((tmp_path / "run/atlas/programs").glob("*.json"))
    program = json.loads(program_path.read_text())
    assert program_path.stat().st_size < 1_000_000
    assert len(program["semantic_program_sha256"]) == 64
    assert program["equality_saturation_audit"]["saturated"] is True
    assert program["equality_saturation_audit"]["full_expression_omitted_from_atlas"] is True
    assert program["static_resource_controls"]["one_control_is_claimed_to_match_both"] is False
    analysis = analyze_search_root(tmp_path, bootstrap_replicates=100)
    assert analysis["status"] == "PILOT_UNDERPOWERED"
    assert analysis["galaxy2_advance_allowed"] is False


def test_runner_refuses_overwrite(tmp_path: Path) -> None:
    config = LineageConfig.smoke()
    run_search_lineage(
        config, tmp_path, dependency_lock_sha256="b" * 64, device=torch.device("cpu")
    )
    try:
        run_search_lineage(
            config, tmp_path, dependency_lock_sha256="b" * 64, device=torch.device("cpu")
        )
    except FileExistsError:
        pass
    else:  # pragma: no cover
        raise AssertionError("runner overwrote a scientific artifact")


def test_champion_only_static_controls_are_selected_after_frozen(tmp_path: Path) -> None:
    config = replace(
        LineageConfig.smoke(),
        static_control_scope="FROZEN_CHAMPION_ONLY",
    )
    run = run_search_lineage(
        config,
        tmp_path / "champion-only",
        dependency_lock_sha256="c" * 64,
        device=torch.device("cpu"),
    )
    frozen = [item for item in run["candidates"] if item["frozen"] is not None]
    selected = [
        item
        for item in frozen
        if item["static_controls"]["selected_for_static_control_evaluation"] is True
    ]
    assert len(selected) == 1
    assert selected[0]["canonical_program_sha256"] == run["static_control_champion_sha256"]
    assert run["static_control_evaluation_scope"] == "FROZEN_CHAMPION_ONLY"
    expected = max(
        frozen,
        key=lambda item: (
            item["long"]["quality"],
            item["canonical_program_sha256"],
        ),
    )
    assert selected[0]["canonical_program_sha256"] == expected["canonical_program_sha256"]
