from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from neurodev_phase5sol1.evolution_analysis import (
    ANALYSIS_SCOPE,
    EVOLUTION_ANALYSIS_SCHEMA,
    analyze_evolution_grid,
    load_evolution_analysis,
    write_evolution_analysis,
)
from neurodev_phase5sol1.evolution_pilot import (
    EvolutionCondition,
    EvolutionPilotConfig,
    write_evolution_pilot,
)

PHASE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evolution_grid(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ...]:
    root = tmp_path_factory.mktemp("evolution-grid")
    paths: list[Path] = []
    for seed in (211, 223):
        for condition in EvolutionCondition:
            path, _ = write_evolution_pilot(
                root,
                seed=seed,
                condition=condition,
                device="cpu",
                config=EvolutionPilotConfig.tiny(),
            )
            paths.append(path)
    return tuple(paths)


def _mapping(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


def _strict_payload_sha256(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _copy_grid(paths: tuple[Path, ...], destination: Path) -> tuple[Path, ...]:
    destination.mkdir()
    copied: list[Path] = []
    for index, source in enumerate(paths):
        target = destination / f"{index:02d}.json"
        shutil.copyfile(source, target)
        copied.append(target)
    return tuple(copied)


def _rewrite(path: Path, mutation: Any) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["artifact_payload_sha256"]
    mutation(raw)
    raw["artifact_payload_sha256"] = _strict_payload_sha256(raw)
    path.write_text(json.dumps(raw, sort_keys=True, allow_nan=False), encoding="utf-8")


def _iter_metric_payloads(analysis: dict[str, Any]) -> Iterator[dict[str, Any]]:
    comparisons = _mapping(analysis["paired_evolved_minus_controls"])
    for comparison in comparisons.values():
        metrics = _mapping(_mapping(comparison)["metrics"])
        for metric in metrics.values():
            yield _mapping(metric)


def test_analysis_requires_full_observed_grid_but_does_not_infer_campaign_completion(
    evolution_grid: tuple[Path, ...],
) -> None:
    analysis = cast(
        dict[str, Any],
        analyze_evolution_grid(evolution_grid, bootstrap_samples=101, bootstrap_seed=7),
    )
    assert analysis["schema_version"] == EVOLUTION_ANALYSIS_SCHEMA
    assert analysis["analysis_scope"] == ANALYSIS_SCOPE
    assert analysis["observed_seeds"] == [211, 223]
    assert analysis["expected_seeds"] is None
    assert analysis["campaign_completeness_assessed"] is False
    assert analysis["campaign_complete"] is None
    assert analysis["completeness_status"] == "NOT_ASSESSED_WITHOUT_EXPECTED_SEEDS"
    assert analysis["causal_claims_allowed"] is False
    assert analysis["superiority_claims_allowed"] is False
    assert analysis["confirmatory_claims_allowed"] is False
    assert analysis["equal_compute_claims_allowed"] is False
    assert set(_mapping(analysis["condition_summaries"])) == {
        condition.value for condition in EvolutionCondition
    }
    assert len(cast(list[object], analysis["input_manifest"])) == 10
    json.dumps(analysis, allow_nan=False)
    assert all(metric["underpowered"] is True for metric in _iter_metric_payloads(analysis))


def test_expected_seed_manifest_is_optional_but_exact_when_supplied(
    evolution_grid: tuple[Path, ...],
) -> None:
    analysis = analyze_evolution_grid(
        evolution_grid,
        expected_seeds=(223, 211),
        bootstrap_samples=17,
    )
    assert analysis["expected_seeds"] == [211, 223]
    assert analysis["campaign_completeness_assessed"] is True
    assert analysis["campaign_complete"] is True
    with pytest.raises(ValueError, match="expected seed manifest mismatch"):
        analyze_evolution_grid(
            evolution_grid,
            expected_seeds=(211, 223, 227),
            bootstrap_samples=17,
        )


def test_missing_or_duplicate_condition_is_rejected(
    evolution_grid: tuple[Path, ...], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="exact five-condition grid"):
        analyze_evolution_grid(evolution_grid[:-1], bootstrap_samples=17)
    duplicate = tmp_path / "duplicate.json"
    shutil.copyfile(evolution_grid[0], duplicate)
    with pytest.raises(ValueError, match="duplicate seed/condition"):
        analyze_evolution_grid((*evolution_grid, duplicate), bootstrap_samples=17)


@pytest.mark.parametrize("mismatch", ["config", "source", "arena"])
def test_pairing_mismatch_is_rejected(
    evolution_grid: tuple[Path, ...], tmp_path: Path, mismatch: str
) -> None:
    paths = _copy_grid(evolution_grid, tmp_path / mismatch)

    def mutate(raw: dict[str, Any]) -> None:
        if mismatch == "config":
            raw["config"]["batch_size"] += 1
            raw["config_sha256"] = _strict_payload_sha256(raw["config"])
        elif mismatch == "source":
            raw["source_sha256_start"] = "a" * 64
            raw["source_sha256_end"] = "a" * 64
        else:
            raw["arena_sha256"]["train"] = "b" * 64

    _rewrite(paths[0], mutate)
    with pytest.raises(ValueError, match=f"not {mismatch}-paired"):
        analyze_evolution_grid(paths, bootstrap_samples=17)


def test_null_pair_is_preserved_and_never_imputed(
    evolution_grid: tuple[Path, ...], tmp_path: Path
) -> None:
    paths = _copy_grid(evolution_grid, tmp_path / "null-grid")
    evolved_211 = next(
        path
        for path in paths
        if (raw := json.loads(path.read_text(encoding="utf-8")))["seed"] == 211
        and raw["condition"] == EvolutionCondition.EVOLVED.value
    )

    def null_frozen(raw: dict[str, Any]) -> None:
        raw["frozen_inference"]["macro_score"] = None

    _rewrite(evolved_211, null_frozen)
    analysis = cast(
        dict[str, Any], analyze_evolution_grid(paths, bootstrap_samples=101, bootstrap_seed=9)
    )
    comparisons = _mapping(analysis["paired_evolved_minus_controls"])
    for comparison in comparisons.values():
        frozen = _mapping(_mapping(_mapping(comparison)["metrics"])["frozen_macro_score"])
        assert frozen["delta_by_seed"]["211"] is None
        assert frozen["n_total_pairs"] == 2
        assert frozen["n_available_pairs"] == 1
        assert frozen["missing_pairs"] == [211]
        assert frozen["nulls_imputed"] is False


def test_bootstrap_is_deterministic_and_seed_paired(
    evolution_grid: tuple[Path, ...],
) -> None:
    first = analyze_evolution_grid(evolution_grid, bootstrap_samples=101, bootstrap_seed=13)
    second = analyze_evolution_grid(evolution_grid, bootstrap_samples=101, bootstrap_seed=13)
    assert first == second
    comparisons = _mapping(first["paired_evolved_minus_controls"])
    for control, comparison in comparisons.items():
        assert comparison["estimand"] == f"EVOLVED_MINUS_{control}"
        assert comparison["seed_paired"] is True
        assert comparison["causal_interpretation_allowed"] is False
        assert comparison["superiority_claim_allowed"] is False


def test_atomic_analysis_roundtrip_and_no_overwrite(
    evolution_grid: tuple[Path, ...], tmp_path: Path
) -> None:
    destination = tmp_path / "analysis.json"
    path, digest = write_evolution_analysis(
        destination,
        evolution_grid,
        expected_seeds=(211, 223),
        bootstrap_samples=101,
        bootstrap_seed=17,
    )
    loaded = load_evolution_analysis(path)
    assert len(digest) == 64
    assert loaded["analysis_payload_sha256"]
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_evolution_analysis(
            destination,
            evolution_grid,
            expected_seeds=(211, 223),
            bootstrap_samples=101,
        )
    assert path.read_bytes() == original


def test_analysis_loader_rejects_tampering(
    evolution_grid: tuple[Path, ...], tmp_path: Path
) -> None:
    path, _ = write_evolution_analysis(
        tmp_path / "analysis.json",
        evolution_grid,
        bootstrap_samples=17,
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["causal_claims_allowed"] = True
    path.write_text(json.dumps(raw, allow_nan=False), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_evolution_analysis(path)


def test_locked_replication_manifest_and_script_are_not_run() -> None:
    manifest_path = PHASE_ROOT / "configs" / "evolution_replication_v1.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stored = manifest.pop("manifest_payload_sha256")
    assert stored == _strict_payload_sha256(manifest)
    assert manifest["status"] == "LOCKED_NOT_RUN"
    assert manifest["results_observed"] is False
    assert manifest["campaign_execution"] == {
        "status": "NOT_RUN",
        "artifacts_observed": 0,
        "expected_artifacts": 40,
    }
    assert manifest["seeds"] == list(range(59401, 59409))
    assert manifest["conditions"] == [condition.value for condition in EvolutionCondition]
    assert manifest["expected_runs"] == 40
    assert manifest["pilot_config"] == EvolutionPilotConfig.canonical().to_dict()
    assert manifest["confirmatory_claims_allowed"] is False
    assert manifest["causal_claims_allowed"] is False
    assert manifest["superiority_claims_allowed"] is False
    assert manifest["equal_compute_claims_allowed"] is False

    script = PHASE_ROOT / "scripts" / "run_evolution_pilots.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    text = script.read_text(encoding="utf-8")
    assert "write_evolution_pilot" in text
    assert "write_evolution_analysis" in text
    assert "RETROSPECTIVE_EVOLUTION_PILOT_NOT_CONFIRMATORY" in text
