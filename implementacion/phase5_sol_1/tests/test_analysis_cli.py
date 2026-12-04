from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest

from neurodev_phase5sol1.analysis import (
    AnalysisError,
    ExpectedDesignManifest,
    analyze_discovery_root,
    load_expected_design_manifest,
    write_json_atomic,
)
from neurodev_phase5sol1.artifacts import (
    CapabilityMetric,
    DiscoveryRunArtifact,
    RunIdentity,
    RunMetrics,
    json_sha256,
)
from neurodev_phase5sol1.cli import main

PHASE_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_MANIFEST = PHASE_ROOT / "configs" / "upstream_manifest.json"


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _write_grid(
    root: Path,
    *,
    donors: tuple[int, ...] = (9001, 9002, 9003, 9004, 9005, 9006),
    child_seeds: tuple[int, ...] = (1, 2),
    conditions: tuple[str, ...] = ("A", "B"),
    controllers: tuple[str, ...] = ("CQL", "FIXED"),
    null_resource_at: tuple[int, int, str, str] | None = None,
    arena_mismatch_at: tuple[int, int, str, str] | None = None,
    config_mismatch_at: tuple[int, int, str, str] | None = None,
    preintervention_mismatch_at: tuple[int, int, str, str] | None = None,
) -> tuple[Path, ...]:
    paths: list[Path] = []
    for donor in donors:
        for child in child_seeds:
            for condition in conditions:
                for controller in controllers:
                    condition_effect = 0.10 if condition == "A" else 0.0
                    controller_effect = 0.03 if controller == "CQL" else 0.0
                    nuisance = (donor - donors[0]) * 0.001 + child * 0.0001
                    effect = condition_effect + controller_effect + nuisance
                    first = CapabilityMetric(
                        acquisition_auc=0.40 + effect,
                        acquisition_endpoint=0.50 + effect,
                        acquisition_peak_to_final_retention=-0.05 + effect,
                        frozen_generalization_score=0.45 + effect,
                        frozen_generalization_gap=-0.05,
                        recovery_auc=0.42 + effect,
                        recovery_endpoint=0.52 + effect,
                        steps_to_90_percent=20 + child,
                    )
                    second = CapabilityMetric(
                        acquisition_auc=0.60 + effect,
                        acquisition_endpoint=0.70 + effect,
                        acquisition_peak_to_final_retention=-0.03 + effect,
                        frozen_generalization_score=0.65 + effect,
                        frozen_generalization_gap=-0.05,
                        recovery_auc=0.62 + effect,
                        recovery_endpoint=0.72 + effect,
                        steps_to_90_percent=30 + child,
                    )
                    capabilities = {"copy": first, "sequence": second}
                    resource_value: float | None = 100.0 + 10.0 * condition_effect
                    identity_key = (donor, child, condition, controller)
                    if identity_key == null_resource_at:
                        resource_value = None
                    arena_label = f"arena-{donor}-{child}"
                    if identity_key == arena_mismatch_at:
                        arena_label += "-mismatch"
                    config_label = (
                        "config-mismatch" if identity_key == config_mismatch_at else "config"
                    )
                    frozen_label = f"frozen-{donor}-{child}-{controller}"
                    if identity_key == preintervention_mismatch_at:
                        frozen_label += "-mismatch"
                    frozen_digest = _digest(frozen_label)
                    artifact = DiscoveryRunArtifact(
                        identity=RunIdentity(donor, child, condition, controller),
                        technical_status="PASS",
                        config_sha256=_digest(config_label),
                        source_sha256=_digest("source"),
                        upstream_sha256={"donor": _digest(f"donor-{donor}")},
                        arena_sha256={"discovery": _digest(arena_label)},
                        frozen_state_sha256_before=frozen_digest,
                        frozen_state_sha256_after=frozen_digest,
                        metrics=RunMetrics(
                            macro_acquisition_auc=(first.acquisition_auc + second.acquisition_auc)
                            / 2.0,
                            macro_frozen_generalization_score=(
                                first.frozen_generalization_score
                                + second.frozen_generalization_score
                            )
                            / 2.0,
                            macro_recovery_auc=(first.recovery_auc + second.recovery_auc) / 2.0,
                            macro_acquisition_peak_to_final_retention=(
                                first.acquisition_peak_to_final_retention
                                + second.acquisition_peak_to_final_retention
                            )
                            / 2.0,
                            macro_frozen_generalization_gap=(
                                first.frozen_generalization_gap + second.frozen_generalization_gap
                            )
                            / 2.0,
                            maximum_damage=0.12 - 0.01 * condition_effect,
                            capabilities=capabilities,
                        ),
                        resources={
                            "training_macs": resource_value,
                            "peak_vram_bytes": 4096,
                            "chain_head": _digest(identity_key.__repr__()),
                        },
                        actions=[],
                        runtime={"device": "cpu"},
                    )
                    path = root / f"{artifact.identity.run_id}.json"
                    artifact.write(path)
                    paths.append(path)
    return tuple(paths)


def _contrast(
    payload: dict[str, Any],
    *,
    family: str,
    left_condition: str,
    left_controller: str,
    right_condition: str,
    right_controller: str,
) -> dict[str, Any]:
    for raw in payload["paired_contrasts"]:
        item = cast(dict[str, Any], raw)
        if (
            item["family"] == family
            and item["left"] == {"condition": left_condition, "controller": left_controller}
            and item["right"] == {"condition": right_condition, "controller": right_controller}
        ):
            return item
    raise AssertionError("contrast not found")


def test_balanced_analysis_is_donor_level_hierarchical_and_deterministic(
    tmp_path: Path,
) -> None:
    root = tmp_path / "runs"
    _write_grid(root)

    first = analyze_discovery_root(root, bootstrap_seed=77, bootstrap_replicates=200)
    second = analyze_discovery_root(root, bootstrap_seed=77, bootstrap_replicates=200)

    assert first == second
    design = cast(dict[str, Any], first["design"])
    assert design["status"] == "BALANCED_OBSERVED_SUBSET"
    assert design["scope"] == "OBSERVED_SUBSET_ONLY"
    assert design["completeness_established"] is False
    assert design["statistical_unit"] == "DONOR"
    assert design["observed_runs"] == design["expected_runs"] == 48
    bootstrap = cast(dict[str, Any], first["bootstrap"])
    assert bootstrap["method"] == "PAIRED_HIERARCHICAL_DONOR_THEN_CHILD_SEED"
    assert first["retrospective"] is True
    assert first["confirmatory_claims_allowed"] is False
    assert first["campaign_claims_allowed"] is False
    assert first["analysis_status"] == "CAPABILITY_PILOT_SUBSET_ANALYSIS"
    assert "DESIGN_COMPLETENESS_NOT_ESTABLISHED" in first["flags"]
    provenance = cast(dict[str, Any], first["provenance"])
    arenas = provenance["arena_sha256_by_donor_child"]
    assert arenas["d9001-s1"] != arenas["d9001-s2"]
    donor_states = provenance[
        "preintervention_state_sha256_by_donor_child_controller"
    ]
    assert len(donor_states) == 24
    assert donor_states["d9001-s1-cCQL"] != donor_states["d9001-s2-cCQL"]

    contrast = _contrast(
        cast(dict[str, Any], first),
        family="CONDITION_WITHIN_CONTROLLER",
        left_condition="A",
        left_controller="CQL",
        right_condition="B",
        right_controller="CQL",
    )
    recovery = contrast["metrics"]["recovery_auc"]
    assert recovery["n_donors"] == 6
    assert recovery["status"] == "ESTIMATED"
    assert recovery["mean_difference"] == pytest.approx(0.10)
    assert recovery["ci95_low"] == pytest.approx(0.10)
    assert recovery["ci95_high"] == pytest.approx(0.10)
    assert recovery["null_imputed"] is False


def test_null_resource_propagates_to_donor_and_is_never_imputed(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write_grid(
        root,
        controllers=("CQL",),
        null_resource_at=(9001, 1, "A", "CQL"),
    )

    payload = cast(
        dict[str, Any],
        analyze_discovery_root(root, bootstrap_seed=78, bootstrap_replicates=200),
    )
    contrast = _contrast(
        payload,
        family="CONDITION_WITHIN_CONTROLLER",
        left_condition="A",
        left_controller="CQL",
        right_condition="B",
        right_controller="CQL",
    )
    resource = contrast["metrics"]["resource.training_macs"]
    outcome = contrast["metrics"]["recovery_auc"]

    assert resource["n_donors"] == 5
    assert resource["status"] == "UNDERPOWERED"
    assert resource["donor_effects"]["9001"] is None
    assert resource["excluded_null_donors"] == [9001]
    assert resource["null_imputed"] is False
    assert outcome["n_donors"] == 6
    assert outcome["status"] == "ESTIMATED"
    assert "UNDERPOWERED_CONTRAST_PRESENT" in payload["flags"]


def test_every_metric_is_underpowered_below_six_donors(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write_grid(
        root,
        donors=(9001, 9002, 9003, 9004, 9005),
        child_seeds=(1,),
        controllers=("CQL",),
    )
    payload = cast(
        dict[str, Any],
        analyze_discovery_root(root, bootstrap_seed=79, bootstrap_replicates=100),
    )
    contrast = _contrast(
        payload,
        family="CONDITION_WITHIN_CONTROLLER",
        left_condition="A",
        left_controller="CQL",
        right_condition="B",
        right_controller="CQL",
    )
    assert contrast["metrics"]["recovery_endpoint"]["n_donors"] == 5
    assert contrast["metrics"]["recovery_endpoint"]["status"] == "UNDERPOWERED"


def test_unbalanced_grid_fails_instead_of_dropping_a_run(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    paths = _write_grid(root, controllers=("CQL",))
    paths[-1].unlink()

    with pytest.raises(AnalysisError, match="unbalanced"):
        analyze_discovery_root(root, bootstrap_replicates=100)


def test_expected_manifest_is_exact_and_never_inferred_from_subset(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    donors = (9001, 9002, 9003, 9004, 9005, 9006)
    children = (1, 2)
    conditions = ("A", "B")
    controllers = ("CQL",)
    _write_grid(
        root,
        donors=donors,
        child_seeds=children,
        conditions=conditions,
        controllers=controllers,
    )
    manifest = ExpectedDesignManifest(
        donors=donors,
        child_seeds=children,
        conditions=conditions,
        controllers=controllers,
        config_sha256=_digest("config"),
        source_sha256=_digest("source"),
    )
    payload = analyze_discovery_root(
        root,
        bootstrap_replicates=100,
        expected_manifest=manifest,
    )
    assert payload["analysis_status"] == "EXPECTED_DESIGN_VALIDATED_PILOT_ANALYSIS"
    assert payload["design"]["status"] == "MATCHED_EXPECTED_MANIFEST"
    assert payload["design"]["completeness_established"] is True

    incomplete = ExpectedDesignManifest(
        donors=(*donors, 9007),
        child_seeds=children,
        conditions=conditions,
        controllers=controllers,
    )
    with pytest.raises(AnalysisError, match="unbalanced"):
        analyze_discovery_root(
            root,
            bootstrap_replicates=100,
            expected_manifest=incomplete,
        )


def test_expected_manifest_roundtrip_and_cli_integration(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    donors = (9001, 9002, 9003, 9004, 9005, 9006)
    children = (1, 2)
    conditions = ("A", "B")
    controllers = ("CQL",)
    _write_grid(
        root,
        donors=donors,
        child_seeds=children,
        conditions=conditions,
        controllers=controllers,
    )
    expected = ExpectedDesignManifest(
        donors=donors,
        child_seeds=children,
        conditions=conditions,
        controllers=controllers,
        config_sha256=_digest("config"),
        source_sha256=_digest("source"),
    )
    manifest_path = tmp_path / "expected.json"
    manifest_path.write_text(json.dumps(expected.to_dict()), encoding="utf-8")
    assert load_expected_design_manifest(manifest_path) == expected

    output = tmp_path / "analysis.json"
    assert main(
        [
            "analyze-discovery",
            "--artifacts-root",
            str(root),
            "--output",
            str(output),
            "--bootstrap-replicates",
            "100",
            "--expected-manifest",
            str(manifest_path),
        ]
    ) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["design"]["completeness_established"] is True


def test_arena_must_be_paired_only_within_donor_child_block(tmp_path: Path) -> None:
    valid_root = tmp_path / "valid"
    _write_grid(valid_root, controllers=("CQL",))
    payload = cast(
        dict[str, Any],
        analyze_discovery_root(valid_root, bootstrap_replicates=100),
    )
    arenas = payload["provenance"]["arena_sha256_by_donor_child"]
    assert arenas["d9001-s1"] != arenas["d9001-s2"]

    invalid_root = tmp_path / "invalid"
    _write_grid(
        invalid_root,
        controllers=("CQL",),
        arena_mismatch_at=(9001, 1, "A", "CQL"),
    )
    with pytest.raises(AnalysisError, match="condition/controller"):
        analyze_discovery_root(invalid_root, bootstrap_replicates=100)


def test_config_snapshot_must_be_global(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write_grid(
        root,
        controllers=("CQL",),
        config_mismatch_at=(9001, 1, "A", "CQL"),
    )

    with pytest.raises(AnalysisError, match="config snapshot"):
        analyze_discovery_root(root, bootstrap_replicates=100)


def test_preintervention_donor_state_must_match_across_recovery_conditions(
    tmp_path: Path,
) -> None:
    root = tmp_path / "runs"
    _write_grid(
        root,
        controllers=("CQL",),
        preintervention_mismatch_at=(9001, 1, "A", "CQL"),
    )

    with pytest.raises(AnalysisError, match="pre-intervention donor state differs"):
        analyze_discovery_root(root, bootstrap_replicates=100)


def test_cli_analysis_writes_an_atomic_hashed_json(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _write_grid(root, child_seeds=(1,), controllers=("CQL",))
    output = tmp_path / "analysis" / "summary.json"

    assert (
        main(
            [
                "analyze-discovery",
                "--artifacts-root",
                str(root),
                "--output",
                str(output),
                "--bootstrap-seed",
                "81",
                "--bootstrap-replicates",
                "100",
            ]
        )
        == 0
    )
    payload = cast(dict[str, Any], json.loads(output.read_text(encoding="utf-8")))
    stored = payload.pop("analysis_payload_sha256")
    assert stored == json_sha256(payload)
    assert not list(output.parent.glob(f".{output.name}.*.tmp"))


def test_audit_upstream_cli_verifies_payloads_and_external_boundary(
    tmp_path: Path,
) -> None:
    output = tmp_path / "upstream-audit.json"

    assert (
        main(
            [
                "audit-upstream",
                "--manifest",
                str(UPSTREAM_MANIFEST),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    payload = cast(dict[str, Any], json.loads(output.read_text(encoding="utf-8")))
    assert payload["status"] == "PASS"
    assert len(payload["checkpoints"]) == 8
    assert all(item["sensor_tensor_count"] == 33 for item in payload["checkpoints"])
    assert payload["baseline"]["execution_boundary"] == "EXTERNAL_PROCESS"
    assert payload["baseline"]["bridge_equivalent"] is False
    stored = payload.pop("audit_payload_sha256")
    assert stored == json_sha256(payload)


def test_atomic_writer_validates_before_replacing_existing_output(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    output.write_text("previous", encoding="utf-8")

    with pytest.raises(ValueError):
        write_json_atomic(output, {"invalid": float("nan")})

    assert output.read_text(encoding="utf-8") == "previous"


def test_atomic_writer_refuses_valid_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    write_json_atomic(output, {"first": 1})
    with pytest.raises(FileExistsError):
        write_json_atomic(output, {"second": 2})
    assert json.loads(output.read_text(encoding="utf-8")) == {"first": 1}


def test_capability_pilot_cli_requires_acknowledgement_and_writes_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neurodev_phase5sol1 import cli

    recorded: dict[str, object] = {}

    def fake_write(output_root: Path, **kwargs: object) -> tuple[Path, str]:
        recorded.update(kwargs)
        output = output_root / "pilot.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("{}\n", encoding="utf-8")
        return output, _digest("pilot")

    monkeypatch.setattr(cli, "write_capability_pilot", fake_write)
    assert (
        cli.main(
            [
                "run-capability-pilot",
                "--seed",
                "59101",
                "--controller",
                "LIFECYCLE_CQL",
                "--recovery",
                "FULL_INHERITED",
                "--device",
                "cpu",
                "--output-root",
                str(tmp_path),
                "--acknowledge",
                "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY",
            ]
        )
        == 0
    )
    assert recorded["seed"] == 59101
    assert recorded["controller_condition"].value == "LIFECYCLE_CQL"  # type: ignore[union-attr]
    assert recorded["recovery_condition"].value == "FULL_INHERITED"  # type: ignore[union-attr]
