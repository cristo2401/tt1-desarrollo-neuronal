"""Command line entry points for Phase 5-SOL.1 pilots and evidence."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from neurodev_phase5sol1.analysis import (
    analyze_discovery_root,
    load_expected_design_manifest,
    write_json_atomic,
)
from neurodev_phase5sol1.artifacts import JsonValue, file_sha256, json_sha256
from neurodev_phase5sol1.historical_evidence import audit_historical_sources
from neurodev_phase5sol1.inheritance import (
    component_sha256,
    read_p589_sensor_package,
)
from neurodev_phase5sol1.memory_analysis import analyze_memory_pilots
from neurodev_phase5sol1.memory_pilot import MemoryCondition, write_memory_pilot
from neurodev_phase5sol1.provenance import load_upstream_manifest
from neurodev_phase5sol1.runners import (
    ControllerCondition,
    RecoveryCondition,
    write_capability_pilot,
)
from neurodev_phase5sol1.snapshot import (
    load_project_snapshot,
    verify_project_snapshot,
    write_project_snapshot,
)

UPSTREAM_AUDIT_SCHEMA = "phase5-sol1-upstream-audit-v1"


def audit_upstream(
    manifest_path: Path,
    *,
    repository_root: Path | None = None,
) -> dict[str, JsonValue]:
    """Verify manifest, all eight files, and every permitted sensor payload."""

    manifest = load_upstream_manifest(
        manifest_path, repository_root=repository_root
    )
    checkpoints: list[JsonValue] = []
    for donor_id in sorted(manifest.checkpoints):
        historical = read_p589_sensor_package(
            manifest_path,
            donor_id,
            repository_root=manifest.repository_root,
        )
        checkpoints.append(
            {
                "donor_id": donor_id,
                "path": str(historical.checkpoint_file.path),
                "file_sha256": historical.checkpoint_file.actual_sha256,
                "schema": historical.checkpoint_schema,
                "condition": historical.condition,
                "family_names": cast(list[JsonValue], list(historical.family_names)),
                "sensor_tensor_count": len(historical.snapshot.tensors),
                "sensor_component_sha256": component_sha256(historical.snapshot),
                "loaded_components": ["SENSOR_PACKAGE"],
            }
        )
    payload: dict[str, JsonValue] = {
        "schema_version": UPSTREAM_AUDIT_SCHEMA,
        "phase": "5-SOL.1",
        "status": "PASS",
        "evidence_status": "RETROSPECTIVE_CONTAMINATED_DISCOVERY",
        "retrospective": True,
        "confirmatory_claims_allowed": False,
        "manifest": {
            "path": str(manifest.source_path),
            "file_sha256": file_sha256(manifest.source_path),
            "canonical_payload_sha256": manifest.manifest_sha256,
            "repository_root": str(manifest.repository_root),
        },
        "checkpoint_contract": {
            "schema": manifest.checkpoint_schema,
            "condition": manifest.condition,
            "allowed_state_prefixes": cast(
                list[JsonValue], list(manifest.allowed_state_prefixes)
            ),
            "family_count": len(manifest.families),
            "families": [
                {
                    "name": family.name,
                    "input_features": family.input_features,
                    "outputs": family.outputs,
                    "domain": family.domain,
                    "input_shape": list(family.input_shape),
                }
                for family in manifest.families
            ],
            "sensor_tensor_count": len(manifest.sensor_tensors),
            "exclusive_import_component": "SENSOR_PACKAGE",
        },
        "baseline": {
            "name": manifest.baseline.name,
            "execution_boundary": manifest.baseline.execution_boundary,
            "bridge_equivalent": manifest.baseline.bridge_equivalent,
            "permitted_bridge_component": manifest.baseline.permitted_bridge_component,
        },
        "checkpoints": checkpoints,
        "flags": [
            "RETROSPECTIVE_CONTAMINATED_DISCOVERY",
            "NOT_CONFIRMATORY",
            "P589_ORIGINAL_IS_EXTERNAL_PROCESS_BASELINE",
            "SENSOR_BRIDGE_IS_NOT_ORGANISM_EQUIVALENCE",
        ],
    }
    payload["audit_payload_sha256"] = json_sha256(payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neurodev-phase5sol1",
        description="Phase 5-SOL.1 capability pilots, evidence analysis and provenance audit",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser(
        "analyze-discovery",
        help="analyze a balanced directory of strict discovery run artifacts",
    )
    analyze.add_argument("--artifacts-root", required=True, type=Path)
    analyze.add_argument("--output", required=True, type=Path)
    analyze.add_argument("--bootstrap-seed", type=int, default=50_901)
    analyze.add_argument("--bootstrap-replicates", type=int, default=10_000)
    analyze.add_argument(
        "--expected-manifest",
        type=Path,
        help="exact frozen donor/seed/condition/controller grid",
    )

    upstream = commands.add_parser(
        "audit-upstream",
        help="verify the pinned Phase 5.89 manifest and all donor payloads",
    )
    upstream.add_argument("--manifest", required=True, type=Path)
    upstream.add_argument("--repository-root", type=Path)
    upstream.add_argument("--output", required=True, type=Path)

    historical = commands.add_parser(
        "audit-historical",
        help="verify the structured Phase 5/5.85/5.86/5.89/SOL comparator catalog",
    )
    historical.add_argument("--workspace-root", type=Path)
    historical.add_argument("--output", required=True, type=Path)

    pilot = commands.add_parser(
        "run-capability-pilot",
        help="run one canonical retrospective three-pass capability pilot",
    )
    pilot.add_argument("--seed", required=True, type=int)
    pilot.add_argument(
        "--controller",
        required=True,
        choices=[condition.value for condition in ControllerCondition],
    )
    pilot.add_argument(
        "--recovery",
        required=True,
        choices=[condition.value for condition in RecoveryCondition],
    )
    pilot.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    pilot.add_argument("--output-root", required=True, type=Path)
    pilot.add_argument(
        "--acknowledge",
        required=True,
        choices=("RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY",),
        help="explicitly acknowledge that this pilot cannot support confirmatory claims",
    )

    memory = commands.add_parser(
        "run-memory-pilot",
        help="run one canonical cross-fragment memory pilot",
    )
    memory.add_argument("--seed", required=True, type=int)
    memory.add_argument(
        "--condition",
        required=True,
        choices=[condition.value for condition in MemoryCondition],
    )
    memory.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    memory.add_argument("--output-root", required=True, type=Path)
    memory.add_argument(
        "--acknowledge",
        required=True,
        choices=("RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY",),
    )

    memory_analysis = commands.add_parser(
        "analyze-memory-pilots",
        help="analyze a complete seed-paired memory pilot grid",
    )
    memory_analysis.add_argument("--artifacts-root", required=True, type=Path)
    memory_analysis.add_argument("--output", required=True, type=Path)
    memory_analysis.add_argument("--bootstrap-seed", type=int, default=5_912_031)
    memory_analysis.add_argument("--bootstrap-replicates", type=int, default=10_000)
    memory_analysis.add_argument(
        "--expected-seeds",
        type=int,
        nargs="+",
        help="locked, sorted seed manifest; omission leaves completeness unestablished",
    )

    freeze = commands.add_parser(
        "freeze-project",
        help="atomically freeze code, tests, configs, scripts and scientific protocol",
    )
    freeze.add_argument("--project-root", required=True, type=Path)
    freeze.add_argument("--output", required=True, type=Path)

    verify = commands.add_parser(
        "verify-project",
        help="verify the current project surface against a frozen snapshot",
    )
    verify.add_argument("--project-root", required=True, type=Path)
    verify.add_argument("--snapshot", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    command = cast(str, arguments.command)
    if command == "analyze-discovery":
        payload = analyze_discovery_root(
            cast(Path, arguments.artifacts_root),
            bootstrap_seed=cast(int, arguments.bootstrap_seed),
            bootstrap_replicates=cast(int, arguments.bootstrap_replicates),
            expected_manifest=(
                None
                if arguments.expected_manifest is None
                else load_expected_design_manifest(cast(Path, arguments.expected_manifest))
            ),
        )
        destination = cast(Path, arguments.output)
    elif command == "audit-upstream":
        payload = audit_upstream(
            cast(Path, arguments.manifest),
            repository_root=cast(Path | None, arguments.repository_root),
        )
        destination = cast(Path, arguments.output)
    elif command == "audit-historical":
        payload = audit_historical_sources(cast(Path | None, arguments.workspace_root))
        destination = cast(Path, arguments.output)
    elif command == "run-capability-pilot":
        del arguments.acknowledge
        destination, output_sha256 = write_capability_pilot(
            cast(Path, arguments.output_root),
            seed=cast(int, arguments.seed),
            controller_condition=ControllerCondition(cast(str, arguments.controller)),
            recovery_condition=RecoveryCondition(cast(str, arguments.recovery)),
            device=cast(str, arguments.device),
        )
        print(
            json.dumps(
                {
                    "command": command,
                    "status": "PASS",
                    "evidence_status": "RETROSPECTIVE_CONTAMINATED_DISCOVERY",
                    "output": str(destination),
                    "output_sha256": output_sha256,
                },
                sort_keys=True,
            )
        )
        return 0
    elif command == "run-memory-pilot":
        del arguments.acknowledge
        destination, output_sha256 = write_memory_pilot(
            cast(Path, arguments.output_root),
            seed=cast(int, arguments.seed),
            condition=MemoryCondition(cast(str, arguments.condition)),
            device=cast(str, arguments.device),
        )
        print(
            json.dumps(
                {
                    "command": command,
                    "status": "PASS",
                    "evidence_status": "RETROSPECTIVE_MECHANISTIC_DISCOVERY",
                    "output": str(destination),
                    "output_sha256": output_sha256,
                },
                sort_keys=True,
            )
        )
        return 0
    elif command == "analyze-memory-pilots":
        payload = analyze_memory_pilots(
            cast(Path, arguments.artifacts_root),
            bootstrap_seed=cast(int, arguments.bootstrap_seed),
            bootstrap_replicates=cast(int, arguments.bootstrap_replicates),
            expected_seeds=cast(list[int] | None, arguments.expected_seeds),
        )
        destination = cast(Path, arguments.output)
    elif command == "freeze-project":
        snapshot = write_project_snapshot(
            cast(Path, arguments.project_root),
            cast(Path, arguments.output),
        )
        print(
            json.dumps(
                {
                    "command": command,
                    "status": "PASS",
                    "output": str(cast(Path, arguments.output).resolve()),
                    "tree_sha256": snapshot.tree_sha256,
                    "file_count": len(snapshot.files),
                },
                sort_keys=True,
            )
        )
        return 0
    elif command == "verify-project":
        snapshot = load_project_snapshot(cast(Path, arguments.snapshot))
        verify_project_snapshot(cast(Path, arguments.project_root), snapshot)
        print(
            json.dumps(
                {
                    "command": command,
                    "status": "PASS",
                    "snapshot": str(cast(Path, arguments.snapshot).resolve()),
                    "tree_sha256": snapshot.tree_sha256,
                    "file_count": len(snapshot.files),
                },
                sort_keys=True,
            )
        )
        return 0
    else:
        raise AssertionError(f"unhandled command {command}")
    output_sha256 = write_json_atomic(destination, payload)
    print(
        json.dumps(
            {
                "command": command,
                "status": "PASS",
                "output": str(destination.resolve()),
                "output_sha256": output_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
