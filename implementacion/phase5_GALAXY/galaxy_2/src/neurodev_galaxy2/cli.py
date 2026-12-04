"""Command line entrypoints for auditable GALAXY.2 operations."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

from .analysis import analyze_search_root
from .arena import Mechanism
from .atlas import AtlasStore
from .contracts import SearchMethod, SearchStratum, canonical_json
from .gate import GateInputs, evaluate_galaxy2_gate
from .protocol import (
    GateSJob,
    GateUJob,
    assert_gate_s_job,
    assert_gate_u_job,
    funnel,
    gate_s_jobs,
    gate_u_jobs,
    load_protocol,
    static_control_scope,
)
from .provenance import load_dependency_lock, verify_project_snapshot
from .r2_api import CORE_WHEEL_ACTIVE
from .runner import LineageConfig, run_search_lineage
from .update_analysis import analyze_update_search_root
from .update_certification import (
    UpdateCertificationConfig,
    certify_optimizer_update_ir,
    write_certification,
)
from .update_search import UpdateLineageConfig, run_update_search_lineage


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="neurodev-galaxy2")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dependency = subparsers.add_parser("audit-dependencies")
    dependency.add_argument(
        "--lock", type=Path, default=_project_root() / "configs/dependency_lock.json"
    )
    dependency.add_argument(
        "--galaxy1-root", type=Path, default=_project_root().parent / "galaxy_1"
    )

    isolation = subparsers.add_parser("audit-isolation")
    isolation.add_argument("--require-core-wheel", action="store_true")

    snapshot_parser = subparsers.add_parser("audit-snapshot")
    snapshot_parser.add_argument(
        "--snapshot",
        type=Path,
        default=_project_root() / "configs/project_snapshot_prerun.json",
    )

    search = subparsers.add_parser("search-lineage")
    search.add_argument("--output-root", type=Path, required=True)
    search.add_argument("--seed", type=int, default=62_020_001)
    search.add_argument(
        "--method",
        choices=[item.value for item in SearchMethod],
        default=SearchMethod.UNIFORM_RANDOM_P0.value,
    )
    search.add_argument(
        "--mechanism", choices=[item.value for item in Mechanism], default=Mechanism.SET_COPY.value
    )
    search.add_argument(
        "--stratum",
        choices=[item.value for item in SearchStratum],
        default=SearchStratum.STATELESS.value,
    )
    search.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    search.add_argument("--canonical", action="store_true")
    search.add_argument(
        "--lock", type=Path, default=_project_root() / "configs/dependency_lock.json"
    )
    search.add_argument("--dependency-lock-sha256")
    search.add_argument(
        "--campaign-config",
        type=Path,
        default=_project_root() / "configs/gate_s_discovery.json",
    )

    update = subparsers.add_parser("certify-update-ir")
    update.add_argument("--output", type=Path, required=True)
    update.add_argument("--canonical", action="store_true")
    update.add_argument("--skip-cuda", action="store_true")

    update_search = subparsers.add_parser("search-update-lineage")
    update_search.add_argument("--output-root", type=Path, required=True)
    update_search.add_argument("--certification-sha256", required=True)
    update_search.add_argument("--seed", type=int, default=62_021_001)
    update_search.add_argument(
        "--method",
        choices=[item.value for item in SearchMethod],
        default=SearchMethod.UNIFORM_RANDOM_P0.value,
    )
    update_search.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    update_search.add_argument("--canonical", action="store_true")
    update_search.add_argument(
        "--campaign-config",
        type=Path,
        default=_project_root() / "configs/gate_u_discovery.json",
    )

    manifest_s = subparsers.add_parser("manifest-gate-s")
    manifest_s.add_argument(
        "--campaign-config",
        type=Path,
        default=_project_root() / "configs/gate_s_discovery.json",
    )
    manifest_s.add_argument("--stage", choices=("interim", "full"), default="full")

    manifest_u = subparsers.add_parser("manifest-gate-u")
    manifest_u.add_argument(
        "--campaign-config",
        type=Path,
        default=_project_root() / "configs/gate_u_discovery.json",
    )

    analysis = subparsers.add_parser("analyze-search")
    analysis.add_argument("--root", type=Path, required=True)
    analysis.add_argument("--output", type=Path, required=True)
    analysis.add_argument("--bootstrap-replicates", type=int, default=10_000)
    analysis.add_argument("--bootstrap-seed", type=int, default=62_020_731)
    analysis.add_argument(
        "--campaign-config",
        type=Path,
        default=_project_root() / "configs/gate_s_discovery.json",
    )

    update_analysis = subparsers.add_parser("analyze-update-search")
    update_analysis.add_argument("--root", type=Path, required=True)
    update_analysis.add_argument("--output", type=Path, required=True)
    update_analysis.add_argument("--bootstrap-replicates", type=int, default=10_000)
    update_analysis.add_argument("--bootstrap-seed", type=int, default=62_021_731)
    update_analysis.add_argument(
        "--campaign-config",
        type=Path,
        default=_project_root() / "configs/gate_u_discovery.json",
    )

    atlas = subparsers.add_parser("audit-atlas")
    atlas.add_argument("--root", type=Path, required=True)
    atlas.add_argument("--dependency-lock-sha256", required=True)

    gate = subparsers.add_parser("evaluate-gate")
    gate.add_argument("--output", type=Path, required=True)
    gate.add_argument("--gate-s-analysis", type=Path)
    gate.add_argument("--update-ir-certification", type=Path)
    gate.add_argument("--gate-u-analysis", type=Path)
    gate.add_argument("--gate-s-external", type=Path)
    gate.add_argument("--gate-u-external", type=Path)
    gate.add_argument("--factorial-external", type=Path)

    arguments = parser.parse_args(argv)
    if arguments.command == "audit-dependencies":
        lock = load_dependency_lock(arguments.lock, arguments.galaxy1_root)
        print(
            canonical_json(
                {"dependency_lock": lock.to_dict(), "dependency_lock_sha256": lock.sha256}
            )
        )
    elif arguments.command == "audit-isolation":
        prohibited_prefixes = (
            "neurodev_galaxy1.templates",
            "neurodev_galaxy1.benchmark",
            "neurodev_galaxy1.grammar",
            "neurodev_galaxy1.runner",
            "galaxy_1_sealed",
        )
        prohibited = sorted(name for name in sys.modules if name.startswith(prohibited_prefixes))
        if arguments.require_core_wheel and not CORE_WHEEL_ACTIVE:
            raise RuntimeError("isolated search requires the core-only R2 wheel")
        if prohibited:
            raise RuntimeError(f"prohibited modules are loaded: {prohibited}")
        print(canonical_json({"core_wheel_active": CORE_WHEEL_ACTIVE, "prohibited_modules": []}))
    elif arguments.command == "audit-snapshot":
        print(canonical_json(verify_project_snapshot(arguments.snapshot, _project_root())))
    elif arguments.command == "search-lineage":
        dependency_lock_sha256 = arguments.dependency_lock_sha256
        if dependency_lock_sha256 is None:
            lock = load_dependency_lock(arguments.lock, _project_root().parent / "galaxy_1")
            dependency_lock_sha256 = lock.sha256
        else:
            _validate_sha256(dependency_lock_sha256, "dependency lock")
        if arguments.canonical:
            _require_ack("GALAXY2_ACKNOWLEDGE", "RETROSPECTIVE_NON_CONFIRMATORY_SEARCH")
            raise ValueError(
                "R1.1/R1.2 execution was retired after the causal-control audit. "
                "Use neurodev_galaxy2.revision13 with a newly frozen R1.3 protocol; "
                "historical artifacts remain readable but must not be continued."
            )
            protocol, campaign_sha256 = load_protocol(
                arguments.campaign_config,
                schema="phase5-galaxy2-gate-s-config-v2",
            )
            job = GateSJob(
                arguments.seed,
                SearchMethod(arguments.method),
                Mechanism(arguments.mechanism),
                SearchStratum(arguments.stratum),
            )
            assert_gate_s_job(protocol, job)
            lineage_config = LineageConfig.from_funnel(
                seed=job.seed,
                method=job.method,
                mechanism=job.mechanism,
                stratum=job.stratum,
                funnel=funnel(protocol),
                static_control_scope=static_control_scope(protocol),
            )
        else:
            campaign_sha256 = None
            lineage_config = LineageConfig.smoke(
                seed=arguments.seed,
                method=SearchMethod(arguments.method),
                mechanism=Mechanism(arguments.mechanism),
                stratum=SearchStratum(arguments.stratum),
            )
        result = run_search_lineage(
            lineage_config,
            arguments.output_root,
            dependency_lock_sha256=dependency_lock_sha256,
            device=torch.device(arguments.device),
            campaign_config_sha256=campaign_sha256,
        )
        print(canonical_json(result))
    elif arguments.command == "certify-update-ir":
        if arguments.canonical:
            _require_ack("GALAXY2_ACKNOWLEDGE", "TECHNICAL_UPDATE_IR_CERTIFICATION")
            update_config = UpdateCertificationConfig()
        else:
            update_config = UpdateCertificationConfig.smoke()
        result = certify_optimizer_update_ir(
            update_config,
            run_cuda=not arguments.skip_cuda and torch.cuda.is_available(),
        )
        write_certification(arguments.output, result)
        print(canonical_json(result))
    elif arguments.command == "search-update-lineage":
        if arguments.canonical:
            _require_ack("GALAXY2_ACKNOWLEDGE", "RETROSPECTIVE_NON_CONFIRMATORY_UPDATE_SEARCH")
            protocol, campaign_sha256 = load_protocol(
                arguments.campaign_config,
                schema="phase5-galaxy2-gate-u-config-v2",
            )
            update_job = GateUJob(arguments.seed, SearchMethod(arguments.method))
            assert_gate_u_job(protocol, update_job)
            update_lineage_config = UpdateLineageConfig.from_funnel(
                seed=update_job.seed,
                method=update_job.method,
                funnel=funnel(protocol),
            )
        else:
            campaign_sha256 = None
            update_lineage_config = UpdateLineageConfig.smoke(
                arguments.seed,
                SearchMethod(arguments.method),
            )
        result = run_update_search_lineage(
            update_lineage_config,
            arguments.output_root,
            update_certification_sha256=arguments.certification_sha256,
            device=torch.device(arguments.device),
            campaign_config_sha256=campaign_sha256,
        )
        print(canonical_json(result))
    elif arguments.command == "manifest-gate-s":
        protocol, campaign_sha256 = load_protocol(
            arguments.campaign_config,
            schema="phase5-galaxy2-gate-s-config-v2",
        )
        print(
            canonical_json(
                {
                    "campaign_config_sha256": campaign_sha256,
                    "stage": arguments.stage,
                    "jobs": [
                        item.to_dict() for item in gate_s_jobs(protocol, stage=arguments.stage)
                    ],
                }
            )
        )
    elif arguments.command == "manifest-gate-u":
        protocol, campaign_sha256 = load_protocol(
            arguments.campaign_config,
            schema="phase5-galaxy2-gate-u-config-v2",
        )
        print(
            canonical_json(
                {
                    "campaign_config_sha256": campaign_sha256,
                    "jobs": [item.to_dict() for item in gate_u_jobs(protocol)],
                }
            )
        )
    elif arguments.command == "analyze-search":
        result = analyze_search_root(
            arguments.root,
            output_path=arguments.output,
            bootstrap_replicates=arguments.bootstrap_replicates,
            bootstrap_seed=arguments.bootstrap_seed,
            campaign_config_path=arguments.campaign_config,
        )
        print(canonical_json(result))
    elif arguments.command == "analyze-update-search":
        result = analyze_update_search_root(
            arguments.root,
            output_path=arguments.output,
            bootstrap_replicates=arguments.bootstrap_replicates,
            bootstrap_seed=arguments.bootstrap_seed,
            campaign_config_path=arguments.campaign_config,
        )
        print(canonical_json(result))
    elif arguments.command == "audit-atlas":
        snapshot = AtlasStore(arguments.root).snapshot(
            dependency_lock_sha256=arguments.dependency_lock_sha256
        )
        print(canonical_json(snapshot))
    elif arguments.command == "evaluate-gate":
        result = evaluate_galaxy2_gate(
            GateInputs(
                gate_s_analysis=arguments.gate_s_analysis,
                update_ir_certification=arguments.update_ir_certification,
                gate_u_analysis=arguments.gate_u_analysis,
                gate_s_external=arguments.gate_s_external,
                gate_u_external=arguments.gate_u_external,
                factorial_external=arguments.factorial_external,
            ),
            output_path=arguments.output,
        )
        print(canonical_json(result))
    else:  # pragma: no cover - argparse exhaustiveness
        raise AssertionError(arguments.command)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _require_ack(name: str, expected: str) -> None:
    if os.environ.get(name) != expected:
        raise RuntimeError(f"set {name}={expected} to run this locked operation")


def _validate_sha256(value: str, label: str) -> None:
    if len(value) != 64:
        raise ValueError(f"{label} SHA-256 must contain 64 hexadecimal characters")
    try:
        int(value, 16)
    except ValueError as error:
        raise ValueError(f"{label} SHA-256 is not hexadecimal") from error


if __name__ == "__main__":
    main()
