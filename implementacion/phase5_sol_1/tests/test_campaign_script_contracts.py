from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

PHASE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PHASE_ROOT / "scripts"

CAMPAIGN_CONTRACTS = {
    "run_capability_pilots.sh": {
        "root_guard": 'if [[ -e "${campaign_root}" ]]',
        "mkdir": 'mkdir -p "${run_root}"',
        "config_copy": 'cp -- "${manifest}" "${campaign_root}/locked_manifest.json"',
        "snapshot_copy": (
            'cp -- "${snapshot}" "${campaign_root}/project_snapshot_prerun_v2.json"'
        ),
        "worker_registry": "running_pids=()",
        "final_snapshot": (
            '--snapshot "${campaign_root}/project_snapshot_prerun_v2.json"'
        ),
        "worker_cap": "maximum_workers > 12",
    },
    "run_evolution_pilots.sh": {
        "root_guard": 'if [[ -e "${campaign_root}" ]]',
        "mkdir": 'mkdir -p "${run_root}"',
        "config_copy": 'cp -- "${manifest}" "${campaign_root}/locked_manifest.json"',
        "snapshot_copy": (
            'cp -- "${snapshot}" "${campaign_root}/project_snapshot_prerun_v2.json"'
        ),
        "worker_registry": "running_pids=()",
        "final_snapshot": (
            '--snapshot "${campaign_root}/project_snapshot_prerun_v2.json"'
        ),
        "worker_cap": "maximum_workers > 12",
    },
    "run_memory_pilots.sh": {
        "root_guard": 'if [[ -e "${campaign_root}" ]]',
        "mkdir": 'mkdir -p "${output_root}"',
        "config_copy": (
            'cp -- "${locked_config}" "${campaign_root}/locked_manifest.json"'
        ),
        "snapshot_copy": (
            'cp -- "${snapshot_path}" "${campaign_root}/project_snapshot_prerun.json"'
        ),
        "worker_registry": "running_pids=()",
        "final_snapshot": '--snapshot "${campaign_root}/project_snapshot_prerun.json"',
        "worker_cap": "maximum_workers > 12",
    },
    "run_resource_capability_pilots.sh": {
        "root_guard": 'if [[ -e "${output_root}" ]]',
        "mkdir": 'mkdir -p "${output_root}"',
        "config_copy": 'cp -- "${locked_config}" "${output_root}/locked_config.json"',
        "snapshot_copy": (
            'cp -- "${snapshot}" "${output_root}/project_snapshot_prerun_v1.json"'
        ),
        "worker_registry": "running_pids=()",
        "final_snapshot": '--snapshot "${output_root}/project_snapshot_prerun_v1.json"',
        "worker_cap": "maximum_workers > 6",
    },
    "run_ecology_lifetimes.sh": {
        "root_guard": 'if [[ -e "${campaign_root}" ]]',
        "mkdir": 'mkdir -p "${output_root}"',
        "config_copy": 'cp -- "${locked_config}" "${campaign_root}/locked_config.json"',
        "snapshot_copy": (
            'cp -- "${snapshot}" "${campaign_root}/project_snapshot_prerun_v2.json"'
        ),
        "worker_registry": "running_pids=()",
        "final_snapshot": (
            '--snapshot "${campaign_root}/project_snapshot_prerun_v2.json"'
        ),
        "worker_cap": "maximum_workers > 6",
    },
    "run_rl_ecology_pilots.sh": {
        "root_guard": 'if [[ -e "$OUTPUT_ROOT" ]]',
        "mkdir": 'mkdir -p "$RUN_DIRECTORY"',
        "config_copy": 'cp -- "$CONFIG_PATH" "$OUTPUT_ROOT/locked_config.json"',
        "snapshot_copy": (
            'cp -- "$SNAPSHOT_PATH" "$OUTPUT_ROOT/project_snapshot_prerun_v2.json"'
        ),
        "worker_registry": "running_pids=()",
        "final_snapshot": '--snapshot "$OUTPUT_ROOT/project_snapshot_prerun_v2.json"',
        "worker_cap": "GPU_WORKERS > 8",
    },
}

ACK_ENVIRONMENTS = {
    "run_capability_pilots.sh": "PHASE5SOL1_ACKNOWLEDGE",
    "run_evolution_pilots.sh": "PHASE5SOL1_EVOLUTION_ACKNOWLEDGE",
    "run_memory_pilots.sh": "PHASE5SOL1_ACKNOWLEDGE",
    "run_resource_capability_pilots.sh": "PHASE5SOL1_ACKNOWLEDGE",
    "run_ecology_lifetimes.sh": "PHASE5SOL1_ACKNOWLEDGE",
    "run_rl_ecology_pilots.sh": "RL_ECOLOGY_ACK",
}


def _source(name: str) -> str:
    return (SCRIPTS_ROOT / name).read_text(encoding="utf-8")


def test_every_shell_script_parses_and_avoids_unsupported_mamba_flag() -> None:
    scripts = tuple(sorted(SCRIPTS_ROOT.glob("*.sh")))
    assert scripts
    for script in scripts:
        subprocess.run(["bash", "-n", str(script)], check=True)
        assert "--no-capture-output" not in script.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", sorted(CAMPAIGN_CONTRACTS))
def test_campaign_root_and_preserved_provenance_precede_workers(name: str) -> None:
    source = _source(name)
    contract = CAMPAIGN_CONTRACTS[name]
    root_guard = source.index(contract["root_guard"])
    mkdir = source.index(contract["mkdir"])
    config_copy = source.index(contract["config_copy"])
    snapshot_copy = source.index(contract["snapshot_copy"])
    worker_registry = source.index(contract["worker_registry"])

    assert root_guard < mkdir
    assert mkdir < config_copy < worker_registry
    assert mkdir < snapshot_copy < worker_registry
    assert contract["worker_cap"] in source
    assert source.rfind(contract["final_snapshot"]) > worker_registry


@pytest.mark.parametrize("name", sorted(ACK_ENVIRONMENTS))
def test_campaign_entrypoint_refuses_without_ack(name: str) -> None:
    environment = dict(os.environ)
    environment.pop("PHASE5SOL1_ACKNOWLEDGE", None)
    environment.pop("PHASE5SOL1_EVOLUTION_ACKNOWLEDGE", None)
    environment.pop("RL_ECOLOGY_ACK", None)
    completed = subprocess.run(
        ["bash", str(SCRIPTS_ROOT / name)],
        cwd=PHASE_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )

    assert completed.returncode == 64
    assert "Refus" in completed.stderr


def test_rl_worker_requires_ack_snapshot_verification_and_bounded_concurrency() -> None:
    source = _source("run_rl_ecology_pilots.sh")
    worker_start = source.index('if [[ "${1:-}" == "--worker" ]]')
    worker_end = source.index("\nfi\n", worker_start)
    worker = source[worker_start:worker_end]

    assert worker.index("RL_ECOLOGY_ACK") < worker.index('if [[ "$#" -ne 6 ]]')
    assert worker.index('if [[ ! -f "$SNAPSHOT_PATH" ]]') < worker.index(
        'if [[ "$#" -ne 6 ]]'
    )
    assert "verify-project" in worker
    assert "GPU_WORKERS > 8" in source

    environment = dict(os.environ)
    environment.pop("RL_ECOLOGY_ACK", None)
    completed = subprocess.run(
        [
            "bash",
            str(SCRIPTS_ROOT / "run_rl_ecology_pilots.sh"),
            "--worker",
            "config.json",
            "59601",
            "NO_PRIMITIVES",
            "FULL",
            "output.json",
        ],
        cwd=PHASE_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert completed.returncode == 64
    assert "Worker refused" in completed.stderr


def test_rl_campaign_cannot_skip_its_locked_analysis() -> None:
    source = _source("run_rl_ecology_pilots.sh")
    assert "RL_ECOLOGY_ANALYZE_AFTER" not in source
    analysis = source.index("analyze_locked_rl_ecology_directory")
    final_snapshot = source.rindex(
        '--snapshot "$OUTPUT_ROOT/project_snapshot_prerun_v2.json"'
    )
    assert analysis < final_snapshot
