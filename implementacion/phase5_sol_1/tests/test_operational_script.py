from __future__ import annotations

import os
import subprocess
from pathlib import Path


def test_capability_campaign_script_refuses_without_acknowledgement() -> None:
    phase_root = Path(__file__).resolve().parents[1]
    script = phase_root / "scripts" / "run_capability_pilots.sh"
    environment = dict(os.environ)
    environment.pop("PHASE5SOL1_ACKNOWLEDGE", None)
    completed = subprocess.run(
        ["bash", str(script)],
        cwd=phase_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 64
    assert "Refusing to run" in completed.stderr


def test_memory_campaign_script_refuses_without_acknowledgement() -> None:
    phase_root = Path(__file__).resolve().parents[1]
    script = phase_root / "scripts" / "run_memory_pilots.sh"
    environment = dict(os.environ)
    environment.pop("PHASE5SOL1_ACKNOWLEDGE", None)
    completed = subprocess.run(
        ["bash", str(script)],
        cwd=phase_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 64


def test_memory_campaign_consumes_only_locked_scientific_contract() -> None:
    phase_root = Path(__file__).resolve().parents[1]
    script = phase_root / "scripts" / "run_memory_pilots.sh"
    source = script.read_text(encoding="utf-8")
    assert 'locked_config="${phase_root}/configs/memory_replication_v1.json"' in source
    assert "load_locked_memory_design" in source
    assert source.count("verify_snapshot=True") >= 2
    assert 'seeds="${PHASE5SOL1_MEMORY_SEEDS' not in source
    assert 'device="${PHASE5SOL1_DEVICE' not in source
    assert 'maximum_workers="${PHASE5SOL1_MAX_WORKERS' not in source
    assert 'if [[ -e "${campaign_root}" ]]' in source
    assert "terminate_workers" in source
    assert "wait_oldest" in source


def test_memory_campaign_rejects_seed_override_before_preflight(tmp_path: Path) -> None:
    phase_root = Path(__file__).resolve().parents[1]
    script = phase_root / "scripts" / "run_memory_pilots.sh"
    environment = dict(os.environ)
    environment["PHASE5SOL1_ACKNOWLEDGE"] = "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY"
    environment["PHASE5SOL1_MEMORY_SEEDS"] = "1"
    environment["PHASE5SOL1_MEMORY_CAMPAIGN_ROOT"] = str(tmp_path / "forbidden")
    completed = subprocess.run(
        ["bash", str(script)],
        cwd=phase_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 64
    assert "Refusing scientific override" in completed.stderr
    assert not (tmp_path / "forbidden").exists()


def test_memory_campaign_rejects_existing_root_before_preflight(tmp_path: Path) -> None:
    phase_root = Path(__file__).resolve().parents[1]
    script = phase_root / "scripts" / "run_memory_pilots.sh"
    campaign_root = tmp_path / "existing"
    campaign_root.mkdir()
    environment = dict(os.environ)
    for name in (
        "PHASE5SOL1_MEMORY_SEEDS",
        "PHASE5SOL1_DEVICE",
        "PHASE5SOL1_MAX_WORKERS",
    ):
        environment.pop(name, None)
    environment["PHASE5SOL1_ACKNOWLEDGE"] = "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY"
    environment["PHASE5SOL1_MEMORY_CAMPAIGN_ROOT"] = str(campaign_root)
    completed = subprocess.run(
        ["bash", str(script)],
        cwd=phase_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 66
    assert "Refusing to reuse or overwrite" in completed.stderr
