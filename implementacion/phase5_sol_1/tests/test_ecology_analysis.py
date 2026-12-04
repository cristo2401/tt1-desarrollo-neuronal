from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch

from neurodev_phase5sol1.ecology import EcologyExposure, EcologyFamily
from neurodev_phase5sol1.ecology_analysis import (
    ANALYSIS_SCHEMA,
    EcologyAnalysisError,
    _expected_inherited_components,
    analyze_ecology_lifetimes,
    create_ecology_run_record,
    load_locked_ecology_design,
    paired_hierarchical_bootstrap,
)
from neurodev_phase5sol1.ecology_lifetimes import (
    EcologyLifetimeBatch,
    EcologyLifetimeConfig,
    LifetimeControllerKind,
    run_ecology_lifetimes,
)
from neurodev_phase5sol1.lineage import LineageCondition

_INPUT_SHAPES = {
    EcologyFamily.TEXT20: (4096,),
    EcologyFamily.HAR: (1152,),
    EcologyFamily.K49LT: (784,),
    EcologyFamily.CIFAR100: (3072,),
    EcologyFamily.CARTPOLE: (4,),
    EcologyFamily.ACROBOT: (8, 6),
}
_OUTPUT_DIMENSIONS = {
    EcologyFamily.TEXT20: 20,
    EcologyFamily.HAR: 6,
    EcologyFamily.K49LT: 49,
    EcologyFamily.CIFAR100: 100,
    EcologyFamily.CARTPOLE: 2,
    EcologyFamily.ACROBOT: 3,
}


class _TinyFactory:
    def batches(
        self,
        family: EcologyFamily,
        exposure: EcologyExposure,
        *,
        seed: int,
    ) -> tuple[EcologyLifetimeBatch, ...]:
        generator = torch.Generator().manual_seed(seed)
        observations = torch.randn((2, *_INPUT_SHAPES[family]), generator=generator) * 0.1
        targets = torch.randint(
            _OUTPUT_DIMENSIONS[family], (2,), generator=generator, dtype=torch.long
        )
        valid = torch.ones((2, 8), dtype=torch.bool) if family is EcologyFamily.ACROBOT else None
        source = hashlib.sha256(f"{family.value}:{exposure.value}:{seed}".encode()).hexdigest()
        return (
            EcologyLifetimeBatch(
                family=family,
                exposure=exposure,
                observations=observations,
                targets=targets,
                sample_indices=torch.tensor((seed % 97, seed % 97 + 1)),
                source_sha256=source,
                valid=valid,
            ),
        )

    def provenance(self) -> Mapping[str, object]:
        return {"factory": type(self).__name__, "confirmatory": False}


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _rehash_lifetime(payload: dict[str, Any]) -> None:
    payload.pop("artifact_sha256", None)
    payload["artifact_sha256"] = _canonical_hash(payload)


def _rehash_record(payload: dict[str, Any]) -> None:
    payload.pop("run_payload_sha256", None)
    payload["run_payload_sha256"] = _canonical_hash(payload)


def _locked_test_config(phase_root: Path, output: Path) -> Path:
    raw = json.loads(
        (phase_root / "configs" / "ecology_lifetimes_replication_v1.json").read_text(
            encoding="utf-8"
        )
    )
    raw["analysis"]["bootstrap_replicates"] = 100
    output.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return output


def _write_complete_grid(root: Path, config_path: Path) -> None:
    design = load_locked_ecology_design(config_path)
    tiny_config = EcologyLifetimeConfig(
        acquisition_steps=1,
        recovery_steps=1,
        ppo_epochs=1,
        ppo_minibatch_lives=1,
        controller_minimum_support=1,
        device="cpu",
    )
    root.mkdir(parents=True, exist_ok=True)
    for seed in design.seeds:
        base = run_ecology_lifetimes(
            seed=seed,
            lineage_condition=LineageCondition.RESET,
            controller_kind=LifetimeControllerKind.NOOP_SAFE,
            data_factory=_TinyFactory(),
            config=tiny_config,
        ).to_dict()
        for cell in design.cells:
            artifact = copy.deepcopy(base)
            artifact["controller_kind"] = cell.controller.value
            artifact["lineage_condition"] = cell.lineage_condition.value
            artifact["config"] = copy.deepcopy(design.runner_config_payload)
            lives = artifact["lives"]
            assert isinstance(lives, list)
            for life_index, life in enumerate(lives):
                life["requested_lineage_condition"] = cell.lineage_condition.value
                life["inherited_components"] = list(
                    () if life_index == 0 else _expected_inherited_components(cell)
                )
                has_ppo = cell.controller is LifetimeControllerKind.MASKED_RECURRENT_PPO
                life["ppo_state_in_lineage"] = has_ppo
                life["ppo_state_sha256"] = f"{seed + life_index:064x}" if has_ppo else None
            _rehash_lifetime(artifact)
            record = create_ecology_run_record(
                artifact,
                locked_config_sha256=design.config_sha256,
                source_sha256="a" * 64,
            )
            target = (
                root / f"seed_{seed}__{cell.lineage_condition.value}__{cell.controller.value}.json"
            )
            target.write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture(scope="module")
def complete_grid(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    phase_root = Path(__file__).resolve().parents[1]
    root = tmp_path_factory.mktemp("ecology-analysis")
    config = _locked_test_config(phase_root, root / "locked.json")
    runs = root / "runs"
    _write_complete_grid(runs, config)
    return runs, config


def test_locked_config_is_the_exact_complete_moderate_design() -> None:
    phase_root = Path(__file__).resolve().parents[1]
    design = load_locked_ecology_design(
        phase_root / "configs" / "ecology_lifetimes_replication_v1.json"
    )

    assert design.seeds == (59501, 59502, 59503, 59504, 59505, 59506)
    assert design.families == tuple(EcologyFamily)
    assert design.controllers == tuple(LifetimeControllerKind)
    assert design.lineage_conditions == (
        LineageCondition.RESET,
        LineageCondition.FULL,
        LineageCondition.CONTROLLER_ONLY,
        LineageCondition.GENOME_ONLY,
    )
    assert design.expected_runs == 120
    assert design.runner_config.acquisition_steps == 24
    assert design.runner_config.recovery_steps == 12
    assert design.bootstrap_replicates == 10_000


def test_complete_analysis_is_paired_hashed_nonconfirmatory_and_deterministic(
    complete_grid: tuple[Path, Path], tmp_path: Path
) -> None:
    runs, config = complete_grid
    output = tmp_path / "analysis.json"
    first = analyze_ecology_lifetimes(
        runs,
        locked_config_path=config,
        output_path=output,
    )
    second = analyze_ecology_lifetimes(runs, locked_config_path=config)

    assert first == second
    assert first["schema_version"] == ANALYSIS_SCHEMA
    assert first["observed_runs"] == first["expected_runs"] == 120
    assert first["design_complete"] is True
    assert first["confirmatory_claims_allowed"] is False
    assert first["causal_claims_allowed"] is False
    assert first["superiority_claims_allowed"] is False
    assert first["lineage_bundle_schema"] == "phase5-sol1-lineage-v3"
    assert first["integrity"] == {
        "six_family_williams_exact": True,
        "data_order_hashes_paired_within_seed": True,
        "life_zero_donor_state_exact_across_lineage_conditions": True,
        "fresh_phenotype_body_optimizer_memory_every_life": True,
        "lineage_v3_hash_chain_exact": True,
        "frozen_evaluations_hash_invariant": True,
        "retention_null_pattern_exact": True,
        "resources_finite_nonnegative": True,
    }
    donor_components = first["life_zero_donor_components_by_seed_controller"]
    assert isinstance(donor_components, dict)
    assert len(donor_components) == 30
    trajectories = first["retention_trajectories"]
    assert isinstance(trajectories, dict)
    first_cell = next(iter(trajectories.values()))
    assert first_cell["null_imputed"] is False
    assert first_cell["rows"][0]["n_observed"] == 6
    assert first_cell["rows"][0]["n_null"] == 30
    contrasts = first["paired_contrasts"]
    assert isinstance(contrasts, dict)
    first_contrast = next(iter(contrasts.values()))
    for metric in first_contrast["metrics"].values():
        assert metric["status"] == "ESTIMATED"
        assert metric["n_seeds"] == 6
        assert metric["null_imputed"] is False
    assert output.exists()
    assert len(first["analysis_payload_sha256"]) == 64


def test_analysis_rejects_missing_or_unpaired_cells(
    complete_grid: tuple[Path, Path], tmp_path: Path
) -> None:
    runs, config = complete_grid
    incomplete = tmp_path / "incomplete"
    shutil.copytree(runs, incomplete)
    next(incomplete.glob("*.json")).unlink()
    with pytest.raises(EcologyAnalysisError, match="incomplete"):
        analyze_ecology_lifetimes(incomplete, locked_config_path=config)

    unpaired = tmp_path / "unpaired"
    shutil.copytree(runs, unpaired)
    target = min(unpaired.glob("seed_59501__*.json"))
    payload = json.loads(target.read_text(encoding="utf-8"))
    artifact = payload["lifetime_artifact"]
    artifact["exposure_ledger"][0]["sample_order_sha256"] = "f" * 64
    _rehash_lifetime(artifact)
    _rehash_record(payload)
    target.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(EcologyAnalysisError, match="pairing differs"):
        analyze_ecology_lifetimes(unpaired, locked_config_path=config)


def test_analysis_rejects_mismatched_life_zero_donor_across_lineage_branches(
    complete_grid: tuple[Path, Path], tmp_path: Path
) -> None:
    runs, config = complete_grid
    mismatched = tmp_path / "mismatched-donor"
    shutil.copytree(runs, mismatched)
    target = mismatched / "seed_59501__FULL__NOOP_SAFE.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    artifact = payload["lifetime_artifact"]
    artifact["lives"][0]["genome_after_sha256"] = _canonical_hash(
        "mismatched-life-zero-donor"
    )
    _rehash_lifetime(artifact)
    _rehash_record(payload)
    target.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(EcologyAnalysisError, match="life-zero donor state differs"):
        analyze_ecology_lifetimes(mismatched, locked_config_path=config)


def test_hierarchical_bootstrap_marks_fewer_than_six_seeds_underpowered_without_imputation() -> (
    None
):
    left = {seed: {"text20": float(seed), "har": None} for seed in range(1, 6)}
    right = {seed: {"text20": float(seed) - 0.5, "har": 99.0} for seed in range(1, 6)}
    first = paired_hierarchical_bootstrap(
        left,
        right,
        bootstrap_replicates=100,
        bootstrap_seed=17,
    )
    second = paired_hierarchical_bootstrap(
        left,
        right,
        bootstrap_replicates=100,
        bootstrap_seed=17,
    )

    assert first == second
    assert first["estimate"] == pytest.approx(0.5)
    assert first["status"] == "PILOT_UNDERPOWERED"
    assert first["n_seeds"] == 5
    assert first["n_null_pairs_excluded"] == 5
    assert first["null_imputed"] is False


def test_ecology_script_requires_ack_and_refuses_overwrite(tmp_path: Path) -> None:
    phase_root = Path(__file__).resolve().parents[1]
    script = phase_root / "scripts" / "run_ecology_lifetimes.sh"
    environment = dict(os.environ)
    environment.pop("PHASE5SOL1_ACKNOWLEDGE", None)
    refused = subprocess.run(
        ["bash", str(script)],
        cwd=phase_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert refused.returncode == 64
    assert "Refusing to run" in refused.stderr

    campaign = tmp_path / "campaign"
    runs = campaign / "runs"
    runs.mkdir(parents=True)
    (runs / "existing.json").write_text("{}", encoding="utf-8")
    environment["PHASE5SOL1_ACKNOWLEDGE"] = "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY"
    environment["PHASE5SOL1_ECOLOGY_OUTPUT_ROOT"] = str(campaign)
    overwrite = subprocess.run(
        ["bash", str(script)],
        cwd=phase_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert overwrite.returncode == 66
    assert "Refusing to overwrite" in overwrite.stderr
