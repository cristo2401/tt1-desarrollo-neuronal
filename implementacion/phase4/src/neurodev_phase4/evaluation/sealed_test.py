"""Freeze global y única apertura auditable del test oficial."""

from __future__ import annotations

import gc
import hashlib
import json
import statistics
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn

from neurodev_phase4.evaluation.neural_data import FashionEvolutionData
from neurodev_phase4.evaluation.neural_lifetime import NeuralLifetimeRunner, evaluate_model
from neurodev_phase4.evaluation.scenario_bundle import ScenarioSchedule
from neurodev_phase4.evaluation.task_families import FROZEN_TASK_FAMILIES, TaskFamily
from neurodev_phase4.genome.birth import BirthSpec, birth_organism
from neurodev_phase4.genome.representation import FROZEN_GENOME_SPEC, TypedGenome


@dataclass(frozen=True, slots=True)
class TestCandidate:
    candidate_id: str
    condition: str
    seed: int
    snapshot: str
    genome: TypedGenome


def create_global_freeze(
    campaign_root: Path,
    analysis_dir: Path,
    phase4_dir: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError("the Phase 4 global freeze already exists")
    aggregate = _read_json(analysis_dir / "aggregate.json")
    if aggregate["test_partition_loaded"]:
        raise RuntimeError("cannot freeze after opening T_TEST")
    manifests = sorted(campaign_root.glob("*/manifest.json"))
    completed = [path for path in manifests if _read_json(path)["status"] == "COMPLETED"]
    if len(completed) != 13:
        raise RuntimeError(f"global freeze requires 13 completed campaigns, found {len(completed)}")
    campaign_files = sorted(path for path in campaign_root.rglob("*") if path.is_file())
    source_files = sorted(
        path
        for root in (phase4_dir / "src", phase4_dir / "configs", phase4_dir / "docs")
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    payload = {
        "status": "FROZEN",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "canonical_campaigns": 13,
        "campaign_root_digest": _tree_digest(campaign_files, campaign_root),
        "campaign_files": len(campaign_files),
        "source_protocol_digest": _tree_digest(source_files, phase4_dir),
        "source_protocol_files": len(source_files),
        "analysis_sha256": _sha256(analysis_dir / "aggregate.json"),
        "g3_pretest": aggregate["g3"],
        "selected_candidates": [
            {
                "candidate_id": item.candidate_id,
                "condition": item.condition,
                "seed": item.seed,
                "snapshot": item.snapshot,
                "genome_hash": item.genome.genome_hash,
            }
            for item in _select_candidates(campaign_root)
        ],
        "official_test_opened": False,
        "post_freeze_selection_allowed": False,
    }
    _write_json(output_path, payload)
    return payload


def run_sealed_test_once(
    freeze_path: Path,
    campaign_root: Path,
    output_path: Path,
    data: FashionEvolutionData,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    freeze = _read_json(freeze_path)
    if freeze["status"] != "FROZEN" or freeze["official_test_opened"]:
        raise RuntimeError("invalid global freeze marker")
    access_path = output_path.with_name("sealed_test_access.json")
    if output_path.exists() or access_path.exists():
        raise FileExistsError("T_TEST has already been opened or an attempt was recorded")
    candidates = _select_candidates(campaign_root)
    trained: list[tuple[TestCandidate, nn.Module, dict[str, Any]]] = []
    evo_family = _family("FMNIST_EVO_5X2")
    for candidate in candidates:
        scenario = ScenarioSchedule(candidate.seed + 1_700_003).create(
            0, evo_family, 1
        ).scenarios[0]
        organism = birth_organism(
            candidate.genome,
            BirthSpec(
                birth_id=f"sealed-{candidate.candidate_id}",
                birth_seed=scenario.streams.birth,
                replay_seed=scenario.streams.replay,
            ),
        )
        runner = NeuralLifetimeRunner(data, config, device)
        training_result = runner(organism, scenario)
        model = organism.model.cpu()
        trained.append(
            (
                candidate,
                model,
                {
                    "performance": training_result.performance,
                    "adaptation": training_result.adaptation,
                    "retention": training_result.retention,
                    "details": next(iter(runner.details.values())),
                    "task_order_seed": scenario.task_order_seed,
                },
            )
        )
        del organism, runner
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    _write_json(
        access_path,
        {
            "status": "OPENED",
            "opened_at_utc": datetime.now(UTC).isoformat(),
            "freeze_sha256": _sha256(freeze_path),
            "reason": "ONE_SHOT_OFFICIAL_TEST_AFTER_GLOBAL_FREEZE",
            "candidate_ids": [item.candidate_id for item, _, _ in trained],
        },
    )
    results: list[dict[str, Any]] = []
    for candidate, trained_model, training in trained:
        tasks = data.tasks(
            _family("FMNIST_TEST_SEALED").partition,
            int(training["task_order_seed"]),
            allow_test=True,
        )
        active_model = trained_model.to(device)
        task_results: list[dict[str, Any]] = [
            {
                "task_id": task.task_id,
                "classes": task.classes,
                **evaluate_model(
                    active_model, task.evaluate_x, task.evaluate_y, device, None
                ),
            }
            for task in tasks
        ]
        results.append(
            {
                "candidate_id": candidate.candidate_id,
                "condition": candidate.condition,
                "seed": candidate.seed,
                "snapshot": candidate.snapshot,
                "genome_hash": candidate.genome.genome_hash,
                "training_evo": training,
                "official_test_tasks": task_results,
                "official_test_accuracy": statistics.mean(
                    float(item["accuracy"]) for item in task_results
                ),
            }
        )
        active_model.cpu()
    by_snapshot: dict[str, list[float]] = {}
    for item in results:
        key = f"{item['condition']}:{item['snapshot']}"
        by_snapshot.setdefault(key, []).append(float(item["official_test_accuracy"]))
    payload = {
        "status": "COMPLETED_NO_FURTHER_TEST_ACCESS_ALLOWED",
        "freeze_sha256": _sha256(freeze_path),
        "test_opened_once": True,
        "selection_after_test": False,
        "data_evidence": data.evidence,
        "results": results,
        "aggregate": {
            key: {
                "values": values,
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            }
            for key, values in by_snapshot.items()
        },
    }
    _write_json(output_path, payload)
    return payload


def _select_candidates(campaign_root: Path) -> tuple[TestCandidate, ...]:
    candidates: list[TestCandidate] = []
    for seed in (4601, 4602, 4603):
        joint_dir = campaign_root / f"EVOLVED_JOINT_seed{seed}"
        random_dir = campaign_root / f"RANDOM_GENOME_SEARCH_seed{seed}"
        joint_g0 = _read_json(joint_dir / "generation_000.json")
        joint_g20 = _read_json(joint_dir / "generation_020.json")
        random_g20 = _read_json(random_dir / "generation_020.json")
        candidates.extend(
            (
                TestCandidate(
                    f"joint-g0-seed{seed}",
                    "EVOLVED_JOINT",
                    seed,
                    "g0",
                    _champion_genome(joint_g0),
                ),
                TestCandidate(
                    f"joint-g20-seed{seed}",
                    "EVOLVED_JOINT",
                    seed,
                    "g20",
                    _champion_genome(joint_g20),
                ),
                TestCandidate(
                    f"neutral-seed{seed}",
                    "GENOME_NEUTRAL",
                    seed,
                    "neutral",
                    TypedGenome(
                        f"sealed-neutral-{seed}",
                        "sealed-neutral",
                        20,
                        (0.0,) * FROZEN_GENOME_SPEC.dimensions,
                    ),
                ),
                TestCandidate(
                    f"random-g20-seed{seed}",
                    "RANDOM_GENOME_SEARCH",
                    seed,
                    "g20",
                    _champion_genome(random_g20),
                ),
            )
        )
    return tuple(candidates)


def _champion_genome(generation: dict[str, Any]) -> TypedGenome:
    champion_id = generation["champion_genome_id"]
    return TypedGenome.from_dict(
        next(item for item in generation["population"] if item["genome_id"] == champion_id)
    )


def _family(family_id: str) -> TaskFamily:
    return next(item for item in FROZEN_TASK_FAMILIES if item.family_id == family_id)


def _tree_digest(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode())
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return payload


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
