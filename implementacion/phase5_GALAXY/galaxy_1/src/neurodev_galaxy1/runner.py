"""Locked comparative campaign for GALAXY.1 reference programs."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from neurodev_phase5sol.primitives import PrimitiveLayout
from neurodev_phase5sol1.arena import Capability, CapabilityDataset, DiscoverySplit
from neurodev_phase5sol1.contracts import SkillABI
from neurodev_phase5sol1.skill_library import SkillLibrary

from .benchmark import (
    BenchmarkCondition,
    BenchmarkConfig,
    paired_schedule,
    run_benchmark_trial,
)
from .dsl import ProgramBudget
from .grammar import sample_population
from .templates import ReferenceProgram, native_skill, reference_program, shuffled_program


@dataclass(frozen=True, slots=True)
class TaskSpec:
    name: str
    capability: Capability
    program: ReferenceProgram


TASKS = (
    TaskSpec("deep_residual", Capability.DEEP_RESIDUAL, ReferenceProgram.BOTTLENECK_RESIDUAL),
    TaskSpec("local_1d_conv", Capability.LOCAL_1D, ReferenceProgram.CAUSAL_CONV1D),
    TaskSpec("local_1d_attention", Capability.LOCAL_1D, ReferenceProgram.CAUSAL_ATTENTION),
    TaskSpec("local_2d", Capability.LOCAL_2D, ReferenceProgram.GRID_CONV2D),
    TaskSpec("distant_binding", Capability.DISTANT_BINDING, ReferenceProgram.GLOBAL_ATTENTION),
    TaskSpec("value_copy", Capability.VALUE_COPY, ReferenceProgram.GLOBAL_ATTENTION),
    TaskSpec("delayed_memory", Capability.DELAYED_MEMORY, ReferenceProgram.GATED_SCAN),
)


@dataclass(frozen=True, slots=True)
class Galaxy1Config:
    evaluation_seeds: tuple[int, ...] = tuple(range(60_100, 60_108))
    pairs_per_split: int = 32
    batch_size: int = 64
    updates: int = 64
    evaluation_interval: int = 16
    learning_rate: float = 2e-3
    weight_decay: float = 8e-5
    gradient_clip: float = 3.0
    activation_gain: float = 0.25
    grammar_samples_per_layout: int = 1_000
    grammar_seed: int = 60_010_001
    maximum_nodes: int = 40
    maximum_depth: int = 24
    maximum_parameters: int = 30_000
    maximum_attention_edges: int = 256
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 60_100_031
    schema: str = "phase5-galaxy1-discovery-v1"

    def __post_init__(self) -> None:
        if self.schema != "phase5-galaxy1-discovery-v1":
            raise ValueError("unsupported GALAXY.1 config schema")
        if not self.evaluation_seeds or len(set(self.evaluation_seeds)) != len(
            self.evaluation_seeds
        ):
            raise ValueError("evaluation seeds must be non-empty and unique")
        positive = (
            self.pairs_per_split,
            self.batch_size,
            self.updates,
            self.evaluation_interval,
            self.grammar_samples_per_layout,
            self.maximum_nodes,
            self.maximum_depth,
            self.maximum_parameters,
            self.maximum_attention_edges,
            self.bootstrap_replicates,
        )
        if min(positive) < 1:
            raise ValueError("positive integer settings must be positive")
        BenchmarkConfig(
            batch_size=self.batch_size,
            updates=self.updates,
            evaluation_interval=self.evaluation_interval,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            gradient_clip=self.gradient_clip,
            activation_gain=self.activation_gain,
        )

    @property
    def benchmark(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            batch_size=self.batch_size,
            updates=self.updates,
            evaluation_interval=self.evaluation_interval,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            gradient_clip=self.gradient_clip,
            activation_gain=self.activation_gain,
        )

    @property
    def budget(self) -> ProgramBudget:
        return ProgramBudget(
            maximum_nodes=self.maximum_nodes,
            maximum_depth=self.maximum_depth,
            maximum_parameters=self.maximum_parameters,
            maximum_attention_edges=self.maximum_attention_edges,
        )

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["evaluation_seeds"] = list(self.evaluation_seeds)
        return payload

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def run_campaign(config: Galaxy1Config, *, device: torch.device) -> dict[str, object]:
    _set_seed(config.evaluation_seeds[0])
    source_before = source_tree_sha256()
    technical = _technical_audit(config)
    rows: list[dict[str, object]] = []
    for seed in config.evaluation_seeds:
        for task_index, task in enumerate(TASKS):
            capability_index = tuple(Capability).index(task.capability)
            generation_seed = seed * 100 + capability_index
            datasets = {
                split: CapabilityDataset(
                    split,
                    generation_seed=generation_seed,
                    pairs_per_capability=config.pairs_per_split,
                    capabilities=(task.capability,),
                )
                for split in (
                    DiscoverySplit.TRAIN,
                    DiscoverySplit.ACQUISITION_REPORT,
                    DiscoverySplit.FROZEN_INFERENCE,
                )
            }
            schedule = paired_schedule(
                datasets[DiscoverySplit.TRAIN],
                updates=config.updates,
                batch_size=config.batch_size,
                seed=seed * 10_000 + capability_index * 101 + 31,
            )
            for condition in BenchmarkCondition:
                result = run_benchmark_trial(
                    condition,
                    task.program,
                    datasets[DiscoverySplit.TRAIN],
                    datasets[DiscoverySplit.ACQUISITION_REPORT],
                    datasets[DiscoverySplit.FROZEN_INFERENCE],
                    schedule,
                    model_seed=seed * 1_000 + task_index,
                    device=device,
                    config=config.benchmark,
                    budget=config.budget,
                )
                row: dict[str, object] = {
                    "schema": "phase5-galaxy1-benchmark-cell-v1",
                    "seed": seed,
                    "task": task.name,
                    "capability": task.capability.value,
                    "program": task.program.value,
                    "condition": condition.value,
                    "program_sha256": reference_program(task.program).sha256(),
                    "shuffled_sha256": shuffled_program(
                        reference_program(task.program)
                    ).sha256(),
                    "dataset_hashes": {
                        split.value: dataset.dataset_hash for split, dataset in datasets.items()
                    },
                    "result": result.to_dict(),
                }
                row["cell_sha256"] = canonical_sha256(row)
                rows.append(row)
    source_after = source_tree_sha256()
    if source_before != source_after:
        raise RuntimeError("GALAXY.1 source changed during campaign")
    payload: dict[str, object] = {
        "schema": "phase5-galaxy1-campaign-v1",
        "phase": "5-GALAXY.1",
        "status": "RETROSPECTIVE_DISCOVERY_COMPLETE",
        "config": config.to_dict(),
        "config_sha256": config.sha256(),
        "source_tree_sha256": source_before,
        "upstream": upstream_provenance(),
        "device": str(device),
        "technical_audit": technical,
        "tasks": [
            {"name": task.name, "capability": task.capability.value, "program": task.program.value}
            for task in TASKS
        ],
        "cells": rows,
        "counts": {
            "seeds": len(config.evaluation_seeds),
            "tasks": len(TASKS),
            "conditions": len(BenchmarkCondition),
            "cells": len(rows),
        },
        "evidence_scope": {
            "confirmatory": False,
            "external_suite": False,
            "test_or_validation_accessed": False,
            "known_reference_programs_only": True,
            "learned_generator": False,
            "equal_parameter_reference_programs": True,
            "equal_compute_claims_allowed": False,
            "superiority_claims_allowed": False,
        },
    }
    payload["payload_sha256"] = canonical_sha256(payload)
    return payload


def _technical_audit(config: Galaxy1Config) -> dict[str, object]:
    library = SkillLibrary(SkillABI.reference())
    references: dict[str, object] = {}
    for kind in ReferenceProgram:
        program = reference_program(kind)
        audit = program.validate(config.budget)
        native = library.modules_by_kind[native_skill(kind).value]
        native_parameters = sum(parameter.numel() for parameter in native.parameters())
        mismatch = abs(audit.parameter_count - native_parameters) / native_parameters
        references[kind.value] = {
            "program": program.to_dict(),
            "audit": audit.to_dict(),
            "native_parameters": native_parameters,
            "parameter_mismatch_fraction": mismatch,
            "shuffled_sha256": shuffled_program(program).sha256(),
        }
    populations: dict[str, object] = {}
    for layout in PrimitiveLayout:
        _, population_audit = sample_population(
            layout,
            count=config.grammar_samples_per_layout,
            seed=config.grammar_seed + int(layout) * 1_000_003,
            budget=config.budget,
        )
        populations[layout.name] = population_audit.to_dict()
    return {
        "schema": "phase5-galaxy1-technical-audit-v1",
        "references": references,
        "grammar_populations": populations,
        "invalid_programs_rejected_by_construction": True,
        "task_identity_in_program_or_compiler": False,
    }


def load_config(path: Path) -> Galaxy1Config:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("GALAXY.1 config must be an object")
    payload = cast(dict[str, Any], raw)
    payload["evaluation_seeds"] = tuple(payload["evaluation_seeds"])
    config = Galaxy1Config(**payload)
    if config.sha256() != canonical_sha256(raw):
        raise ValueError("config is not the canonical Galaxy1Config payload")
    return config


def write_campaign(output_root: Path, config: Galaxy1Config, *, device: torch.device) -> dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "campaign.json"
    if path.exists():
        raise FileExistsError("refusing to overwrite GALAXY.1 campaign")
    payload = run_campaign(config, device=device)
    write_json_atomic(path, payload)
    return payload


def canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def write_json_atomic(path: Path, payload: object) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_tree_sha256() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def upstream_provenance() -> dict[str, object]:
    workspace = Path(__file__).resolve().parents[4]
    relative = (
        "phase5_sol/src/neurodev_phase5sol/primitives.py",
        "phase5_sol_1/src/neurodev_phase5sol1/arena.py",
        "phase5_sol_1/src/neurodev_phase5sol1/contracts.py",
        "phase5_sol_1/src/neurodev_phase5sol1/skill_library.py",
        "phase5_GALAXY/galaxy_0/artifacts/discovery_v1/analysis.json",
    )
    files = {name: sha256_file(workspace / name) for name in relative}
    return {
        "schema": "phase5-galaxy1-upstream-v1",
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "upstream_mutated": False,
    }


def _set_seed(seed: int) -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
