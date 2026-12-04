"""Locked execution and paired analysis for the six-family lifetime ecology.

The unit of inference is the seed.  Family measurements stay nested inside a
seed and contrasts are formed before a deterministic seed-then-family
bootstrap.  The module never opens validation or sealed-test data, never
imputes the triangular retention nulls, and never emits confirmatory claims.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import gymnasium
import numpy as np
import torch
from torch import Tensor

from .ecology import (
    EcologyExposure,
    EcologyFamily,
    RetrospectiveEcologySuite,
    RLEnvironmentProtocol,
    RLPolicyProtocol,
    build_retrospective_ecology,
    collect_transition_stream,
    counterbalanced_schedule,
    load_allowed_supervised_split,
)
from .ecology_lifetimes import (
    LIFETIME_RUN_SCHEMA,
    EcologyLifetimeArtifact,
    EcologyLifetimeBatch,
    EcologyLifetimeConfig,
    LifetimeControllerKind,
    LifetimeDataFactory,
    run_ecology_lifetimes,
)
from .lineage import LINEAGE_SCHEMA, LineageCondition

LOCKED_CONFIG_SCHEMA: Final = "phase5-sol1-ecology-lifetimes-locked-replication-v1"
RUN_RECORD_SCHEMA: Final = "phase5-sol1-ecology-lifetimes-run-record-v1"
ANALYSIS_SCHEMA: Final = "phase5-sol1-ecology-lifetimes-analysis-v1"
ACKNOWLEDGEMENT: Final = "RETROSPECTIVE_NON_CONFIRMATORY_DISCOVERY"
EVIDENCE_CLASS: Final = "RETROSPECTIVE_INTERNAL_DEVELOPMENT_DISCOVERY"
MINIMUM_BOOTSTRAP_REPLICATES: Final = 100

_OUTCOME_METRICS: Final = (
    "acquisition_delta",
    "final_internal_score",
    "final_retention_score",
    "fresh_body_recovery_delta",
)
_RESOURCE_METRICS: Final = (
    "genome_parameters",
    "fresh_body_parameters",
    "fresh_interface_parameters",
    "controller_parameters",
    "optimizer_slot_tensors",
    "optimizer_slot_bytes",
    "peak_expressed_skills",
    "acquisition_updates",
    "train_examples_available",
)


class EcologyAnalysisError(ValueError):
    """An artifact or locked design violates the ecology analysis contract."""


@dataclass(frozen=True, slots=True)
class EcologyCell:
    controller: LifetimeControllerKind
    lineage_condition: LineageCondition

    @classmethod
    def from_mapping(cls, value: object, label: str) -> EcologyCell:
        payload = _mapping(value, label)
        expected = {"controller", "lineage_condition"}
        if set(payload) != expected:
            raise EcologyAnalysisError(_key_mismatch(label, expected, set(payload)))
        return cls(
            LifetimeControllerKind(_string(payload["controller"], f"{label}.controller")),
            LineageCondition(_string(payload["lineage_condition"], f"{label}.lineage_condition")),
        )

    @property
    def label(self) -> str:
        return f"{self.lineage_condition.value}__{self.controller.value}"

    def to_dict(self) -> dict[str, str]:
        return {
            "controller": self.controller.value,
            "lineage_condition": self.lineage_condition.value,
        }


@dataclass(frozen=True, slots=True)
class EcologyContrast:
    contrast_id: str
    left: EcologyCell
    right: EcologyCell

    @classmethod
    def from_mapping(cls, value: object) -> EcologyContrast:
        payload = _mapping(value, "primary contrast")
        expected = {"id", "left", "right"}
        if set(payload) != expected:
            raise EcologyAnalysisError(_key_mismatch("primary contrast", expected, set(payload)))
        contrast_id = _string(payload["id"], "primary contrast id")
        if not contrast_id:
            raise EcologyAnalysisError("primary contrast id cannot be empty")
        left = EcologyCell.from_mapping(payload["left"], f"{contrast_id}.left")
        right = EcologyCell.from_mapping(payload["right"], f"{contrast_id}.right")
        if left == right:
            raise EcologyAnalysisError("a primary contrast cannot compare a cell to itself")
        return cls(contrast_id, left, right)

    def to_dict(self) -> dict[str, object]:
        return {"id": self.contrast_id, "left": self.left.to_dict(), "right": self.right.to_dict()}


@dataclass(frozen=True, slots=True)
class LockedEcologyDesign:
    path: Path
    config_sha256: str
    seeds: tuple[int, ...]
    families: tuple[EcologyFamily, ...]
    controllers: tuple[LifetimeControllerKind, ...]
    lineage_conditions: tuple[LineageCondition, ...]
    runner_config: EcologyLifetimeConfig
    runner_config_payload: dict[str, object]
    data: dict[str, object]
    primary_contrasts: tuple[EcologyContrast, ...]
    bootstrap_replicates: int
    bootstrap_seed: int
    minimum_inference_seeds: int
    parallel_workers_default: int
    parallel_workers_maximum: int
    raw: dict[str, object]

    @property
    def cells(self) -> tuple[EcologyCell, ...]:
        return tuple(
            EcologyCell(controller, condition)
            for condition in self.lineage_conditions
            for controller in self.controllers
        )

    @property
    def expected_runs(self) -> int:
        return len(self.seeds) * len(self.cells)


def load_locked_ecology_design(path: Path) -> LockedEcologyDesign:
    """Load and strictly validate the preregistered replication grid."""

    resolved = path.resolve()
    try:
        raw_value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EcologyAnalysisError(f"cannot read locked ecology config: {resolved}") from error
    payload = dict(_mapping(raw_value, "locked ecology config"))
    expected = {
        "schema_version",
        "phase",
        "status",
        "evidence_class",
        "confirmatory_claims_allowed",
        "causal_claims_allowed",
        "external_suite_accessed",
        "locked_replication_seeds",
        "families",
        "williams_rows",
        "controllers",
        "lineage_conditions",
        "expected_runs",
        "runner_config",
        "data",
        "primary_contrasts",
        "analysis",
        "execution",
        "prohibited_changes_after_lock",
    }
    if set(payload) != expected:
        raise EcologyAnalysisError(_key_mismatch("locked ecology config", expected, set(payload)))
    if (
        payload["schema_version"] != LOCKED_CONFIG_SCHEMA
        or payload["phase"] != "5-SOL.1-ECOLOGY-LIFETIMES"
        or payload["status"] != "LOCKED_BEFORE_CAMPAIGN"
        or payload["evidence_class"] != EVIDENCE_CLASS
    ):
        raise EcologyAnalysisError("locked ecology header is invalid")
    if any(
        payload[name] is not False
        for name in (
            "confirmatory_claims_allowed",
            "causal_claims_allowed",
            "external_suite_accessed",
        )
    ):
        raise EcologyAnalysisError("locked ecology evidence flags must remain false")

    seeds = _unique_integer_tuple(payload["locked_replication_seeds"], "locked seeds")
    families = tuple(
        EcologyFamily(value) for value in _unique_string_tuple(payload["families"], "families")
    )
    if families != tuple(EcologyFamily):
        raise EcologyAnalysisError("locked ecology must contain the six canonical families")
    if _integer(payload["williams_rows"], "Williams rows") != len(EcologyFamily):
        raise EcologyAnalysisError("locked ecology requires the complete six-row Williams square")
    if len(seeds) != len(EcologyFamily) or {seed % len(EcologyFamily) for seed in seeds} != set(
        range(len(EcologyFamily))
    ):
        raise EcologyAnalysisError("locked seeds must cover each Williams row exactly once")
    controllers = tuple(
        LifetimeControllerKind(value)
        for value in _unique_string_tuple(payload["controllers"], "controllers")
    )
    if controllers != tuple(LifetimeControllerKind):
        raise EcologyAnalysisError("locked design must use every implemented lifetime controller")
    lineage_conditions = tuple(
        LineageCondition(value)
        for value in _unique_string_tuple(payload["lineage_conditions"], "lineage conditions")
    )
    required_conditions = (
        LineageCondition.RESET,
        LineageCondition.FULL,
        LineageCondition.CONTROLLER_ONLY,
        LineageCondition.GENOME_ONLY,
    )
    if lineage_conditions != required_conditions:
        raise EcologyAnalysisError(
            "locked design lineage conditions differ from the supported grid"
        )

    runner_payload = dict(_mapping(payload["runner_config"], "runner config"))
    runner_expected = set(EcologyLifetimeConfig().to_dict())
    if set(runner_payload) != runner_expected:
        raise EcologyAnalysisError(
            _key_mismatch("runner config", runner_expected, set(runner_payload))
        )
    runner_config = EcologyLifetimeConfig(
        acquisition_steps=_integer(runner_payload["acquisition_steps"], "acquisition steps"),
        recovery_steps=_integer(runner_payload["recovery_steps"], "recovery steps"),
        learning_rate=_number(runner_payload["learning_rate"], "learning rate"),
        controller_learning_rate=_number(
            runner_payload["controller_learning_rate"], "controller learning rate"
        ),
        ppo_epochs=_integer(runner_payload["ppo_epochs"], "PPO epochs"),
        ppo_minibatch_lives=_integer(runner_payload["ppo_minibatch_lives"], "PPO minibatch lives"),
        maximum_gradient_norm=_number(
            runner_payload["maximum_gradient_norm"], "maximum gradient norm"
        ),
        controller_minimum_support=_integer(
            runner_payload["controller_minimum_support"], "controller minimum support"
        ),
        device=_string(runner_payload["device"], "runner device"),
    )
    canonical_runner_payload = runner_config.to_dict()
    if runner_payload != canonical_runner_payload:
        raise EcologyAnalysisError("runner config is not canonically typed")

    data = dict(_mapping(payload["data"], "data config"))
    data_expected = {
        "data_root_relative",
        "rl_config_root_relative",
        "verify_prepared",
        "batch_size",
        "train_episodes",
        "development_episodes",
        "maximum_batches_per_exposure",
    }
    if set(data) != data_expected:
        raise EcologyAnalysisError(_key_mismatch("data config", data_expected, set(data)))
    for name in ("data_root_relative", "rl_config_root_relative"):
        relative = Path(_string(data[name], name))
        if relative.is_absolute() or ".." not in relative.parts:
            raise EcologyAnalysisError(f"{name} must be a locked project-relative path")
    if not isinstance(data["verify_prepared"], bool):
        raise EcologyAnalysisError("verify_prepared must be boolean")
    for name in (
        "batch_size",
        "train_episodes",
        "development_episodes",
        "maximum_batches_per_exposure",
    ):
        if _integer(data[name], name) < 1:
            raise EcologyAnalysisError(f"{name} must be positive")

    raw_contrasts = payload["primary_contrasts"]
    if not isinstance(raw_contrasts, list) or not raw_contrasts:
        raise EcologyAnalysisError("primary contrasts must be a non-empty list")
    contrasts = tuple(EcologyContrast.from_mapping(value) for value in raw_contrasts)
    if len({contrast.contrast_id for contrast in contrasts}) != len(contrasts):
        raise EcologyAnalysisError("primary contrast ids must be unique")
    available_cells = {
        EcologyCell(controller, condition)
        for controller in controllers
        for condition in lineage_conditions
    }
    if any(
        contrast.left not in available_cells or contrast.right not in available_cells
        for contrast in contrasts
    ):
        raise EcologyAnalysisError("a primary contrast references an unavailable design cell")

    analysis = _mapping(payload["analysis"], "analysis config")
    analysis_expected = {
        "statistical_unit",
        "pairing",
        "bootstrap",
        "bootstrap_replicates",
        "bootstrap_seed",
        "minimum_seeds_for_non_underpowered_label",
        "null_imputation",
    }
    if set(analysis) != analysis_expected:
        raise EcologyAnalysisError(
            _key_mismatch("analysis config", analysis_expected, set(analysis))
        )
    if (
        analysis["statistical_unit"] != "SEED"
        or analysis["pairing"] != "WITHIN_SEED_FAMILY_CONTROLLER_AND_LINEAGE_CELL"
        or analysis["bootstrap"] != "PAIRED_HIERARCHICAL_SEED_THEN_FAMILY_PERCENTILE"
        or analysis["null_imputation"] is not False
    ):
        raise EcologyAnalysisError("locked ecology analysis contract is invalid")
    bootstrap_replicates = _integer(analysis["bootstrap_replicates"], "bootstrap replicates")
    bootstrap_seed = _integer(analysis["bootstrap_seed"], "bootstrap seed")
    minimum_inference_seeds = _integer(
        analysis["minimum_seeds_for_non_underpowered_label"], "minimum inference seeds"
    )
    if bootstrap_replicates < MINIMUM_BOOTSTRAP_REPLICATES or bootstrap_seed < 0:
        raise EcologyAnalysisError("locked bootstrap configuration is invalid")
    if minimum_inference_seeds != 6:
        raise EcologyAnalysisError("underpowered threshold must remain six seeds")

    execution = _mapping(payload["execution"], "execution config")
    execution_expected = {
        "mamba_environment",
        "parallel_seed_workers_default",
        "parallel_seed_workers_maximum",
        "source_must_remain_unchanged_during_campaign",
        "overwrite_allowed",
    }
    if set(execution) != execution_expected:
        raise EcologyAnalysisError(
            _key_mismatch("execution config", execution_expected, set(execution))
        )
    if (
        execution["mamba_environment"] != "ml-repro-pytorch"
        or execution["source_must_remain_unchanged_during_campaign"] is not True
        or execution["overwrite_allowed"] is not False
    ):
        raise EcologyAnalysisError("locked execution safety contract is invalid")
    workers_default = _integer(
        execution["parallel_seed_workers_default"], "default parallel workers"
    )
    workers_maximum = _integer(
        execution["parallel_seed_workers_maximum"], "maximum parallel workers"
    )
    if not 1 <= workers_default <= workers_maximum <= len(seeds):
        raise EcologyAnalysisError("locked seed-worker bounds are invalid")

    expected_runs = len(seeds) * len(controllers) * len(lineage_conditions)
    if _integer(payload["expected_runs"], "expected runs") != expected_runs:
        raise EcologyAnalysisError("locked expected run count does not match the full grid")
    prohibited = _unique_string_tuple(
        payload["prohibited_changes_after_lock"], "prohibited changes"
    )
    if not prohibited:
        raise EcologyAnalysisError("locked design must enumerate prohibited changes")
    return LockedEcologyDesign(
        path=resolved,
        config_sha256=_file_sha256(resolved),
        seeds=seeds,
        families=families,
        controllers=controllers,
        lineage_conditions=lineage_conditions,
        runner_config=runner_config,
        runner_config_payload=canonical_runner_payload,
        data=data,
        primary_contrasts=contrasts,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        minimum_inference_seeds=minimum_inference_seeds,
        parallel_workers_default=workers_default,
        parallel_workers_maximum=workers_maximum,
        raw=payload,
    )


class _RandomEnvironmentPolicy:
    def __call__(self, observation: Tensor, action_count: int, generator: torch.Generator) -> int:
        del observation
        return int(torch.randint(action_count, (1,), generator=generator).item())


class LockedSubsetLifetimeDataFactory:
    """Materialise only the locked number of paired batches from the real ecology."""

    def __init__(
        self,
        suite: RetrospectiveEcologySuite,
        *,
        environment_factories: Mapping[EcologyFamily, Callable[[], RLEnvironmentProtocol]],
        batch_size: int,
        train_episodes: int,
        development_episodes: int,
        maximum_batches_per_exposure: int,
        environment_policy: RLPolicyProtocol | None = None,
    ) -> None:
        if (
            min(
                batch_size,
                train_episodes,
                development_episodes,
                maximum_batches_per_exposure,
            )
            < 1
        ):
            raise ValueError("locked ecology data limits must be positive")
        expected_rl = {EcologyFamily.CARTPOLE, EcologyFamily.ACROBOT}
        if set(environment_factories) != expected_rl:
            raise ValueError("locked ecology requires both RL environment factories")
        self.suite = suite
        self.environment_factories = dict(environment_factories)
        self.batch_size = batch_size
        self.train_episodes = train_episodes
        self.development_episodes = development_episodes
        self.maximum_batches_per_exposure = maximum_batches_per_exposure
        self.environment_policy = (
            _RandomEnvironmentPolicy() if environment_policy is None else environment_policy
        )
        self._cache: dict[
            tuple[EcologyFamily, EcologyExposure, int], tuple[EcologyLifetimeBatch, ...]
        ] = {}

    def batches(
        self,
        family: EcologyFamily,
        exposure: EcologyExposure,
        *,
        seed: int,
    ) -> tuple[EcologyLifetimeBatch, ...]:
        if not isinstance(exposure, EcologyExposure):
            raise PermissionError("locked ecology allows only TRAIN or INTERNAL_DEVELOPMENT")
        key = (family, exposure, seed)
        if key not in self._cache:
            self._cache[key] = self._materialize(family, exposure, seed)
        return tuple(batch.clone() for batch in self._cache[key])

    def _materialize(
        self, family: EcologyFamily, exposure: EcologyExposure, seed: int
    ) -> tuple[EcologyLifetimeBatch, ...]:
        supervised = {audit.spec.family: audit for audit in self.suite.supervised}
        if family in supervised:
            dataset = load_allowed_supervised_split(supervised[family], exposure)
            count = min(len(dataset), self.batch_size * self.maximum_batches_per_exposure)
            selected = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[
                :count
            ]
            batches: list[EcologyLifetimeBatch] = []
            for start in range(0, count, self.batch_size):
                indices = selected[start : start + self.batch_size]
                rows = [dataset[int(index.item())] for index in indices]
                batches.append(
                    EcologyLifetimeBatch(
                        family=family,
                        exposure=exposure,
                        observations=torch.stack([row[0] for row in rows]),
                        targets=torch.stack([row[1] for row in rows]),
                        sample_indices=indices,
                        source_sha256=dataset.dataset_sha256,
                    )
                )
            return tuple(batches)

        rl_audits = {audit.spec.family: audit for audit in self.suite.reinforcement_learning}
        audit = rl_audits[family]
        episodes = (
            self.train_episodes if exposure is EcologyExposure.TRAIN else self.development_episodes
        )
        stream = collect_transition_stream(
            self.environment_factories[family],
            self.environment_policy,
            audit.spec,
            exposure=exposure,
            episodes=episodes,
            seed=seed,
        )
        observations: Tensor
        valid: Tensor | None
        if family is EcologyFamily.CARTPOLE:
            observations = stream.observations()
            valid = None
        else:
            observations, valid = stream.sequence_windows()
        targets = torch.tensor([record.action for record in stream.records], dtype=torch.long)
        count = min(len(stream), self.batch_size * self.maximum_batches_per_exposure)
        order = torch.randperm(len(stream), generator=torch.Generator().manual_seed(seed))[:count]
        batches = []
        for start in range(0, count, self.batch_size):
            selected = order[start : start + self.batch_size]
            batches.append(
                EcologyLifetimeBatch(
                    family=family,
                    exposure=exposure,
                    observations=observations.index_select(0, selected),
                    targets=targets.index_select(0, selected),
                    sample_indices=selected,
                    source_sha256=stream.stream_sha256,
                    valid=None if valid is None else valid.index_select(0, selected),
                )
            )
        return tuple(batches)

    def provenance(self) -> Mapping[str, object]:
        return {
            "factory": type(self).__name__,
            "suite": self.suite.to_dict(),
            "batch_size": self.batch_size,
            "train_episodes": self.train_episodes,
            "development_episodes": self.development_episodes,
            "maximum_batches_per_exposure": self.maximum_batches_per_exposure,
            "selection": "SEEDED_PREFIX_OF_SEEDED_PERMUTATION",
            "rl_metric": "INTERNAL_ACTION_PREDICTION_ACCURACY",
            "confirmatory": False,
        }


def build_locked_data_factory(design: LockedEcologyDesign) -> LifetimeDataFactory:
    project_root = design.path.parent.parent
    data_root = (project_root / _string(design.data["data_root_relative"], "data root")).resolve()
    rl_config_root = (
        project_root / _string(design.data["rl_config_root_relative"], "RL config root")
    ).resolve()
    suite = build_retrospective_ecology(
        data_root,
        rl_config_root,
        verify_prepared=cast(bool, design.data["verify_prepared"]),
    )

    def cartpole() -> RLEnvironmentProtocol:
        return cast(RLEnvironmentProtocol, gymnasium.make("CartPole-v1"))

    def acrobot() -> RLEnvironmentProtocol:
        return cast(RLEnvironmentProtocol, gymnasium.make("Acrobot-v1"))

    factory = LockedSubsetLifetimeDataFactory(
        suite,
        environment_factories={
            EcologyFamily.CARTPOLE: cartpole,
            EcologyFamily.ACROBOT: acrobot,
        },
        batch_size=_integer(design.data["batch_size"], "batch size"),
        train_episodes=_integer(design.data["train_episodes"], "train episodes"),
        development_episodes=_integer(design.data["development_episodes"], "development episodes"),
        maximum_batches_per_exposure=_integer(
            design.data["maximum_batches_per_exposure"], "maximum batches"
        ),
    )
    if not isinstance(factory, LifetimeDataFactory):
        raise TypeError("locked ecology factory does not satisfy LifetimeDataFactory")
    return factory


def create_ecology_run_record(
    artifact: EcologyLifetimeArtifact | Mapping[str, object],
    *,
    locked_config_sha256: str,
    source_sha256: str,
) -> dict[str, object]:
    """Wrap one hashed lifetime artifact with immutable design provenance."""

    _validate_sha256(locked_config_sha256, "locked config sha256")
    _validate_sha256(source_sha256, "source sha256")
    payload = (
        artifact.to_dict()
        if isinstance(artifact, EcologyLifetimeArtifact)
        else copy.deepcopy(dict(artifact))
    )
    _validate_lifetime_hash(payload)
    seed = _integer(payload.get("seed"), "lifetime seed")
    controller = LifetimeControllerKind(
        _string(payload.get("controller_kind"), "lifetime controller")
    )
    condition = LineageCondition(
        _string(payload.get("lineage_condition"), "lifetime lineage condition")
    )
    record: dict[str, object] = {
        "schema_version": RUN_RECORD_SCHEMA,
        "evidence_class": EVIDENCE_CLASS,
        "results_observed": True,
        "confirmatory_claims_allowed": False,
        "causal_claims_allowed": False,
        "superiority_claims_allowed": False,
        "locked_config_sha256": locked_config_sha256,
        "source_sha256": source_sha256,
        "identity": {
            "seed": seed,
            "controller": controller.value,
            "lineage_condition": condition.value,
        },
        "lifetime_artifact": payload,
    }
    record["run_payload_sha256"] = _canonical_sha256(record)
    return record


def run_locked_seed(
    *,
    design_path: Path,
    seed: int,
    output_root: Path,
    source_sha256: str,
    acknowledgement: str,
    data_factory: LifetimeDataFactory | None = None,
) -> tuple[Path, ...]:
    """Execute every paired cell for one seed, refusing any existing target."""

    if acknowledgement != ACKNOWLEDGEMENT:
        raise PermissionError("explicit retrospective non-confirmatory acknowledgement required")
    design = load_locked_ecology_design(design_path)
    if seed not in design.seeds:
        raise EcologyAnalysisError("requested seed is outside the locked ecology design")
    _validate_sha256(source_sha256, "source sha256")
    root = output_root.resolve()
    targets = tuple(root / _run_filename(seed, cell) for cell in design.cells)
    existing = tuple(path for path in targets if path.exists())
    if existing:
        raise FileExistsError(f"locked ecology run target already exists: {existing[0]}")
    root.mkdir(parents=True, exist_ok=True)
    factory = build_locked_data_factory(design) if data_factory is None else data_factory
    written: list[Path] = []
    for cell, target in zip(design.cells, targets, strict=True):
        artifact = run_ecology_lifetimes(
            seed=seed,
            lineage_condition=cell.lineage_condition,
            controller_kind=cell.controller,
            data_factory=factory,
            config=design.runner_config,
        )
        record = create_ecology_run_record(
            artifact,
            locked_config_sha256=design.config_sha256,
            source_sha256=source_sha256,
        )
        _write_json_exclusive(target, record)
        written.append(target)
    return tuple(written)


@dataclass(frozen=True, slots=True)
class ParsedEcologyRun:
    path: Path
    file_sha256: str
    record_sha256: str
    seed: int
    cell: EcologyCell
    source_sha256: str
    config_sha256: str
    artifact: dict[str, Any]
    outcomes: dict[str, dict[str, float | None]]
    resources: dict[str, dict[str, float | None]]
    pairing_sha256: str


def _life_zero_donor_components(run: ParsedEcologyRun) -> dict[str, str | None]:
    """Return the lineage state produced before any cross-life intervention."""

    lives = _mapping_list(run.artifact.get("lives"), "lives")
    if not lives:
        raise EcologyAnalysisError("lifetime artifact contains no life-zero donor")
    life_zero = lives[0]

    def component(name: str, label: str) -> str:
        value = _string(life_zero.get(name), label)
        _validate_sha256(value, label)
        return value

    ppo_value = life_zero.get("ppo_state_sha256")
    ppo_sha256: str | None = None
    if ppo_value is not None:
        ppo_sha256 = _string(ppo_value, "life-zero PPO lineage sha256")
        _validate_sha256(ppo_sha256, "life-zero PPO lineage sha256")
    return {
        "lineage_bundle_sha256": component(
            "lineage_bundle_sha256", "life-zero lineage bundle sha256"
        ),
        "genome_after_sha256": component(
            "genome_after_sha256", "life-zero genome sha256"
        ),
        "controller_after_sha256": component(
            "controller_after_sha256", "life-zero controller sha256"
        ),
        "regulatory_dna_sha256": component(
            "regulatory_dna_sha256", "life-zero regulatory DNA sha256"
        ),
        "ppo_state_sha256": ppo_sha256,
    }


def analyze_ecology_lifetimes(
    root: Path,
    *,
    locked_config_path: Path,
    output_path: Path | None = None,
) -> dict[str, object]:
    """Validate the full grid and produce deterministic paired summaries."""

    design = load_locked_ecology_design(locked_config_path)
    paths = tuple(sorted(root.resolve().glob("seed_*__*.json")))
    if not paths:
        raise EcologyAnalysisError(f"no ecology lifetime records under {root.resolve()}")
    runs = tuple(_parse_run(path, design) for path in paths)
    by_key: dict[tuple[int, EcologyCell], ParsedEcologyRun] = {}
    for run in runs:
        key = (run.seed, run.cell)
        if key in by_key:
            raise EcologyAnalysisError(
                f"duplicate ecology lifetime run: {run.seed}/{run.cell.label}"
            )
        by_key[key] = run
    expected = {(seed, cell) for seed in design.seeds for cell in design.cells}
    if set(by_key) != expected:
        missing = sorted(f"{seed}/{cell.label}" for seed, cell in expected - set(by_key))
        unexpected = sorted(f"{seed}/{cell.label}" for seed, cell in set(by_key) - expected)
        raise EcologyAnalysisError(
            f"ecology design is incomplete or unexpected; missing={missing}; unexpected={unexpected}"
        )
    source_hashes = {run.source_sha256 for run in runs}
    config_hashes = {run.config_sha256 for run in runs}
    if source_hashes == set() or len(source_hashes) != 1:
        raise EcologyAnalysisError("ecology records do not share one source snapshot")
    if config_hashes != {design.config_sha256}:
        raise EcologyAnalysisError("ecology records differ from the locked config hash")

    pairing_by_seed: dict[str, str] = {}
    for seed in design.seeds:
        pairing = {by_key[(seed, cell)].pairing_sha256 for cell in design.cells}
        if len(pairing) != 1:
            raise EcologyAnalysisError(f"data/order pairing differs across cells for seed {seed}")
        pairing_by_seed[str(seed)] = next(iter(pairing))

    life_zero_donor_components: dict[str, dict[str, str | None]] = {}
    for seed in design.seeds:
        for controller in design.controllers:
            paired_runs = [
                by_key[(seed, EcologyCell(controller, lineage_condition))]
                for lineage_condition in design.lineage_conditions
            ]
            reference = _life_zero_donor_components(paired_runs[0])
            if any(
                _life_zero_donor_components(run) != reference
                for run in paired_runs[1:]
            ):
                raise EcologyAnalysisError(
                    "life-zero donor state differs across lineage conditions for "
                    f"seed {seed}, controller {controller.value}"
                )
            life_zero_donor_components[f"{seed}__{controller.value}"] = reference

    condition_summaries: dict[str, object] = {}
    retention_trajectories: dict[str, object] = {}
    for cell in design.cells:
        cell_runs = {seed: by_key[(seed, cell)] for seed in design.seeds}
        condition_summaries[cell.label] = {
            "identity": cell.to_dict(),
            "outcomes": {
                metric: _nested_summary(
                    {seed: run.outcomes[metric] for seed, run in cell_runs.items()},
                    minimum_inference_seeds=design.minimum_inference_seeds,
                )
                for metric in _OUTCOME_METRICS
            },
            "resources": {
                metric: _nested_summary(
                    {seed: run.resources[metric] for seed, run in cell_runs.items()},
                    minimum_inference_seeds=design.minimum_inference_seeds,
                )
                for metric in _RESOURCE_METRICS
            },
        }
        retention_trajectories[cell.label] = _retention_trajectory(
            tuple(run.artifact for run in cell_runs.values()), design.families
        )

    contrast_results: dict[str, object] = {}
    for contrast_index, contrast in enumerate(design.primary_contrasts):
        metrics: dict[str, object] = {}
        for metric_index, metric in enumerate(_OUTCOME_METRICS):
            left = {seed: by_key[(seed, contrast.left)].outcomes[metric] for seed in design.seeds}
            right = {seed: by_key[(seed, contrast.right)].outcomes[metric] for seed in design.seeds}
            metrics[metric] = paired_hierarchical_bootstrap(
                left,
                right,
                bootstrap_replicates=design.bootstrap_replicates,
                bootstrap_seed=(
                    design.bootstrap_seed + contrast_index * len(_OUTCOME_METRICS) + metric_index
                ),
                minimum_inference_seeds=design.minimum_inference_seeds,
            )
        contrast_results[contrast.contrast_id] = {
            "left": contrast.left.to_dict(),
            "right": contrast.right.to_dict(),
            "metrics": metrics,
        }

    result: dict[str, object] = {
        "schema_version": ANALYSIS_SCHEMA,
        "phase": "5-SOL.1-ECOLOGY-LIFETIMES",
        "status": "LOCKED_RETROSPECTIVE_INTERNAL_DEVELOPMENT_ANALYSIS",
        "evidence_class": EVIDENCE_CLASS,
        "results_observed": True,
        "confirmatory_claims_allowed": False,
        "causal_claims_allowed": False,
        "superiority_claims_allowed": False,
        "campaign_claims_allowed": False,
        "validation_exposed": False,
        "sealed_test_exposed": False,
        "design_complete": True,
        "statistical_unit": "SEED",
        "family_unit_nested_within_seed": True,
        "seeds": list(design.seeds),
        "families": [family.value for family in design.families],
        "controllers": [controller.value for controller in design.controllers],
        "lineage_conditions": [condition.value for condition in design.lineage_conditions],
        "observed_runs": len(runs),
        "expected_runs": design.expected_runs,
        "locked_config_sha256": design.config_sha256,
        "source_sha256": next(iter(source_hashes)),
        "lineage_bundle_schema": LINEAGE_SCHEMA,
        "ppo_state_in_lineage": True,
        "pairing_sha256_by_seed": pairing_by_seed,
        "life_zero_donor_components_by_seed_controller": life_zero_donor_components,
        "integrity": {
            "six_family_williams_exact": True,
            "data_order_hashes_paired_within_seed": True,
            "life_zero_donor_state_exact_across_lineage_conditions": True,
            "fresh_phenotype_body_optimizer_memory_every_life": True,
            "lineage_v3_hash_chain_exact": True,
            "frozen_evaluations_hash_invariant": True,
            "retention_null_pattern_exact": True,
            "resources_finite_nonnegative": True,
        },
        "condition_summaries": condition_summaries,
        "retention_trajectories": retention_trajectories,
        "paired_contrasts": contrast_results,
        "bootstrap": {
            "method": "PAIRED_HIERARCHICAL_SEED_THEN_FAMILY_PERCENTILE",
            "replicates": design.bootstrap_replicates,
            "base_seed": design.bootstrap_seed,
            "minimum_seeds_for_non_underpowered_label": design.minimum_inference_seeds,
            "null_imputed": False,
        },
        "record_manifest": [
            {
                "file": run.path.name,
                "file_sha256": run.file_sha256,
                "run_payload_sha256": run.record_sha256,
            }
            for run in runs
        ],
        "allowed_interpretation": ["DESCRIPTIVE", "HYPOTHESIS_GENERATING"],
        "prohibited_interpretation": ["CONFIRMATORY", "CAUSAL", "SUPERIORITY"],
    }
    result["analysis_payload_sha256"] = _canonical_sha256(result)
    if output_path is not None:
        _write_json_exclusive(output_path.resolve(), result)
    return result


def paired_hierarchical_bootstrap(
    left: Mapping[int, Mapping[str, float | None]],
    right: Mapping[int, Mapping[str, float | None]],
    *,
    bootstrap_replicates: int,
    bootstrap_seed: int,
    minimum_inference_seeds: int = 6,
) -> dict[str, object]:
    """Pair first, then resample seed clusters and families within each seed."""

    if bootstrap_replicates < MINIMUM_BOOTSTRAP_REPLICATES:
        raise ValueError("hierarchical bootstrap requires at least 100 replicates")
    if bootstrap_seed < 0 or minimum_inference_seeds < 1:
        raise ValueError("bootstrap seed/threshold is invalid")
    if set(left) != set(right) or not left:
        raise EcologyAnalysisError("paired bootstrap requires the same non-empty seed set")
    paired: dict[int, tuple[float, ...]] = {}
    null_pairs = 0
    for seed in sorted(left):
        if set(left[seed]) != set(right[seed]):
            raise EcologyAnalysisError(f"paired family registry differs for seed {seed}")
        differences: list[float] = []
        for family in sorted(left[seed]):
            left_value = left[seed][family]
            right_value = right[seed][family]
            if left_value is None or right_value is None:
                null_pairs += 1
                continue
            difference = left_value - right_value
            if not math.isfinite(difference):
                raise EcologyAnalysisError("paired bootstrap received a non-finite value")
            differences.append(difference)
        if differences:
            paired[seed] = tuple(differences)
    if not paired:
        raise EcologyAnalysisError("paired bootstrap has no jointly observed measurements")
    seed_means = tuple(statistics.mean(values) for values in paired.values())
    point_estimate = statistics.mean(seed_means)
    generator = np.random.default_rng(bootstrap_seed)
    seed_ids = tuple(paired)
    draws = np.empty(bootstrap_replicates, dtype=np.float64)
    for replicate in range(bootstrap_replicates):
        selected_seeds = generator.choice(len(seed_ids), size=len(seed_ids), replace=True)
        selected_seed_means: list[float] = []
        for seed_index in selected_seeds:
            values = np.asarray(paired[seed_ids[int(seed_index)]], dtype=np.float64)
            selected_seed_means.append(
                float(generator.choice(values, size=len(values), replace=True).mean())
            )
        draws[replicate] = statistics.mean(selected_seed_means)
    return {
        "estimate": point_estimate,
        "ci95_low": float(np.percentile(draws, 2.5)),
        "ci95_high": float(np.percentile(draws, 97.5)),
        "n_seeds": len(paired),
        "n_paired_family_observations": sum(len(values) for values in paired.values()),
        "n_null_pairs_excluded": null_pairs,
        "status": ("ESTIMATED" if len(paired) >= minimum_inference_seeds else "PILOT_UNDERPOWERED"),
        "paired_before_resampling": True,
        "hierarchy": ["SEED", "FAMILY_WITHIN_SEED"],
        "null_imputed": False,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_seed": bootstrap_seed,
    }


def _parse_run(path: Path, design: LockedEcologyDesign) -> ParsedEcologyRun:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EcologyAnalysisError(f"invalid ecology record {path}: {error}") from error
    record = dict(_mapping(raw, f"ecology record {path.name}"))
    expected = {
        "schema_version",
        "evidence_class",
        "results_observed",
        "confirmatory_claims_allowed",
        "causal_claims_allowed",
        "superiority_claims_allowed",
        "locked_config_sha256",
        "source_sha256",
        "identity",
        "lifetime_artifact",
        "run_payload_sha256",
    }
    if set(record) != expected:
        raise EcologyAnalysisError(_key_mismatch("ecology record", expected, set(record)))
    if (
        record["schema_version"] != RUN_RECORD_SCHEMA
        or record["evidence_class"] != EVIDENCE_CLASS
        or record["results_observed"] is not True
        or record["confirmatory_claims_allowed"] is not False
        or record["causal_claims_allowed"] is not False
        or record["superiority_claims_allowed"] is not False
    ):
        raise EcologyAnalysisError(f"invalid evidence flags in {path.name}")
    stored_record_sha = _string(record["run_payload_sha256"], "run payload sha256")
    _validate_sha256(stored_record_sha, "run payload sha256")
    without_hash = dict(record)
    del without_hash["run_payload_sha256"]
    if _canonical_sha256(without_hash) != stored_record_sha:
        raise EcologyAnalysisError(f"run payload hash mismatch: {path.name}")
    config_sha = _string(record["locked_config_sha256"], "locked config sha256")
    source_sha = _string(record["source_sha256"], "source sha256")
    _validate_sha256(config_sha, "locked config sha256")
    _validate_sha256(source_sha, "source sha256")
    if config_sha != design.config_sha256:
        raise EcologyAnalysisError(f"record does not use locked config: {path.name}")
    identity = _mapping(record["identity"], "ecology identity")
    if set(identity) != {"seed", "controller", "lineage_condition"}:
        raise EcologyAnalysisError("ecology identity keys mismatch")
    seed = _integer(identity["seed"], "ecology identity seed")
    cell = EcologyCell(
        LifetimeControllerKind(_string(identity["controller"], "ecology controller")),
        LineageCondition(_string(identity["lineage_condition"], "ecology lineage condition")),
    )
    expected_name = _run_filename(seed, cell)
    if path.name != expected_name:
        raise EcologyAnalysisError(f"record filename/identity mismatch: {path.name}")
    artifact = dict(_mapping(record["lifetime_artifact"], "lifetime artifact"))
    _validate_lifetime_hash(artifact)
    outcomes, resources, pairing_sha = _validate_lifetime_artifact(
        artifact, seed=seed, cell=cell, design=design
    )
    return ParsedEcologyRun(
        path=path.resolve(),
        file_sha256=_file_sha256(path),
        record_sha256=stored_record_sha,
        seed=seed,
        cell=cell,
        source_sha256=source_sha,
        config_sha256=config_sha,
        artifact=artifact,
        outcomes=outcomes,
        resources=resources,
        pairing_sha256=pairing_sha,
    )


def _validate_lifetime_artifact(
    artifact: Mapping[str, object],
    *,
    seed: int,
    cell: EcologyCell,
    design: LockedEcologyDesign,
) -> tuple[
    dict[str, dict[str, float | None]],
    dict[str, dict[str, float | None]],
    str,
]:
    if (
        artifact.get("schema") != LIFETIME_RUN_SCHEMA
        or artifact.get("status") != "RETROSPECTIVE_INTERNAL_DEVELOPMENT_ONLY"
        or artifact.get("seed") != seed
        or artifact.get("controller_kind") != cell.controller.value
        or artifact.get("lineage_condition") != cell.lineage_condition.value
    ):
        raise EcologyAnalysisError("lifetime artifact identity/header mismatch")
    if artifact.get("config") != design.runner_config_payload:
        raise EcologyAnalysisError("lifetime artifact runner config differs from locked design")
    if (
        artifact.get("confirmatory") is not False
        or artifact.get("confirmatory_claims_prohibited") is not True
        or artifact.get("validation_exposed") is not False
        or artifact.get("sealed_test_exposed") is not False
        or artifact.get("lineage_bundle_schema") != LINEAGE_SCHEMA
        or artifact.get("ppo_state_in_lineage") is not True
        or artifact.get("ppo_optimizer_slots_in_lineage") is not False
        or artifact.get("ppo_recurrent_hidden_in_lineage") is not False
        or artifact.get("calendar_feature_disabled") is not True
    ):
        raise EcologyAnalysisError("lifetime artifact safety/lineage flags are invalid")
    expected_schedule = counterbalanced_schedule(seed % len(EcologyFamily))
    if artifact.get("schedule") != expected_schedule.to_dict():
        raise EcologyAnalysisError("lifetime artifact differs from its Williams row")
    if artifact.get("schedule_sha256") != expected_schedule.sha256():
        raise EcologyAnalysisError("lifetime Williams schedule hash mismatch")
    lives = _mapping_list(artifact.get("lives"), "lives")
    if len(lives) != len(EcologyFamily):
        raise EcologyAnalysisError("lifetime artifact must contain six lives")
    family_order = expected_schedule.family_order
    outcomes: dict[str, dict[str, float | None]] = {metric: {} for metric in _OUTCOME_METRICS}
    resources: dict[str, dict[str, float | None]] = {metric: {} for metric in _RESOURCE_METRICS}
    previous_lineage_sha: str | None = None
    paired_seed_payload: list[object] = []
    for life_index, (life, family) in enumerate(zip(lives, family_order, strict=True)):
        if (
            life.get("life_index") != life_index
            or life.get("family") != family.value
            or life.get("requested_lineage_condition") != cell.lineage_condition.value
        ):
            raise EcologyAnalysisError("lifetime life index/family/condition mismatch")
        paired_seeds = _mapping(life.get("paired_seeds"), "paired life seeds")
        if life.get("controller_construction_seed") != paired_seeds.get(
            "controller_initialization"
        ):
            raise EcologyAnalysisError("controller construction seed is not paired")
        paired_seed_payload.append(dict(paired_seeds))
        for freshness in (
            "interface_fresh",
            "body_fresh",
            "optimizer_fresh",
            "episodic_memory_fresh",
            "bundle_excludes_adapter_head_body_optimizer_memory",
            "calendar_feature_disabled",
        ):
            if life.get(freshness) is not True:
                raise EcologyAnalysisError(f"freshness invariant failed: {freshness}")
        inherited = life.get("inherited_components")
        if not isinstance(inherited, list) or not all(
            isinstance(component, str) for component in inherited
        ):
            raise EcologyAnalysisError("inherited component registry must be a string list")
        expected_inherited = () if life_index == 0 else _expected_inherited_components(cell)
        if tuple(cast(list[str], inherited)) != expected_inherited:
            raise EcologyAnalysisError("inherited components differ from the selected cell")
        lineage_sha = _string(life.get("lineage_bundle_sha256"), "lineage bundle sha256")
        _validate_sha256(lineage_sha, "lineage bundle sha256")
        for component_name, component_label in (
            ("genome_after_sha256", "genome after sha256"),
            ("controller_after_sha256", "controller after sha256"),
            ("regulatory_dna_sha256", "regulatory DNA sha256"),
        ):
            component_sha = _string(life.get(component_name), component_label)
            _validate_sha256(component_sha, component_label)
        if life.get("lineage_parent_sha256") != previous_lineage_sha:
            raise EcologyAnalysisError("lineage v3 parent hash chain is broken")
        previous_lineage_sha = lineage_sha
        if life.get("lineage_schema") != LINEAGE_SCHEMA:
            raise EcologyAnalysisError("life does not declare lineage v3")
        has_ppo = cell.controller is LifetimeControllerKind.MASKED_RECURRENT_PPO
        if life.get("ppo_state_in_lineage") is not has_ppo:
            raise EcologyAnalysisError("life PPO lineage presence differs from controller kind")
        ppo_sha = life.get("ppo_state_sha256")
        if has_ppo:
            _validate_sha256(_string(ppo_sha, "PPO lineage sha256"), "PPO lineage sha256")
        elif ppo_sha is not None:
            raise EcologyAnalysisError("non-PPO life contains a PPO lineage hash")
        if (
            life.get("ppo_optimizer_slots_in_lineage") is not False
            or life.get("ppo_recurrent_hidden_in_lineage") is not False
        ):
            raise EcologyAnalysisError("fresh PPO runtime state entered lineage")
        for evaluation_name in (
            "initial_internal_evaluation",
            "final_internal_evaluation",
        ):
            evaluation = _mapping(life.get(evaluation_name), evaluation_name)
            if (
                evaluation.get("hash_invariant") is not True
                or evaluation.get("policy_frozen") is not True
                or evaluation.get("memory_writes_committed") is not False
                or evaluation.get("confirmatory") is not False
            ):
                raise EcologyAnalysisError("frozen internal evaluation invariant failed")
        recovery = _mapping(life.get("fresh_body_recovery"), "fresh body recovery")
        if (
            recovery.get("optimizer_slots_fresh") is not True
            or recovery.get("genome_controller_regulatory_frozen") is not True
            or recovery.get("confirmatory") is not False
        ):
            raise EcologyAnalysisError("fresh-body recovery invariant failed")
        actions = _mapping_list(life.get("structural_actions"), "structural actions")
        for action in actions:
            deployed = _string(action.get("deployed_action"), "deployed structural action")
            legal = action.get("legal_actions")
            if not isinstance(legal, list) or deployed not in legal:
                raise EcologyAnalysisError("a structural action was not ABI-legal")
            if action.get("calendar_feature_value") != 0.0:
                raise EcologyAnalysisError("calendar information entered controller observations")
        resource = _mapping(life.get("resources"), "life resources")
        if resource.get("wall_clock_used_for_claims") is not False:
            raise EcologyAnalysisError("wall clock cannot be used for ecology claims")
        for metric in _RESOURCE_METRICS:
            value = _number(resource.get(metric), f"resources.{metric}")
            if value < 0.0:
                raise EcologyAnalysisError("resource measurements cannot be negative")
            resources[metric][family.value] = value
        outcomes["acquisition_delta"][family.value] = _number(
            life.get("acquisition_delta"), "acquisition delta"
        )
        final_evaluation = _mapping(
            life.get("final_internal_evaluation"), "final internal evaluation"
        )
        outcomes["final_internal_score"][family.value] = _number(
            final_evaluation.get("score"), "final internal score"
        )
        outcomes["fresh_body_recovery_delta"][family.value] = _number(
            recovery.get("score_delta"), "fresh-body recovery delta"
        )

    retention = _mapping_list(artifact.get("retention_matrix"), "retention matrix")
    if len(retention) != len(EcologyFamily):
        raise EcologyAnalysisError("retention matrix must have one row after each life")
    for after_life, row in enumerate(retention):
        if row.get("after_life") != after_life or row.get("hash_invariant") is not True:
            raise EcologyAnalysisError("retention row hash/index invariant failed")
        scores = _mapping(row.get("scores"), "retention scores")
        if set(scores) != {family.value for family in EcologyFamily}:
            raise EcologyAnalysisError("retention family registry mismatch")
        observed = {family.value for family in family_order[: after_life + 1]}
        for family_name, raw_score in scores.items():
            if family_name in observed:
                _number(raw_score, "observed retention score")
            elif raw_score is not None:
                raise EcologyAnalysisError("future retention null was imputed")
    final_scores = _mapping(retention[-1].get("scores"), "final retention scores")
    outcomes["final_retention_score"] = {
        family.value: _number(final_scores[family.value], "final retention score")
        for family in EcologyFamily
    }

    ledger = _mapping_list(artifact.get("exposure_ledger"), "exposure ledger")
    ledger_pairing: list[object] = []
    for entry in ledger:
        if (
            entry.get("exposure") not in {exposure.value for exposure in EcologyExposure}
            or entry.get("validation_exposed") is not False
            or entry.get("sealed_test_exposed") is not False
        ):
            raise EcologyAnalysisError("forbidden ecology exposure appears in ledger")
        ledger_pairing.append(
            {
                name: entry.get(name)
                for name in (
                    "life_index",
                    "family",
                    "purpose",
                    "exposure",
                    "paired_seed",
                    "batches",
                    "examples",
                    "sample_order_sha256",
                    "source_sha256",
                )
            }
        )
    pairing_sha = _canonical_sha256(
        {
            "schedule": expected_schedule.to_dict(),
            "paired_life_seeds": paired_seed_payload,
            "exposure_ledger": ledger_pairing,
        }
    )
    return outcomes, resources, pairing_sha


def _expected_inherited_components(cell: EcologyCell) -> tuple[str, ...]:
    genome = ("SKILL_WEIGHTS", "PROTOTYPES", "GENES", "REGULATION")
    controller = {
        LifetimeControllerKind.NOOP_SAFE: (),
        LifetimeControllerKind.FIXED_DNA: (),
        LifetimeControllerKind.CAUSAL_BANDIT: ("BANDIT",),
        LifetimeControllerKind.DISCRETE_CQL: ("CQL", "REPLAY"),
        LifetimeControllerKind.MASKED_RECURRENT_PPO: ("PPO",),
    }[cell.controller]
    if cell.lineage_condition is LineageCondition.RESET:
        return ()
    if cell.lineage_condition is LineageCondition.GENOME_ONLY:
        return genome
    if cell.lineage_condition is LineageCondition.CONTROLLER_ONLY:
        return controller
    if cell.lineage_condition is LineageCondition.FULL:
        if cell.controller is LifetimeControllerKind.MASKED_RECURRENT_PPO:
            return (*genome, "REGULATORY_DNA", *controller)
        return (*genome, *controller, "REGULATORY_DNA")
    raise EcologyAnalysisError("unsupported lineage condition in ecology design")


def _nested_summary(
    values_by_seed: Mapping[int, Mapping[str, float | None]],
    *,
    minimum_inference_seeds: int,
) -> dict[str, object]:
    seed_means: list[float] = []
    observed = 0
    nulls = 0
    for values in values_by_seed.values():
        finite = [value for value in values.values() if value is not None]
        nulls += len(values) - len(finite)
        if finite:
            if any(not math.isfinite(value) for value in finite):
                raise EcologyAnalysisError("summary contains a non-finite measurement")
            seed_means.append(statistics.mean(finite))
            observed += len(finite)
    if not seed_means:
        return {
            "n_seeds": 0,
            "n_observed_family_values": 0,
            "n_null_family_values": nulls,
            "mean_of_seed_means": None,
            "median_of_seed_means": None,
            "sample_sd_of_seed_means": None,
            "status": "NO_OBSERVATIONS",
            "null_imputed": False,
        }
    return {
        "n_seeds": len(seed_means),
        "n_observed_family_values": observed,
        "n_null_family_values": nulls,
        "mean_of_seed_means": statistics.mean(seed_means),
        "median_of_seed_means": statistics.median(seed_means),
        "sample_sd_of_seed_means": (statistics.stdev(seed_means) if len(seed_means) > 1 else 0.0),
        "status": (
            "ESTIMATED" if len(seed_means) >= minimum_inference_seeds else "PILOT_UNDERPOWERED"
        ),
        "null_imputed": False,
    }


def _retention_trajectory(
    artifacts: Sequence[Mapping[str, Any]], families: Sequence[EcologyFamily]
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for after_life in range(len(families)):
        values: list[float] = []
        nulls = 0
        for artifact in artifacts:
            retention = cast(list[Mapping[str, Any]], artifact["retention_matrix"])
            scores = cast(Mapping[str, object], retention[after_life]["scores"])
            for family in families:
                raw = scores[family.value]
                if raw is None:
                    nulls += 1
                else:
                    values.append(_number(raw, "retention trajectory score"))
        rows.append(
            {
                "after_life": after_life,
                "n_observed": len(values),
                "n_null": nulls,
                "mean_observed": statistics.mean(values) if values else None,
                "null_imputed": False,
            }
        )
    return {"rows": rows, "triangular_nulls_preserved": True, "null_imputed": False}


def _validate_lifetime_hash(payload: Mapping[str, object]) -> None:
    stored = _string(payload.get("artifact_sha256"), "lifetime artifact sha256")
    _validate_sha256(stored, "lifetime artifact sha256")
    without_hash = dict(payload)
    del without_hash["artifact_sha256"]
    if _canonical_sha256(without_hash) != stored:
        raise EcologyAnalysisError("lifetime artifact hash mismatch")


def _run_filename(seed: int, cell: EcologyCell) -> str:
    return f"seed_{seed}__{cell.lineage_condition.value}__{cell.controller.value}.json"


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_exclusive(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = f"{json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)}\n"
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}") from None
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise EcologyAnalysisError(f"{label} must be a string-keyed object")
    return cast(Mapping[str, Any], value)


def _mapping_list(value: object, label: str) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        raise EcologyAnalysisError(f"{label} must be a list")
    return [_mapping(item, f"{label} item") for item in value]


def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise EcologyAnalysisError(f"{label} must be a string")
    return value


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EcologyAnalysisError(f"{label} must be an integer")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EcologyAnalysisError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise EcologyAnalysisError(f"{label} must be finite")
    return result


def _unique_integer_tuple(value: object, label: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise EcologyAnalysisError(f"{label} must be a list")
    result = tuple(_integer(item, label) for item in value)
    if not result or len(result) != len(set(result)) or tuple(sorted(result)) != result:
        raise EcologyAnalysisError(f"{label} must be sorted, non-empty and unique")
    if any(item < 0 for item in result):
        raise EcologyAnalysisError(f"{label} cannot contain negative values")
    return result


def _unique_string_tuple(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise EcologyAnalysisError(f"{label} must be a list")
    result = tuple(_string(item, label) for item in value)
    if not result or len(result) != len(set(result)) or any(not item for item in result):
        raise EcologyAnalysisError(f"{label} must be non-empty and unique")
    return result


def _validate_sha256(value: str, label: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise EcologyAnalysisError(f"{label} must be lowercase SHA-256")


def _key_mismatch(label: str, expected: set[str], observed: set[str]) -> str:
    return (
        f"{label} keys mismatch; missing={sorted(expected - observed)}; "
        f"unexpected={sorted(observed - expected)}"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run-locked-seed")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--output-root", type=Path, required=True)
    run.add_argument("--source-sha256", required=True)
    run.add_argument("--acknowledge", required=True)
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--config", type=Path, required=True)
    analyze.add_argument("--artifacts-root", type=Path, required=True)
    analyze.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "run-locked-seed":
        run_locked_seed(
            design_path=cast(Path, arguments.config),
            seed=cast(int, arguments.seed),
            output_root=cast(Path, arguments.output_root),
            source_sha256=cast(str, arguments.source_sha256),
            acknowledgement=cast(str, arguments.acknowledge),
        )
        return 0
    if arguments.command == "analyze":
        analyze_ecology_lifetimes(
            cast(Path, arguments.artifacts_root),
            locked_config_path=cast(Path, arguments.config),
            output_path=cast(Path, arguments.output),
        )
        return 0
    raise AssertionError("unreachable ecology analysis command")


if __name__ == "__main__":
    raise SystemExit(main())
