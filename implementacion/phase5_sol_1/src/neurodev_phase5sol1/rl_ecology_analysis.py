"""Strict retrospective analysis for the locked real-RL ecology replication."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np

from .contracts import SkillABI, SkillKind
from .ecology import (
    RL_INTERNAL_DEVELOPMENT_SEED_OFFSET,
    EcologyFamily,
    reference_rl_specs,
)
from .rl_ecology_pilot import (
    RL_ECOLOGY_ARTIFACT_STATUS,
    RL_ECOLOGY_RUN_SCHEMA,
    RLEcologyCondition,
    RLEcologyPilotConfig,
    RLInheritanceCondition,
    counterbalanced_rl_order,
)

REPLICATION_CONFIG_SCHEMA: Final = "phase5-sol1-rl-ecology-replication-config-v1"
REPLICATION_ANALYSIS_SCHEMA: Final = "phase5-sol1-rl-ecology-replication-analysis-v1"
LOCKED_REPLICATION_CONFIG_SHA256: Final = (
    "30464528f2692e3aa9fb1faed42eb55af18d30e3bb21c220a00a0bf4b19d5fc0"
)
LOCKED_CONFIG_RELATIVE_PATH: Final = Path(
    "phase5_sol_1/configs/rl_ecology_replication_v1.json"
)
_RUN_TOP_LEVEL_KEYS: Final = {
    "schema",
    "status",
    "confirmatory",
    "seed",
    "condition",
    "inheritance_condition",
    "counterbalance",
    "config",
    "config_sha256",
    "implementation_source_sha256",
    "matched_work_contract",
    "lives",
    "totals",
    "environment_action_controller",
    "outer_ppo_scope",
    "online_environment_interactions",
    "action_imitation_objective",
    "replay_fresh_per_life",
    "target_network_fresh_per_life",
    "optimizer_fresh_per_life",
    "ppo_optimizer_slots_in_lineage",
    "ppo_recurrent_hidden_in_lineage",
    "seed_namespace",
    "validation_access",
    "sealed_test_access",
    "artifact_sha256",
}
_LIFE_REQUIRED_KEYS: Final = {
    "life_index",
    "family",
    "environment_id",
    "layout",
    "exposure",
    "condition",
    "inheritance",
    "seeds",
    "seed_registry_sha256",
    "source",
    "environment_type",
    "environment_action_controller",
    "structural_controller_environment_action_access",
    "training",
    "evaluation",
    "structural",
    "resources",
    "genome_final_sha256",
    "regulatory_dna_final_sha256",
    "sealed_evaluation_access",
    "validation_or_test_seed_used",
}
_RUN_NAME = re.compile(
    r"^(?P<seed>[0-9]+)_(?P<condition>[A-Z_]+)_(?P<inheritance>FULL|RESET)\.json$"
)


class RLEcologyAnalysisError(ValueError):
    """A replication artifact or design invariant failed closed."""


JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


def _json_primitive(value: object, *, label: str = "payload") -> JsonValue:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RLEcologyAnalysisError(f"{label} contains a non-finite float")
        return value
    if isinstance(value, Mapping):
        output: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise RLEcologyAnalysisError(f"{label} contains a non-string key")
            output[key] = _json_primitive(item, label=label)
        return output
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_primitive(item, label=label) for item in value]
    raise RLEcologyAnalysisError(f"{label} contains {type(value).__name__}, not JSON")


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        _json_primitive(value),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise RLEcologyAnalysisError(f"{label} must be a lowercase SHA256")
    return value


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise RLEcologyAnalysisError(f"{label} must be an object")
    return value


def _sequence(value: object, label: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise RLEcologyAnalysisError(f"{label} must be an array")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise RLEcologyAnalysisError(f"{label} must be a non-empty string")
    return value


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RLEcologyAnalysisError(f"{label} must be an integer >= {minimum}")
    return value


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RLEcologyAnalysisError(f"{label} must be numeric")
    selected = float(value)
    if not math.isfinite(selected):
        raise RLEcologyAnalysisError(f"{label} must be finite")
    return selected


def _false(value: object, label: str) -> None:
    if value is not False:
        raise RLEcologyAnalysisError(f"{label} must be false")


def _true(value: object, label: str) -> None:
    if value is not True:
        raise RLEcologyAnalysisError(f"{label} must be true")


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise RLEcologyAnalysisError(
            f"{label} keys mismatch; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _required_keys(value: Mapping[str, Any], required: set[str], label: str) -> None:
    missing = required - set(value)
    if missing:
        raise RLEcologyAnalysisError(f"{label} misses required keys {sorted(missing)}")


def _object_without_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RLEcologyAnalysisError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle, object_pairs_hook=_object_without_duplicates)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RLEcologyAnalysisError(f"cannot read {path}: {error}") from error
    return _mapping(payload, str(path))


@dataclass(frozen=True, slots=True)
class LockedRLReplicationConfig:
    path: Path
    file_sha256: str
    payload: Mapping[str, Any]
    seeds: tuple[int, ...]
    conditions: tuple[RLEcologyCondition, ...]
    inheritances: tuple[RLInheritanceCondition, ...]
    pilot_config: RLEcologyPilotConfig
    bootstrap_resamples: int
    bootstrap_seed: int
    minimum_seeds: int

    @property
    def expected_cells(self) -> tuple[tuple[int, RLEcologyCondition, RLInheritanceCondition], ...]:
        return tuple(
            (seed, condition, inheritance)
            for seed in self.seeds
            for condition in self.conditions
            for inheritance in self.inheritances
        )

    @property
    def artifact_config(self) -> dict[str, JsonValue]:
        return self.pilot_config.to_dict()

    @property
    def artifact_config_sha256(self) -> str:
        return _canonical_sha256(self.artifact_config)

    def artifact_name(
        self,
        seed: int,
        condition: RLEcologyCondition,
        inheritance: RLInheritanceCondition,
    ) -> str:
        return f"{seed}_{condition.value}_{inheritance.value}.json"


@dataclass(frozen=True, slots=True)
class ValidatedRLRun:
    path: Path
    artifact_sha256: str
    seed: int
    condition: RLEcologyCondition
    inheritance: RLInheritanceCondition
    family_order: tuple[EcologyFamily, EcologyFamily]
    lives: tuple[Mapping[str, Any], Mapping[str, Any]]
    implementation_source_sha256: str

    @property
    def cell(self) -> tuple[int, RLEcologyCondition, RLInheritanceCondition]:
        return self.seed, self.condition, self.inheritance


@dataclass(frozen=True, slots=True)
class ValidatedRLEcologyDesign:
    config: LockedRLReplicationConfig
    runs: tuple[ValidatedRLRun, ...]
    design_sha256: str
    first_life_donor_components_by_seed_condition: dict[
        str, dict[str, JsonValue]
    ]

    def by_cell(self) -> dict[tuple[int, RLEcologyCondition, RLInheritanceCondition], ValidatedRLRun]:
        return {run.cell: run for run in self.runs}


@dataclass(frozen=True, slots=True)
class RLEcologyReplicationAnalysis:
    payload: dict[str, JsonValue]
    analysis_sha256: str

    def __post_init__(self) -> None:
        _validate_sha256(self.analysis_sha256, "RL analysis")
        if _canonical_sha256(self.payload) != self.analysis_sha256:
            raise RLEcologyAnalysisError("RL analysis hash mismatch")

    @classmethod
    def create(cls, payload: Mapping[str, object]) -> RLEcologyReplicationAnalysis:
        primitive = _json_primitive(payload)
        if not isinstance(primitive, dict):
            raise RLEcologyAnalysisError("RL analysis root must be an object")
        return cls(primitive, _canonical_sha256(primitive))

    def to_dict(self) -> dict[str, JsonValue]:
        return {**copy.deepcopy(self.payload), "analysis_sha256": self.analysis_sha256}


def load_locked_rl_replication_config(
    path: Path | None = None,
) -> LockedRLReplicationConfig:
    repository_root = Path(__file__).resolve().parents[3]
    selected = (
        repository_root / LOCKED_CONFIG_RELATIVE_PATH if path is None else path.resolve()
    )
    actual_hash = _sha256_file(selected)
    if actual_hash != LOCKED_REPLICATION_CONFIG_SHA256:
        raise RLEcologyAnalysisError(
            "locked RL replication config SHA256 mismatch: "
            f"expected {LOCKED_REPLICATION_CONFIG_SHA256}, got {actual_hash}"
        )
    payload = _read_json(selected)
    _exact_keys(
        payload,
        {
            "schema",
            "protocol_id",
            "status",
            "confirmatory",
            "scientific_scope",
            "seed_namespace",
            "seeds",
            "conditions",
            "inheritance_conditions",
            "expected_runs",
            "inference_unit",
            "pairing",
            "pilot_config",
            "statistics",
            "source_pins",
            "execution",
            "claims",
        },
        "locked RL replication config",
    )
    if payload["schema"] != REPLICATION_CONFIG_SCHEMA:
        raise RLEcologyAnalysisError("unsupported RL replication config schema")
    if payload["protocol_id"] != "RL_ECOLOGY_REPLICATION_V1":
        raise RLEcologyAnalysisError("unexpected RL protocol id")
    if payload["status"] != "LOCKED_BEFORE_EXECUTION":
        raise RLEcologyAnalysisError("RL config is not locked before execution")
    _false(payload["confirmatory"], "config confirmatory")
    if payload["scientific_scope"] != "RETROSPECTIVE_INTERNAL_DEVELOPMENT_ONLY":
        raise RLEcologyAnalysisError("RL scientific scope changed")
    if payload["seed_namespace"] != "INTERNAL_DEVELOPMENT":
        raise RLEcologyAnalysisError("RL config escaped internal-development")
    seeds = tuple(_integer(item, "replication seed") for item in _sequence(payload["seeds"], "seeds"))
    if seeds != tuple(range(59601, 59609)):
        raise RLEcologyAnalysisError("locked replication seeds changed")
    conditions = tuple(
        RLEcologyCondition(_string(item, "condition"))
        for item in _sequence(payload["conditions"], "conditions")
    )
    if conditions != tuple(RLEcologyCondition):
        raise RLEcologyAnalysisError("locked structural condition order changed")
    inheritances = tuple(
        RLInheritanceCondition(_string(item, "inheritance"))
        for item in _sequence(payload["inheritance_conditions"], "inheritances")
    )
    if inheritances != (RLInheritanceCondition.FULL, RLInheritanceCondition.RESET):
        raise RLEcologyAnalysisError("locked inheritance order changed")
    expected_runs = _integer(payload["expected_runs"], "expected runs", minimum=1)
    if expected_runs != len(seeds) * len(conditions) * len(inheritances):
        raise RLEcologyAnalysisError("expected run count does not match the factorial design")
    if payload["inference_unit"] != "SEED":
        raise RLEcologyAnalysisError("inference unit must remain seed")
    pilot_payload = dict(_mapping(payload["pilot_config"], "pilot config"))
    try:
        pilot_config = RLEcologyPilotConfig(**pilot_payload)
    except (TypeError, ValueError) as error:
        raise RLEcologyAnalysisError(f"invalid locked pilot config: {error}") from error
    statistics = _mapping(payload["statistics"], "statistics")
    _exact_keys(
        statistics,
        {
            "bootstrap_method",
            "bootstrap_resamples",
            "bootstrap_seed",
            "confidence_level",
            "minimum_seeds",
            "missing_value_policy",
            "multiple_testing_status",
        },
        "statistics",
    )
    if statistics["bootstrap_method"] != "DETERMINISTIC_HIERARCHICAL_PERCENTILE_95":
        raise RLEcologyAnalysisError("bootstrap method changed")
    if statistics["confidence_level"] != 0.95:
        raise RLEcologyAnalysisError("confidence level changed")
    if statistics["missing_value_policy"] != "NULL_NO_IMPUTATION":
        raise RLEcologyAnalysisError("missing-value policy changed")
    claims = _mapping(payload["claims"], "claims")
    _false(claims.get("confirmatory_allowed"), "confirmatory claims")
    _false(claims.get("causal_superiority_allowed"), "causal superiority claims")
    _false(claims.get("official_validation_or_test_allowed"), "sealed evaluation claims")
    source_pins = _mapping(payload["source_pins"], "source pins")
    pilot_source_hash = _validate_sha256(
        source_pins.get("rl_ecology_pilot_py_sha256"), "pilot source pin"
    )
    actual_pilot_source_hash = _sha256_file(Path(__file__).with_name("rl_ecology_pilot.py"))
    if pilot_source_hash != actual_pilot_source_hash:
        raise RLEcologyAnalysisError("locked RL pilot source pin differs from implementation")
    return LockedRLReplicationConfig(
        path=selected,
        file_sha256=actual_hash,
        payload=payload,
        seeds=seeds,
        conditions=conditions,
        inheritances=inheritances,
        pilot_config=pilot_config,
        bootstrap_resamples=_integer(
            statistics["bootstrap_resamples"], "bootstrap resamples", minimum=1
        ),
        bootstrap_seed=_integer(statistics["bootstrap_seed"], "bootstrap seed"),
        minimum_seeds=_integer(statistics["minimum_seeds"], "minimum seeds", minimum=1),
    )


def _validate_reset_seed_list(payload: Mapping[str, Any], label: str) -> None:
    seeds = [
        _integer(item, f"{label} reset seed")
        for item in _sequence(payload.get("reset_seeds"), f"{label} reset seeds")
    ]
    if any(seed < RL_INTERNAL_DEVELOPMENT_SEED_OFFSET for seed in seeds):
        raise RLEcologyAnalysisError(f"{label} reset seed escaped internal-development")
    expected_hash = _canonical_sha256(seeds)
    actual_hash = _validate_sha256(
        payload.get("reset_seed_registry_sha256"), f"{label} reset seed registry"
    )
    if expected_hash != actual_hash:
        raise RLEcologyAnalysisError(f"{label} reset seed registry hash mismatch")


def _validate_life(
    life: Mapping[str, Any],
    *,
    life_index: int,
    family: EcologyFamily,
    run_condition: RLEcologyCondition,
    inheritance: RLInheritanceCondition,
    config: LockedRLReplicationConfig,
) -> None:
    _required_keys(life, _LIFE_REQUIRED_KEYS, "RL life")
    if life["life_index"] != life_index or life["family"] != family.value:
        raise RLEcologyAnalysisError("life index/family differs from counterbalance")
    if life["condition"] != run_condition.value:
        raise RLEcologyAnalysisError("life condition differs from run condition")
    if life["exposure"] != "INTERNAL_DEVELOPMENT":
        raise RLEcologyAnalysisError("life exposure escaped internal-development")
    _false(life["sealed_evaluation_access"], "life sealed evaluation access")
    _false(life["validation_or_test_seed_used"], "life validation/test seed flag")
    _false(
        life["structural_controller_environment_action_access"],
        "outer controller environment-action access",
    )
    if life["environment_action_controller"] != "DQN_EPSILON_GREEDY":
        raise RLEcologyAnalysisError("environment actions were not controlled by DQN")
    seeds = _mapping(life["seeds"], "life seeds")
    if any(
        _integer(value, "life seed") < RL_INTERNAL_DEVELOPMENT_SEED_OFFSET
        for value in seeds.values()
    ):
        raise RLEcologyAnalysisError("life seed escaped internal-development")
    if _canonical_sha256(seeds) != life["seed_registry_sha256"]:
        raise RLEcologyAnalysisError("life seed registry hash mismatch")
    training = _mapping(life["training"], "life training")
    evaluation = _mapping(life["evaluation"], "life evaluation")
    resources = _mapping(life["resources"], "life resources")
    structural = _mapping(life["structural"], "life structural")
    inheritance_audit = _mapping(life["inheritance"], "life inheritance")
    selected_plans: dict[str, tuple[str, ...]] = {}
    for plan_name in ("initial_plan", "final_plan"):
        plan = _mapping(structural.get(plan_name), f"{plan_name} plan")
        skills = _sequence(plan.get("skills"), f"{plan_name} skills")
        if len(skills) > config.pilot_config.maximum_plan_skills:
            raise RLEcologyAnalysisError(f"{plan_name} exceeds the locked primitive cap")
        selected = tuple(_string(item, f"{plan_name} skill") for item in skills)
        if len(set(selected)) != len(skills):
            raise RLEcologyAnalysisError(f"{plan_name} contains duplicate skills")
        try:
            kinds = tuple(SkillKind(item) for item in selected)
        except ValueError as error:
            raise RLEcologyAnalysisError(f"{plan_name} contains an unknown skill") from error
        if SkillKind.IDENTITY in kinds:
            raise RLEcologyAnalysisError(f"{plan_name} cannot deploy IDENTITY")
        selected_plans[plan_name] = selected
    if run_condition is RLEcologyCondition.NO_PRIMITIVES and selected_plans["final_plan"]:
        raise RLEcologyAnalysisError("NO_PRIMITIVES deployed a primitive")
    if run_condition is RLEcologyCondition.ALL_COMPATIBLE:
        spec = next(item for item in reference_rl_specs() if item.family is family)
        abi = SkillABI.reference()
        expected_compatible = tuple(
            kind.value
            for kind in SkillKind
            if kind is not SkillKind.IDENTITY
            and spec.layout in abi.descriptor(kind).allowed_layouts
        )
        if selected_plans["initial_plan"] != expected_compatible or selected_plans[
            "final_plan"
        ] != expected_compatible:
            raise RLEcologyAnalysisError("ALL_COMPATIBLE does not deploy the complete skill set")
    if training.get("environment_steps") != config.pilot_config.environment_steps_per_life:
        raise RLEcologyAnalysisError("training environment-step budget mismatch")
    if training.get("dqn_updates") != config.pilot_config.expected_dqn_updates_per_life:
        raise RLEcologyAnalysisError("DQN update budget mismatch")
    _true(training.get("learner_changed"), "DQN learner changed")
    online_before = _validate_sha256(
        training.get("online_model_sha256_before_training"),
        "online model before training",
    )
    online_after = _validate_sha256(
        training.get("online_model_sha256_after_training"),
        "online model after training",
    )
    if online_before == online_after:
        raise RLEcologyAnalysisError("DQN learner hash did not change after optimizer updates")
    _validate_sha256(training.get("stream_sha256"), "training stream")
    _validate_reset_seed_list(training, "training")
    if evaluation.get("environment_steps") != config.pilot_config.evaluation_steps_per_life:
        raise RLEcologyAnalysisError("evaluation environment-step budget mismatch")
    if evaluation.get("evaluation_calls") != 1 or evaluation.get("gradient_updates") != 0:
        raise RLEcologyAnalysisError("evaluation work contract mismatch")
    _true(evaluation.get("hash_invariant"), "frozen evaluation hash invariance")
    frozen_before = _validate_sha256(
        evaluation.get("frozen_state_sha256_before"), "frozen state before evaluation"
    )
    frozen_after = _validate_sha256(
        evaluation.get("frozen_state_sha256_after"), "frozen state after evaluation"
    )
    if frozen_before != frozen_after:
        raise RLEcologyAnalysisError("frozen evaluation changed learner state")
    _validate_sha256(evaluation.get("stream_sha256"), "evaluation stream")
    _validate_reset_seed_list(evaluation, "evaluation")
    expected_total = (
        config.pilot_config.environment_steps_per_life
        + config.pilot_config.evaluation_steps_per_life
    )
    if resources.get("total_environment_interactions") != expected_total:
        raise RLEcologyAnalysisError("life interaction resource total mismatch")
    if resources.get("dqn_optimizer_updates") != config.pilot_config.expected_dqn_updates_per_life:
        raise RLEcologyAnalysisError("life optimizer resource total mismatch")
    plan_decisions = _sequence(structural.get("plan_decisions"), "plan decisions")
    if "ppo_sha256" not in structural:
        raise RLEcologyAnalysisError("structural state omits the PPO heritable-state hash field")
    if structural.get("ppo_sha256_scope") != (
        "HERITABLE_STATE_EXCLUDES_OPTIMIZER_AND_HIDDEN"
    ):
        raise RLEcologyAnalysisError("PPO heritable-state hash scope changed")
    if run_condition is RLEcologyCondition.PPO_STRUCTURAL:
        _validate_sha256(structural.get("ppo_sha256"), "PPO heritable state")
        if len(plan_decisions) != config.pilot_config.expected_structural_decisions_per_life:
            raise RLEcologyAnalysisError("PPO structural decision count mismatch")
        if structural.get("ppo_status") != "UPDATED_FROM_FACTUAL_OUTER_ROLLOUT":
            raise RLEcologyAnalysisError("locked PPO rollout did not receive its supported update")
        if resources.get("outer_ppo_optimizer_updates") != 1:
            raise RLEcologyAnalysisError("PPO resource update count mismatch")
        for decision in plan_decisions:
            _false(
                _mapping(decision, "plan decision").get("environment_action_control"),
                "PPO environment action control",
            )
    else:
        if structural.get("ppo_sha256") is not None:
            raise RLEcologyAnalysisError("static condition contains a PPO heritable-state hash")
        if plan_decisions or structural.get("ppo_status") != "NOT_APPLICABLE_STATIC_CONDITION":
            raise RLEcologyAnalysisError("static condition contains deployed PPO decisions")
        if resources.get("outer_ppo_optimizer_updates") != 0:
            raise RLEcologyAnalysisError("static condition contains PPO optimizer updates")
    expected_transport = life_index == 1 and inheritance is RLInheritanceCondition.FULL
    if inheritance_audit.get("genome_transport_applied") is not expected_transport:
        raise RLEcologyAnalysisError("genome inheritance intervention mismatch")
    if inheritance_audit.get("regulatory_dna_transport_applied") is not expected_transport:
        raise RLEcologyAnalysisError("regulatory DNA inheritance intervention mismatch")
    expected_ppo_transport = expected_transport and run_condition is RLEcologyCondition.PPO_STRUCTURAL
    if inheritance_audit.get("ppo_transport_applied") is not expected_ppo_transport:
        raise RLEcologyAnalysisError("PPO inheritance intervention mismatch")
    _false(
        inheritance_audit.get("ppo_optimizer_slots_inherited"),
        "PPO optimizer inheritance audit",
    )
    _false(
        inheritance_audit.get("ppo_recurrent_hidden_inherited"),
        "PPO recurrent hidden inheritance audit",
    )
    _true(
        inheritance_audit.get("ppo_optimizer_fresh_before_training"),
        "fresh PPO optimizer audit",
    )
    _true(
        inheritance_audit.get("ppo_recurrent_hidden_fresh_before_training"),
        "fresh PPO recurrent hidden audit",
    )
    if inheritance_audit.get("ppo_lineage_state_scope") != (
        "HERITABLE_POLICY_SUPPORT_OOD_DUALS_HPARAMS_NO_OPTIMIZER_NO_HIDDEN"
    ):
        raise RLEcologyAnalysisError("PPO lineage scope changed")
    for key in (
        "fresh_interface",
        "fresh_phenotype_head",
        "fresh_body",
        "fresh_dqn_optimizer",
        "fresh_replay_empty_at_life_start",
        "fresh_target_created_at_life_start",
    ):
        _true(inheritance_audit.get(key), f"freshness audit {key}")
    source = _mapping(life["source"], "life source")
    expected_spec = next(item for item in reference_rl_specs() if item.family is family)
    expected_source_key = (
        "cartpole_config_sha256"
        if family is EcologyFamily.CARTPOLE
        else "acrobot_config_sha256"
    )
    source_pins = _mapping(config.payload["source_pins"], "source pins")
    if source.get("environment_spec_sha256") != expected_spec.sha256():
        raise RLEcologyAnalysisError("environment specification SHA mismatch")
    if source.get("source_config_file") != expected_spec.source_config_file:
        raise RLEcologyAnalysisError("environment source config path mismatch")
    if source.get("source_config_sha256") != source_pins[expected_source_key]:
        raise RLEcologyAnalysisError("environment source config SHA mismatch")
    _false(source.get("source_parsed"), "environment source parsed flag")
    _validate_sha256(life["genome_final_sha256"], "final genome")
    _validate_sha256(life["regulatory_dna_final_sha256"], "final regulatory DNA")


def _first_life_donor_components(run: ValidatedRLRun) -> dict[str, JsonValue]:
    """Return the exact lineage donor produced before the life-two intervention."""

    first_life = run.lives[0]
    training = _mapping(first_life["training"], "first-life training")
    structural = _mapping(first_life["structural"], "first-life structural state")
    ppo_sha256 = structural.get("ppo_sha256")
    if ppo_sha256 is not None:
        ppo_sha256 = _validate_sha256(ppo_sha256, "first-life PPO heritable state")
    return {
        "online_model_sha256_after_training": _validate_sha256(
            training.get("online_model_sha256_after_training"),
            "first-life online model after training",
        ),
        "genome_final_sha256": _validate_sha256(
            first_life["genome_final_sha256"], "first-life final genome"
        ),
        "regulatory_dna_final_sha256": _validate_sha256(
            first_life["regulatory_dna_final_sha256"],
            "first-life final regulatory DNA",
        ),
        "ppo_heritable_sha256": cast(JsonValue, ppo_sha256),
    }


def _validate_run(path: Path, config: LockedRLReplicationConfig) -> ValidatedRLRun:
    payload = _read_json(path)
    _exact_keys(payload, _RUN_TOP_LEVEL_KEYS, "RL run artifact")
    artifact_hash = _validate_sha256(payload["artifact_sha256"], "run artifact")
    without_hash = {key: value for key, value in payload.items() if key != "artifact_sha256"}
    if _canonical_sha256(without_hash) != artifact_hash:
        raise RLEcologyAnalysisError(f"artifact SHA256 mismatch: {path}")
    if payload["schema"] != RL_ECOLOGY_RUN_SCHEMA or payload["status"] != RL_ECOLOGY_ARTIFACT_STATUS:
        raise RLEcologyAnalysisError("unsupported RL run schema/status")
    _false(payload["confirmatory"], "run confirmatory flag")
    _false(payload["validation_access"], "run validation access")
    _false(payload["sealed_test_access"], "run sealed-test access")
    _true(payload["online_environment_interactions"], "online interaction flag")
    _false(payload["action_imitation_objective"], "action imitation flag")
    for key in ("replay_fresh_per_life", "target_network_fresh_per_life", "optimizer_fresh_per_life"):
        _true(payload[key], key)
    _false(payload["ppo_optimizer_slots_in_lineage"], "PPO optimizer lineage flag")
    _false(payload["ppo_recurrent_hidden_in_lineage"], "PPO recurrent lineage flag")
    if payload["seed_namespace"] != "INTERNAL_DEVELOPMENT":
        raise RLEcologyAnalysisError("run seed namespace mismatch")
    if payload["environment_action_controller"] != "DQN_EPSILON_GREEDY":
        raise RLEcologyAnalysisError("run is not real online DQN")
    if payload["outer_ppo_scope"] != "SLOW_PRIMITIVE_PLAN_ONLY":
        raise RLEcologyAnalysisError("outer PPO scope changed")
    matched_work = _mapping(payload["matched_work_contract"], "matched work contract")
    for key in (
        "same_environment_steps",
        "same_dqn_updates",
        "same_evaluation_steps",
        "same_evaluation_calls",
        "outer_ppo_updates_reported_separately",
    ):
        _true(matched_work.get(key), f"matched work {key}")
    if matched_work.get("unit") != "LIFE":
        raise RLEcologyAnalysisError("matched work unit changed")
    work_signatures = _sequence(matched_work.get("signatures"), "work signatures")
    if len(work_signatures) != 2:
        raise RLEcologyAnalysisError("matched work requires two life signatures")
    expected_signature = {
        "environment_steps": config.pilot_config.environment_steps_per_life,
        "dqn_updates": config.pilot_config.expected_dqn_updates_per_life,
        "evaluation_steps": config.pilot_config.evaluation_steps_per_life,
        "evaluation_calls": 1,
    }
    if any(_mapping(item, "work signature") != expected_signature for item in work_signatures):
        raise RLEcologyAnalysisError("matched work signature differs from locked protocol")
    seed = _integer(payload["seed"], "run seed")
    try:
        condition = RLEcologyCondition(_string(payload["condition"], "run condition"))
        inheritance = RLInheritanceCondition(
            _string(payload["inheritance_condition"], "run inheritance")
        )
    except ValueError as error:
        raise RLEcologyAnalysisError("unknown run condition") from error
    expected_name = config.artifact_name(seed, condition, inheritance)
    if path.name != expected_name:
        raise RLEcologyAnalysisError(
            f"artifact filename mismatch: expected {expected_name}, got {path.name}"
        )
    if payload["config"] != config.artifact_config:
        raise RLEcologyAnalysisError("artifact pilot config differs from locked protocol")
    if payload["config_sha256"] != config.artifact_config_sha256:
        raise RLEcologyAnalysisError("artifact pilot config SHA mismatch")
    source_pin = _mapping(config.payload["source_pins"], "source pins")[
        "rl_ecology_pilot_py_sha256"
    ]
    if payload["implementation_source_sha256"] != source_pin:
        raise RLEcologyAnalysisError("artifact implementation source SHA mismatch")
    counterbalance = _mapping(payload["counterbalance"], "counterbalance")
    if counterbalance.get("method") != "TWO_PERIOD_WILLIAMS_BY_SEED_PARITY":
        raise RLEcologyAnalysisError("counterbalance method mismatch")
    expected_order = counterbalanced_rl_order(seed)
    if counterbalance.get("order") != [family.value for family in expected_order]:
        raise RLEcologyAnalysisError("family order differs from counterbalance")
    lives_raw = _sequence(payload["lives"], "lives")
    if len(lives_raw) != 2:
        raise RLEcologyAnalysisError("each run must contain exactly two lives")
    lives = tuple(_mapping(item, "life") for item in lives_raw)
    for index, (life, family) in enumerate(zip(lives, expected_order, strict=True)):
        _validate_life(
            life,
            life_index=index,
            family=family,
            run_condition=condition,
            inheritance=inheritance,
            config=config,
        )
    totals = _mapping(payload["totals"], "run totals")
    if totals.get("training_environment_interactions") != 2 * config.pilot_config.environment_steps_per_life:
        raise RLEcologyAnalysisError("run training interaction total mismatch")
    if totals.get("evaluation_environment_interactions") != 2 * config.pilot_config.evaluation_steps_per_life:
        raise RLEcologyAnalysisError("run evaluation interaction total mismatch")
    if totals.get("dqn_optimizer_updates") != 2 * config.pilot_config.expected_dqn_updates_per_life:
        raise RLEcologyAnalysisError("run DQN update total mismatch")
    if totals.get("evaluation_calls") != 2:
        raise RLEcologyAnalysisError("run evaluation call total mismatch")
    return ValidatedRLRun(
        path=path,
        artifact_sha256=artifact_hash,
        seed=seed,
        condition=condition,
        inheritance=inheritance,
        family_order=expected_order,
        lives=cast(tuple[Mapping[str, Any], Mapping[str, Any]], lives),
        implementation_source_sha256=_string(
            payload["implementation_source_sha256"], "implementation source"
        ),
    )


def validate_rl_ecology_design(
    artifact_paths: Iterable[Path],
    *,
    config: LockedRLReplicationConfig | None = None,
) -> ValidatedRLEcologyDesign:
    resolved_config = load_locked_rl_replication_config() if config is None else config
    paths = tuple(sorted((path.resolve() for path in artifact_paths), key=lambda item: item.name))
    if len(paths) != len(resolved_config.expected_cells):
        raise RLEcologyAnalysisError(
            f"balanced design requires {len(resolved_config.expected_cells)} artifacts, "
            f"got {len(paths)}"
        )
    runs = tuple(_validate_run(path, resolved_config) for path in paths)
    cells = [run.cell for run in runs]
    if len(set(cells)) != len(cells):
        raise RLEcologyAnalysisError("replication design contains duplicate cells")
    if set(cells) != set(resolved_config.expected_cells):
        missing = set(resolved_config.expected_cells) - set(cells)
        extra = set(cells) - set(resolved_config.expected_cells)
        raise RLEcologyAnalysisError(f"unbalanced design; missing={missing}, extra={extra}")
    by_cell = {run.cell: run for run in runs}
    first_life_donor_components: dict[str, dict[str, JsonValue]] = {}
    for seed in resolved_config.seeds:
        expected_order = counterbalanced_rl_order(seed)
        seed_registries: dict[int, str] = {}
        seed_maps: dict[int, Mapping[str, Any]] = {}
        for condition in resolved_config.conditions:
            full = by_cell[(seed, condition, RLInheritanceCondition.FULL)]
            reset = by_cell[(seed, condition, RLInheritanceCondition.RESET)]
            if full.family_order != expected_order or reset.family_order != expected_order:
                raise RLEcologyAnalysisError("paired run family order mismatch")
            full_first_training = _mapping(full.lives[0]["training"], "FULL training")
            reset_first_training = _mapping(reset.lives[0]["training"], "RESET training")
            if full_first_training["stream_sha256"] != reset_first_training["stream_sha256"]:
                raise RLEcologyAnalysisError("FULL/RESET diverged before inheritance")
            full_donor = _first_life_donor_components(full)
            reset_donor = _first_life_donor_components(reset)
            if full_donor != reset_donor:
                raise RLEcologyAnalysisError(
                    "FULL/RESET first-life donor state differs before inheritance for "
                    f"seed {seed}, condition {condition.value}"
                )
            first_life_donor_components[f"{seed}__{condition.value}"] = full_donor
            for index in range(2):
                for run in (full, reset):
                    registry = _string(run.lives[index]["seed_registry_sha256"], "seed registry")
                    seed_map = _mapping(run.lives[index]["seeds"], "seed map")
                    if index in seed_registries and seed_registries[index] != registry:
                        raise RLEcologyAnalysisError("base seed registry differs within seed")
                    if index in seed_maps and seed_maps[index] != seed_map:
                        raise RLEcologyAnalysisError("base seed map differs within seed")
                    seed_registries[index] = registry
                    seed_maps[index] = seed_map
    design_payload = {
        "artifacts": [
            {
                "path": run.path.name,
                "artifact_sha256": run.artifact_sha256,
                "seed": run.seed,
                "condition": run.condition.value,
                "inheritance": run.inheritance.value,
            }
            for run in runs
        ],
        "first_life_donor_components_by_seed_condition": first_life_donor_components,
    }
    return ValidatedRLEcologyDesign(
        config=resolved_config,
        runs=runs,
        design_sha256=_canonical_sha256(design_payload),
        first_life_donor_components_by_seed_condition=first_life_donor_components,
    )


def discover_locked_rl_artifacts(
    directory: Path,
    *,
    config: LockedRLReplicationConfig | None = None,
) -> tuple[Path, ...]:
    resolved_config = load_locked_rl_replication_config() if config is None else config
    root = directory.resolve()
    if not root.is_dir():
        raise RLEcologyAnalysisError(f"artifact directory is missing: {root}")
    expected = tuple(
        root / resolved_config.artifact_name(seed, condition, inheritance)
        for seed, condition, inheritance in resolved_config.expected_cells
    )
    missing = [path.name for path in expected if not path.is_file()]
    if missing:
        raise RLEcologyAnalysisError(f"locked RL artifacts are missing: {missing}")
    observed_run_names = {
        path.name for path in root.glob("*.json") if _RUN_NAME.fullmatch(path.name)
    }
    expected_names = {path.name for path in expected}
    if observed_run_names != expected_names:
        raise RLEcologyAnalysisError(
            "artifact directory contains extra/missing run-shaped JSON files"
        )
    return expected


@dataclass(frozen=True, slots=True)
class _MetricDefinition:
    metric_id: str
    semantic: str
    unit: str
    higher_is_better: bool | None


_METRICS: Final = (
    _MetricDefinition(
        "online_mean_segment_return",
        "Mean online episode-segment return, first averaged within life and then seed.",
        "ENVIRONMENT_RETURN",
        True,
    ),
    _MetricDefinition(
        "online_mean_reward",
        "Mean online reward per environment interaction.",
        "REWARD_PER_INTERACTION",
        True,
    ),
    _MetricDefinition(
        "evaluation_mean_segment_return",
        "Mean frozen internal-development evaluation segment return.",
        "ENVIRONMENT_RETURN",
        True,
    ),
    _MetricDefinition("online_return_auc", "Online return AUC when explicitly recorded.", "AUC", True),
    _MetricDefinition(
        "evaluation_return_auc", "Frozen evaluation return AUC when explicitly recorded.", "AUC", True
    ),
    _MetricDefinition("damage", "Explicitly recorded damage metric.", "NORMALIZED_DAMAGE", False),
    _MetricDefinition("retention", "Explicitly recorded retention metric.", "FRACTION", True),
    _MetricDefinition("recovery", "Explicitly recorded recovery metric.", "NORMALIZED_SCORE", True),
    _MetricDefinition(
        "final_plan_skill_count", "Number of skills in the terminal primitive plan.", "COUNT", None
    ),
    _MetricDefinition(
        "plan_change_count", "Number of factual structural plan changes.", "COUNT", None
    ),
    _MetricDefinition(
        "ppo_optimizer_updates", "Outer PPO optimizer updates.", "COUNT", None
    ),
    _MetricDefinition(
        "resident_parameters", "Resident online, target and PPO parameters.", "PARAMETERS", False
    ),
    _MetricDefinition(
        "environment_interactions", "Total train plus evaluation interactions.", "COUNT", False
    ),
    _MetricDefinition("dqn_optimizer_updates", "Inner DQN optimizer updates.", "COUNT", False),
)


def _mean_numbers(values: object, label: str) -> float:
    selected = [_number(item, label) for item in _sequence(values, label)]
    if not selected:
        raise RLEcologyAnalysisError(f"{label} cannot be empty")
    return sum(selected) / len(selected)


def _optional_metric(life: Mapping[str, Any], key: str) -> float | None:
    metrics = life.get("metrics")
    if metrics is None:
        return None
    selected = _mapping(metrics, "optional life metrics").get(key)
    return None if selected is None else _number(selected, f"optional metric {key}")


def _life_metric(life: Mapping[str, Any], metric_id: str) -> float | None:
    training = _mapping(life["training"], "training")
    evaluation = _mapping(life["evaluation"], "evaluation")
    structural = _mapping(life["structural"], "structural")
    resources = _mapping(life["resources"], "resources")
    if metric_id == "online_mean_segment_return":
        return _mean_numbers(training["episode_segment_returns"], metric_id)
    if metric_id == "online_mean_reward":
        return _number(training["mean_reward"], metric_id)
    if metric_id == "evaluation_mean_segment_return":
        return _number(evaluation["mean_segment_return"], metric_id)
    if metric_id == "online_return_auc":
        selected = training.get("return_auc")
        return None if selected is None else _number(selected, metric_id)
    if metric_id == "evaluation_return_auc":
        selected = evaluation.get("return_auc")
        return None if selected is None else _number(selected, metric_id)
    if metric_id in {"damage", "retention", "recovery"}:
        return _optional_metric(life, metric_id)
    if metric_id == "final_plan_skill_count":
        final_plan = _mapping(structural["final_plan"], "final plan")
        return float(len(_sequence(final_plan["skills"], "final plan skills")))
    if metric_id == "plan_change_count":
        return float(
            sum(
                1
                for item in _sequence(structural["plan_decisions"], "plan decisions")
                if _mapping(item, "plan decision").get("changed") is True
            )
        )
    if metric_id == "ppo_optimizer_updates":
        return _number(resources["outer_ppo_optimizer_updates"], metric_id)
    if metric_id == "resident_parameters":
        return _number(resources["resident_parameters"], metric_id)
    if metric_id == "environment_interactions":
        return _number(resources["total_environment_interactions"], metric_id)
    if metric_id == "dqn_optimizer_updates":
        return _number(resources["dqn_optimizer_updates"], metric_id)
    raise RLEcologyAnalysisError(f"unknown metric {metric_id}")


def _deterministic_seed(base: int, *parts: str) -> int:
    digest = hashlib.sha256((str(base) + "|" + "|".join(parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def summarize_hierarchical_metric(
    seed_life_values: Mapping[int, Sequence[float | None]],
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    minimum_seeds: int,
) -> dict[str, JsonValue]:
    """Summarize independent seeds with a deterministic seed-then-life bootstrap."""

    seed_ids = tuple(sorted(seed_life_values))
    if not seed_ids:
        return {
            "estimate": None,
            "ci95": None,
            "n_seeds": 0,
            "status": "NOT_RECORDED",
            "seed_values": {},
        }
    lengths = {len(seed_life_values[seed]) for seed in seed_ids}
    if lengths != {2}:
        raise RLEcologyAnalysisError("hierarchical RL metric requires exactly two lives per seed")
    seed_payload: dict[str, JsonValue] = {}
    complete = True
    rows: list[list[float]] = []
    for seed in seed_ids:
        raw = seed_life_values[seed]
        if any(item is None for item in raw):
            seed_payload[str(seed)] = None
            complete = False
        else:
            row_values = [cast(float, item) for item in raw]
            seed_payload[str(seed)] = sum(row_values) / len(row_values)
            rows.append(row_values)
    if not complete:
        status = (
            "NOT_RECORDED"
            if all(value is None for value in seed_payload.values())
            else "MISSING_VALUES_NO_IMPUTATION"
        )
        return {
            "estimate": None,
            "ci95": None,
            "n_seeds": len(seed_ids),
            "status": status,
            "seed_values": seed_payload,
        }
    numeric_matrix: np.ndarray[Any, np.dtype[np.float64]] = np.asarray(
        rows, dtype=np.float64
    )
    seed_means = numeric_matrix.mean(axis=1)
    estimate = float(seed_means.mean())
    rng = np.random.default_rng(bootstrap_seed)
    seed_indices = rng.integers(0, len(seed_ids), size=(bootstrap_resamples, len(seed_ids)))
    life_indices = rng.integers(0, 2, size=(bootstrap_resamples, len(seed_ids), 2))
    sampled_rows = numeric_matrix[seed_indices]
    sampled_lives: np.ndarray[Any, np.dtype[np.float64]] = np.take_along_axis(
        sampled_rows, life_indices, axis=2
    )
    bootstrap = sampled_lives.mean(axis=(1, 2))
    lower, upper = np.quantile(bootstrap, (0.025, 0.975))
    status = (
        "UNDERPOWERED_RETROSPECTIVE_NOT_CONFIRMATORY"
        if len(seed_ids) < minimum_seeds
        else "RETROSPECTIVE_NOT_CONFIRMATORY"
    )
    return {
        "estimate": estimate,
        "ci95": {
            "lower": float(lower),
            "upper": float(upper),
            "method": "DETERMINISTIC_HIERARCHICAL_PERCENTILE",
            "resamples": bootstrap_resamples,
            "seed": bootstrap_seed,
        },
        "n_seeds": len(seed_ids),
        "status": status,
        "seed_values": seed_payload,
    }


def _paired_contrast(
    left: Mapping[int, Sequence[float | None]],
    right: Mapping[int, Sequence[float | None]],
    *,
    bootstrap_resamples: int,
    bootstrap_seed: int,
    minimum_seeds: int,
) -> dict[str, JsonValue]:
    if set(left) != set(right):
        raise RLEcologyAnalysisError("paired contrast seed sets differ")
    deltas: dict[str, JsonValue] = {}
    numeric: list[float] = []
    for seed in sorted(left):
        left_values = left[seed]
        right_values = right[seed]
        if len(left_values) != 2 or len(right_values) != 2:
            raise RLEcologyAnalysisError("paired seed requires two lives")
        if any(item is None for item in (*left_values, *right_values)):
            deltas[str(seed)] = None
            continue
        left_mean = sum(cast(float, item) for item in left_values) / 2
        right_mean = sum(cast(float, item) for item in right_values) / 2
        delta = left_mean - right_mean
        deltas[str(seed)] = delta
        numeric.append(delta)
    if len(numeric) != len(left):
        status = "NOT_RECORDED" if not numeric else "MISSING_VALUES_NO_IMPUTATION"
        return {
            "estimate": None,
            "ci95": None,
            "n_paired_seeds": len(left),
            "status": status,
            "paired_deltas": deltas,
        }
    values = np.asarray(numeric, dtype=np.float64)
    estimate = float(values.mean())
    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(0, len(values), size=(bootstrap_resamples, len(values)))
    bootstrap = values[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap, (0.025, 0.975))
    status = (
        "UNDERPOWERED_PAIRED_RETROSPECTIVE_NOT_CONFIRMATORY"
        if len(values) < minimum_seeds
        else "PAIRED_RETROSPECTIVE_NOT_CONFIRMATORY"
    )
    return {
        "estimate": estimate,
        "ci95": {
            "lower": float(lower),
            "upper": float(upper),
            "method": "DETERMINISTIC_PAIRED_SEED_PERCENTILE",
            "resamples": bootstrap_resamples,
            "seed": bootstrap_seed,
        },
        "n_paired_seeds": len(values),
        "status": status,
        "paired_deltas": deltas,
    }


def _metric_values(
    design: ValidatedRLEcologyDesign,
    metric_id: str,
) -> dict[tuple[RLEcologyCondition, RLInheritanceCondition], dict[int, tuple[float | None, ...]]]:
    result: dict[
        tuple[RLEcologyCondition, RLInheritanceCondition],
        dict[int, tuple[float | None, ...]],
    ] = {}
    for run in design.runs:
        key = (run.condition, run.inheritance)
        result.setdefault(key, {})[run.seed] = tuple(
            _life_metric(life, metric_id) for life in run.lives
        )
    return result


def analyze_rl_ecology_replication(
    artifact_paths: Iterable[Path],
    *,
    config: LockedRLReplicationConfig | None = None,
) -> RLEcologyReplicationAnalysis:
    design = validate_rl_ecology_design(artifact_paths, config=config)
    locked = design.config
    metric_catalog = {
        item.metric_id: {
            "semantic": item.semantic,
            "unit": item.unit,
            "higher_is_better": item.higher_is_better,
        }
        for item in _METRICS
    }
    cell_summaries: dict[str, JsonValue] = {}
    metric_matrices: dict[
        str,
        dict[
            tuple[RLEcologyCondition, RLInheritanceCondition],
            dict[int, tuple[float | None, ...]],
        ],
    ] = {}
    for metric in _METRICS:
        matrix = _metric_values(design, metric.metric_id)
        metric_matrices[metric.metric_id] = matrix
        for condition in locked.conditions:
            for inheritance in locked.inheritances:
                cell_id = f"{condition.value}__{inheritance.value}"
                cell = cast(dict[str, JsonValue], cell_summaries.setdefault(cell_id, {}))
                cell[metric.metric_id] = summarize_hierarchical_metric(
                    matrix[(condition, inheritance)],
                    bootstrap_resamples=locked.bootstrap_resamples,
                    bootstrap_seed=_deterministic_seed(
                        locked.bootstrap_seed,
                        "cell",
                        cell_id,
                        metric.metric_id,
                    ),
                    minimum_seeds=locked.minimum_seeds,
                )
    contrasts: dict[str, JsonValue] = {}
    for condition in locked.conditions:
        contrast_id = f"{condition.value}__FULL_MINUS_RESET"
        contrast_payload: dict[str, JsonValue] = {}
        for metric in _METRICS:
            matrix = metric_matrices[metric.metric_id]
            contrast_payload[metric.metric_id] = _paired_contrast(
                matrix[(condition, RLInheritanceCondition.FULL)],
                matrix[(condition, RLInheritanceCondition.RESET)],
                bootstrap_resamples=locked.bootstrap_resamples,
                bootstrap_seed=_deterministic_seed(
                    locked.bootstrap_seed,
                    "contrast",
                    contrast_id,
                    metric.metric_id,
                ),
                minimum_seeds=locked.minimum_seeds,
            )
        contrasts[contrast_id] = contrast_payload
    for inheritance in locked.inheritances:
        for condition in locked.conditions:
            if condition is RLEcologyCondition.NO_PRIMITIVES:
                continue
            contrast_id = (
                f"{condition.value}_MINUS_NO_PRIMITIVES__{inheritance.value}"
            )
            contrast_payload = {}
            for metric in _METRICS:
                matrix = metric_matrices[metric.metric_id]
                contrast_payload[metric.metric_id] = _paired_contrast(
                    matrix[(condition, inheritance)],
                    matrix[(RLEcologyCondition.NO_PRIMITIVES, inheritance)],
                    bootstrap_resamples=locked.bootstrap_resamples,
                    bootstrap_seed=_deterministic_seed(
                        locked.bootstrap_seed,
                        "contrast",
                        contrast_id,
                        metric.metric_id,
                    ),
                    minimum_seeds=locked.minimum_seeds,
                )
            contrasts[contrast_id] = contrast_payload
    payload: dict[str, object] = {
        "schema": REPLICATION_ANALYSIS_SCHEMA,
        "status": "RETROSPECTIVE_ANALYSIS_NOT_CONFIRMATORY",
        "confirmatory_claims_allowed": False,
        "causal_superiority_claims_allowed": False,
        "config_path": str(locked.path),
        "config_sha256": locked.file_sha256,
        "design": {
            "balanced": True,
            "runs": len(design.runs),
            "seeds": list(locked.seeds),
            "conditions": [item.value for item in locked.conditions],
            "inheritances": [item.value for item in locked.inheritances],
            "inference_unit": "SEED",
            "family_order_counterbalanced": True,
            "pairing_validated": True,
            "first_life_donor_state_exact_across_full_reset": True,
            "first_life_donor_components_by_seed_condition": (
                design.first_life_donor_components_by_seed_condition
            ),
            "internal_development_only": True,
            "design_sha256": design.design_sha256,
        },
        "statistics": {
            "cell_bootstrap": "SEED_THEN_LIFE_HIERARCHICAL_PERCENTILE_95",
            "contrast_bootstrap": "PAIRED_SEED_PERCENTILE_95",
            "bootstrap_resamples": locked.bootstrap_resamples,
            "base_seed": locked.bootstrap_seed,
            "minimum_seeds": locked.minimum_seeds,
            "underpowered_rule": "N_SEEDS_LT_6",
            "missing_value_policy": "NULL_NO_IMPUTATION",
            "multiple_testing_status": "EXPLORATORY_NO_MULTIPLICITY_CLAIMS",
        },
        "metric_catalog": metric_catalog,
        "cell_summaries": cell_summaries,
        "paired_contrasts": contrasts,
        "source_artifacts": [
            {
                "path": str(run.path),
                "artifact_sha256": run.artifact_sha256,
                "seed": run.seed,
                "condition": run.condition.value,
                "inheritance": run.inheritance.value,
            }
            for run in design.runs
        ],
        "analysis_source_sha256": _sha256_file(Path(__file__)),
        "validation_or_test_access": False,
        "imputed_values": 0,
    }
    return RLEcologyReplicationAnalysis.create(payload)


def analyze_locked_rl_ecology_directory(
    directory: Path,
) -> RLEcologyReplicationAnalysis:
    config = load_locked_rl_replication_config()
    return analyze_rl_ecology_replication(
        discover_locked_rl_artifacts(directory, config=config),
        config=config,
    )


def write_rl_ecology_analysis(
    path: Path,
    analysis: RLEcologyReplicationAnalysis,
) -> None:
    """Atomically write one analysis and never replace an existing result."""

    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite RL ecology analysis: {target}")
    encoded = json.dumps(
        analysis.to_dict(),
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode()
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=target.parent,
            delete=False,
        ) as handle:
            temporary = handle.name
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, target)
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


__all__ = [
    "LOCKED_REPLICATION_CONFIG_SHA256",
    "REPLICATION_ANALYSIS_SCHEMA",
    "REPLICATION_CONFIG_SCHEMA",
    "LockedRLReplicationConfig",
    "RLEcologyAnalysisError",
    "RLEcologyReplicationAnalysis",
    "ValidatedRLEcologyDesign",
    "ValidatedRLRun",
    "analyze_locked_rl_ecology_directory",
    "analyze_rl_ecology_replication",
    "discover_locked_rl_artifacts",
    "load_locked_rl_replication_config",
    "summarize_hierarchical_metric",
    "validate_rl_ecology_design",
    "write_rl_ecology_analysis",
]
