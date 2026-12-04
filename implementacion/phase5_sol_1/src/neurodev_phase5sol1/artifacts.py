"""Strict JSON artifact schema for Phase 5-SOL.1 discovery runs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias, cast

RUN_SCHEMA: Final = "phase5-sol1-capability-pilot-run-v2"
ACTION_AUDIT_SCHEMA: Final = "phase5-sol1-capability-pilot-action-v2"
EVIDENCE_STATUS: Final = "RETROSPECTIVE_CONTAMINATED_DISCOVERY"
JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


def canonical_json(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def json_sha256(value: JsonValue) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CapabilityMetric:
    acquisition_auc: float
    acquisition_endpoint: float
    acquisition_peak_to_final_retention: float
    frozen_generalization_score: float
    frozen_generalization_gap: float
    recovery_auc: float
    recovery_endpoint: float
    steps_to_90_percent: int | None

    def __post_init__(self) -> None:
        floats = (
            self.acquisition_auc,
            self.acquisition_endpoint,
            self.acquisition_peak_to_final_retention,
            self.frozen_generalization_score,
            self.frozen_generalization_gap,
            self.recovery_auc,
            self.recovery_endpoint,
        )
        if any(not math.isfinite(value) for value in floats):
            raise ValueError("capability metrics must be finite")
        if self.steps_to_90_percent is not None and self.steps_to_90_percent < 0:
            raise ValueError("steps_to_90_percent must be non-negative")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "acquisition_auc": self.acquisition_auc,
            "acquisition_endpoint": self.acquisition_endpoint,
            "acquisition_peak_to_final_retention": (self.acquisition_peak_to_final_retention),
            "frozen_generalization_score": self.frozen_generalization_score,
            "frozen_generalization_gap": self.frozen_generalization_gap,
            "recovery_auc": self.recovery_auc,
            "recovery_endpoint": self.recovery_endpoint,
            "steps_to_90_percent": self.steps_to_90_percent,
        }


@dataclass(frozen=True, slots=True)
class RunMetrics:
    macro_acquisition_auc: float
    macro_frozen_generalization_score: float
    macro_recovery_auc: float
    macro_acquisition_peak_to_final_retention: float
    macro_frozen_generalization_gap: float
    maximum_damage: float
    capabilities: dict[str, CapabilityMetric]

    def __post_init__(self) -> None:
        if not self.capabilities:
            raise ValueError("at least one capability metric is required")
        values = (
            self.macro_acquisition_auc,
            self.macro_frozen_generalization_score,
            self.macro_recovery_auc,
            self.macro_acquisition_peak_to_final_retention,
            self.macro_frozen_generalization_gap,
            self.maximum_damage,
        )
        if any(not math.isfinite(value) for value in values):
            raise ValueError("macro metrics must be finite")
        if self.maximum_damage < 0.0:
            raise ValueError("maximum damage cannot be negative")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "macro_acquisition_auc": self.macro_acquisition_auc,
            "macro_frozen_generalization_score": self.macro_frozen_generalization_score,
            "macro_recovery_auc": self.macro_recovery_auc,
            "macro_acquisition_peak_to_final_retention": (
                self.macro_acquisition_peak_to_final_retention
            ),
            "macro_frozen_generalization_gap": self.macro_frozen_generalization_gap,
            "maximum_damage": self.maximum_damage,
            "capabilities": {
                name: metric.to_dict() for name, metric in sorted(self.capabilities.items())
            },
        }


@dataclass(frozen=True, slots=True)
class RunIdentity:
    donor_id: int
    child_seed: int
    condition: str
    controller: str

    def __post_init__(self) -> None:
        if self.donor_id < 0 or self.child_seed < 0 or not self.condition or not self.controller:
            raise ValueError("run identity fields are invalid")

    @property
    def run_id(self) -> str:
        return f"d{self.donor_id}-s{self.child_seed}-{self.condition}-{self.controller}"

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "run_id": self.run_id,
            "donor_id": self.donor_id,
            "child_seed": self.child_seed,
            "condition": self.condition,
            "controller": self.controller,
        }


@dataclass(frozen=True, slots=True)
class DiscoveryRunArtifact:
    identity: RunIdentity
    technical_status: str
    config_sha256: str
    source_sha256: str
    upstream_sha256: dict[str, str]
    arena_sha256: dict[str, str]
    frozen_state_sha256_before: str
    frozen_state_sha256_after: str
    metrics: RunMetrics
    resources: Mapping[str, JsonValue]
    actions: Sequence[Mapping[str, JsonValue]]
    runtime: Mapping[str, JsonValue]
    notes: Sequence[str] = ()

    def __post_init__(self) -> None:
        if self.technical_status not in {"PASS", "FAILED_TECHNICAL"}:
            raise ValueError("unknown technical status")
        for name, value in {
            "config_sha256": self.config_sha256,
            "source_sha256": self.source_sha256,
            "frozen_state_sha256_before": self.frozen_state_sha256_before,
            "frozen_state_sha256_after": self.frozen_state_sha256_after,
            **{f"upstream:{key}": value for key, value in self.upstream_sha256.items()},
            **{f"arena:{key}": value for key, value in self.arena_sha256.items()},
        }.items():
            if not _is_sha256(value):
                raise ValueError(f"{name} is not a lowercase SHA-256")
        if self.technical_status == "PASS" and (
            self.frozen_state_sha256_before != self.frozen_state_sha256_after
        ):
            raise ValueError("a passing frozen pass must preserve the full state hash")
        _ensure_json(self.resources)
        _ensure_json(self.actions)
        _ensure_json(self.runtime)
        for index, action in enumerate(self.actions):
            _validate_action_audit(action, index=index)

    def to_dict(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "schema_version": RUN_SCHEMA,
            "phase": "5-SOL.1-CAPABILITY-PILOT",
            "experiment_scope": "CAPABILITY_PILOT",
            "evidence_status": EVIDENCE_STATUS,
            "results_observed": True,
            "confirmatory_claims_allowed": False,
            "campaign_claims_allowed": False,
            "external_suite_accessed": False,
            "technical_status": self.technical_status,
            "identity": self.identity.to_dict(),
            "config_sha256": self.config_sha256,
            "source_sha256": self.source_sha256,
            "upstream_sha256": dict(sorted(self.upstream_sha256.items())),
            "arena_sha256": dict(sorted(self.arena_sha256.items())),
            "frozen_state_sha256_before": self.frozen_state_sha256_before,
            "frozen_state_sha256_after": self.frozen_state_sha256_after,
            "metrics": self.metrics.to_dict(),
            "resources": dict(self.resources),
            "actions": [dict(item) for item in self.actions],
            "runtime": dict(self.runtime),
            "notes": list(self.notes),
        }
        payload["artifact_payload_sha256"] = json_sha256(payload)
        return payload

    def write(self, path: Path) -> str:
        """Atomically publish one immutable artifact, refusing any overwrite."""

        payload = self.to_dict()
        text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            # A hard link is an atomic no-clobber publish inside the destination
            # directory.  Unlike a check followed by os.replace, concurrent jobs
            # cannot silently overwrite one another.
            os.link(temporary, path)
            directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            directory_descriptor = os.open(path.parent, directory_flags)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        finally:
            if temporary.exists():
                temporary.unlink()
        return file_sha256(path)


def load_run_artifact(path: Path) -> dict[str, JsonValue]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("run artifact must be an object")
    payload = cast(dict[str, JsonValue], raw)
    if payload.get("schema_version") != RUN_SCHEMA:
        raise ValueError("unsupported run artifact schema")
    stored = payload.get("artifact_payload_sha256")
    if not isinstance(stored, str) or not _is_sha256(stored):
        raise ValueError("missing artifact payload hash")
    without_hash = dict(payload)
    del without_hash["artifact_payload_sha256"]
    if json_sha256(without_hash) != stored:
        raise ValueError("run artifact payload hash mismatch")
    if payload.get("evidence_status") != EVIDENCE_STATUS:
        raise ValueError("artifact evidence status mismatch")
    if payload.get("confirmatory_claims_allowed") is not False:
        raise ValueError("discovery artifact cannot allow confirmatory claims")
    if payload.get("external_suite_accessed") is not False:
        raise ValueError("external suite access is forbidden")
    if (
        payload.get("phase") != "5-SOL.1-CAPABILITY-PILOT"
        or payload.get("experiment_scope") != "CAPABILITY_PILOT"
        or payload.get("campaign_claims_allowed") is not False
    ):
        raise ValueError("artifact is not an explicit capability pilot")
    before = payload.get("frozen_state_sha256_before")
    after = payload.get("frozen_state_sha256_after")
    if payload.get("technical_status") == "PASS" and before != after:
        raise ValueError("frozen inference mutated state")
    raw_actions = payload.get("actions")
    if not isinstance(raw_actions, list):
        raise TypeError("actions must be a list")
    for index, action in enumerate(raw_actions):
        if not isinstance(action, Mapping):
            raise TypeError(f"action {index} must be an object")
        _validate_action_audit(cast(Mapping[str, JsonValue], action), index=index)
    return payload


_ACTION_FIELDS: Final = {
    "schema_version",
    "decision",
    "pass",
    "stage",
    "global_update",
    "layout",
    "proposal",
    "execution",
    "observation",
    "legal_actions",
    "behavior",
    "reward",
    "constraints",
    "controller",
    "state",
    "transition",
    "resource_sham",
}
_OPTION_VALUES: Final = {
    "NOOP",
    "DORMANT",
    "REUSE",
    "EXPRESS",
    "MATURE",
    "PROTECT",
    "PRUNE",
    "ROLLBACK",
}


def _validate_action_audit(action: Mapping[str, JsonValue], *, index: int) -> None:
    if set(action) != _ACTION_FIELDS:
        missing = sorted(_ACTION_FIELDS - set(action))
        unknown = sorted(set(action) - _ACTION_FIELDS)
        raise ValueError(f"action {index} schema mismatch; missing={missing}, unknown={unknown}")
    if action["schema_version"] != ACTION_AUDIT_SCHEMA:
        raise ValueError(f"action {index} has an unsupported schema")
    for name in ("decision", "global_update"):
        value = action[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"action {index}.{name} must be a non-negative integer")
    for name in ("pass", "stage", "layout"):
        if not isinstance(action[name], str) or not action[name]:
            raise ValueError(f"action {index}.{name} must be a non-empty string")
    if action["pass"] not in {"ACQUISITION_DISCOVERY", "RECOVERY_DEPLOYMENT"}:
        raise ValueError(f"action {index} has an invalid pass")
    if not isinstance(action["resource_sham"], bool):
        raise TypeError(f"action {index}.resource_sham must be boolean")

    proposal = _strict_object(
        action["proposal"], {"action_id", "option", "plan_sha256"}, f"action {index}.proposal"
    )
    execution = _strict_object(
        action["execution"],
        {"option", "accepted", "shield_reason", "plan_sha256"},
        f"action {index}.execution",
    )
    for payload, prefix in ((proposal, "proposal"), (execution, "execution")):
        if not isinstance(payload["option"], str) or not payload["option"]:
            raise ValueError(f"action {index}.{prefix}.option must be a string")
        _require_sha256(payload["plan_sha256"], f"action {index}.{prefix}.plan_sha256")
    if not isinstance(proposal["action_id"], str) or not proposal["action_id"]:
        raise ValueError(f"action {index}.proposal.action_id must be a string")
    if not isinstance(execution["accepted"], bool):
        raise TypeError(f"action {index}.execution.accepted must be boolean")
    if not isinstance(execution["shield_reason"], str) or not execution["shield_reason"]:
        raise ValueError(f"action {index}.execution.shield_reason must be a string")

    observation = _strict_object(
        action["observation"],
        {"schema_sha256", "feature_names", "vector", "vector_sha256"},
        f"action {index}.observation",
    )
    _require_sha256(observation["schema_sha256"], f"action {index}.observation.schema")
    _require_sha256(observation["vector_sha256"], f"action {index}.observation.vector")
    names = observation["feature_names"]
    vector = observation["vector"]
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"action {index}.observation feature names are invalid")
    if not isinstance(vector, list) or len(vector) != len(names):
        raise ValueError(f"action {index}.observation vector has the wrong length")
    _finite_numbers(vector, f"action {index}.observation.vector")
    if json_sha256(cast(JsonValue, vector)) != observation["vector_sha256"]:
        raise ValueError(f"action {index}.observation vector hash mismatch")
    if json_sha256(cast(JsonValue, names)) != observation["schema_sha256"]:
        raise ValueError(f"action {index}.observation schema hash mismatch")

    legal = _strict_object(
        action["legal_actions"], {"options", "mask"}, f"action {index}.legal_actions"
    )
    options = legal["options"]
    mask = legal["mask"]
    if (
        not isinstance(options, list)
        or not options
        or not all(isinstance(option, str) and option for option in options)
        or len(set(options)) != len(options)
        or not isinstance(mask, list)
        or len(mask) != len(options)
        or not all(isinstance(value, bool) for value in mask)
    ):
        raise ValueError(f"action {index}.legal_actions is invalid")
    if "NOOP" not in options or not mask[options.index("NOOP")]:
        raise ValueError(f"action {index} must keep NOOP legal")
    if set(options) != _OPTION_VALUES:
        raise ValueError(f"action {index} must audit the complete lifecycle option set")
    proposal_option = cast(str, proposal["option"])
    execution_option = cast(str, execution["option"])
    if proposal_option not in _OPTION_VALUES or execution_option not in _OPTION_VALUES:
        raise ValueError(f"action {index} contains an unknown lifecycle option")
    if not mask[options.index(proposal_option)]:
        raise ValueError(f"action {index} proposed an option outside its legal mask")
    if execution["accepted"] is True:
        if execution_option != proposal_option:
            raise ValueError(f"action {index} accepted a different option than proposed")
    elif execution_option != "NOOP":
        raise ValueError(f"action {index} rejected proposals must execute the NOOP shield")

    behavior = _strict_object(
        action["behavior"],
        {"action_propensity", "option_propensity", "fallback"},
        f"action {index}.behavior",
    )
    for name in ("action_propensity", "option_propensity"):
        value = _finite_number(behavior[name], f"action {index}.behavior.{name}")
        if not 0.0 < value <= 1.0:
            raise ValueError(f"action {index}.behavior.{name} must lie in (0, 1]")
    if not isinstance(behavior["fallback"], bool):
        raise TypeError(f"action {index}.behavior.fallback must be boolean")

    reward = action["reward"]
    if reward is not None:
        _validate_reward(_mapping(reward, f"action {index}.reward"), index=index)
    if action["pass"] == "ACQUISITION_DISCOVERY" and reward is None:
        raise ValueError(f"action {index} acquisition is missing paired bandit evidence")
    if action["pass"] == "RECOVERY_DEPLOYMENT" and reward is not None:
        raise ValueError(f"action {index} recovery cannot consume discovery potential outcomes")
    _validate_constraints(
        _mapping(action["constraints"], f"action {index}.constraints"), index=index
    )
    _validate_controller(_mapping(action["controller"], f"action {index}.controller"), index=index)
    state = _strict_object(
        action["state"],
        {
            "pre_state_sha256",
            "post_state_sha256",
            "pre_plan_sha256",
            "post_plan_sha256",
            "candidate_branch_sha256",
            "noop_branch_sha256",
            "shadow_batches_sha256",
            "rng_sha256",
        },
        f"action {index}.state",
    )
    required_state_hashes = {
        "pre_state_sha256",
        "post_state_sha256",
        "pre_plan_sha256",
        "post_plan_sha256",
    }
    for name, value in state.items():
        if name in required_state_hashes or value is not None:
            _require_sha256(value, f"action {index}.state.{name}")
    branch_hashes = {
        "candidate_branch_sha256",
        "noop_branch_sha256",
        "shadow_batches_sha256",
        "rng_sha256",
    }
    if action["pass"] == "ACQUISITION_DISCOVERY" and any(
        state[name] is None for name in branch_hashes
    ):
        raise ValueError(f"action {index} acquisition is missing twin/RNG hashes")
    if action["pass"] == "RECOVERY_DEPLOYMENT" and any(
        state[name] is not None for name in branch_hashes
    ):
        raise ValueError(f"action {index} recovery must not claim unexecuted shadow twins")
    if execution["plan_sha256"] != state["post_plan_sha256"]:
        raise ValueError(f"action {index} execution/post-plan hashes disagree")
    if execution["accepted"] is True:
        if proposal["plan_sha256"] != state["post_plan_sha256"]:
            raise ValueError(f"action {index} accepted proposal/post-plan hashes disagree")
    elif state["pre_plan_sha256"] != state["post_plan_sha256"]:
        raise ValueError(f"action {index} NOOP shield changed the implantation plan")
    transition = action["transition"]
    cql_evidence = _mapping(action["controller"], f"action {index}.controller")["cql"]
    if (
        action["pass"] == "ACQUISITION_DISCOVERY"
        and cql_evidence is not None
        and transition is None
    ):
        raise ValueError(f"action {index} lifecycle acquisition lacks a factual transition")
    if action["pass"] == "RECOVERY_DEPLOYMENT" and transition is not None:
        raise ValueError(f"action {index} recovery deployment cannot update replay online")
    if transition is not None:
        transition_payload = _mapping(transition, f"action {index}.transition")
        _validate_transition(transition_payload, index=index)
        if transition_payload["action"] != execution_option:
            raise ValueError(f"action {index} transition did not record the executed option")
        transition_propensity = _finite_number(
            transition_payload["behavior_propensity"],
            f"action {index}.transition.behavior_propensity",
        )
        expected_propensity = (
            _finite_number(behavior["option_propensity"], "behavior.option_propensity")
            if execution["accepted"] is True
            else 1.0
        )
        if not math.isclose(
            transition_propensity,
            expected_propensity,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ):
            raise ValueError(f"action {index} transition shield propensity is inconsistent")
        factual_reward = _mapping(
            transition_payload["factual_reward"],
            f"action {index}.transition.factual_reward",
        )
        if factual_reward["accepted"] != execution["accepted"]:
            raise ValueError(f"action {index} transition accepted flag mismatch")
        deployed_key = (
            "candidate_branch_sha256" if execution["accepted"] is True else "noop_branch_sha256"
        )
        if state[deployed_key] != factual_reward["deployed_branch_sha256"]:
            raise ValueError(f"action {index} transition deployed-branch hash mismatch")


def _validate_reward(payload: Mapping[str, JsonValue], *, index: int) -> None:
    expected = {
        "pair_sha256",
        "prequential_block_sha256",
        "retention_block_sha256",
        "candidate_before",
        "candidate_after",
        "noop_before",
        "noop_after",
        "candidate_retention",
        "noop_retention",
        "acquisition_auc_delta",
        "retention_delta",
        "insertion_shock",
        "structural_churn",
        "weights",
        "total",
        "audit_sha256",
    }
    strict = _strict_keys(payload, expected, f"action {index}.reward")
    for name in (
        "pair_sha256",
        "prequential_block_sha256",
        "retention_block_sha256",
        "audit_sha256",
    ):
        _require_sha256(strict[name], f"action {index}.reward.{name}")
    _finite_numbers(
        [
            strict[name]
            for name in expected
            if name
            not in {
                "pair_sha256",
                "prequential_block_sha256",
                "retention_block_sha256",
                "structural_churn",
                "weights",
                "audit_sha256",
            }
        ],
        f"action {index}.reward",
    )
    churn = strict["structural_churn"]
    if not isinstance(churn, int) or isinstance(churn, bool) or churn < 0:
        raise ValueError(f"action {index}.reward.structural_churn is invalid")
    weights = _strict_object(
        strict["weights"], {"retention", "shock", "churn"}, f"action {index}.reward.weights"
    )
    values = _finite_numbers(list(weights.values()), f"action {index}.reward.weights")
    if any(value < 0.0 for value in values):
        raise ValueError(f"action {index}.reward weights cannot be negative")
    candidate_before = _finite_number(strict["candidate_before"], "candidate_before")
    candidate_after = _finite_number(strict["candidate_after"], "candidate_after")
    noop_before = _finite_number(strict["noop_before"], "noop_before")
    noop_after = _finite_number(strict["noop_after"], "noop_after")
    acquisition = 0.5 * ((candidate_before - noop_before) + (candidate_after - noop_after))
    retention = _finite_number(
        strict["candidate_retention"], "candidate_retention"
    ) - _finite_number(strict["noop_retention"], "noop_retention")
    insertion_shock = max(0.0, noop_before - candidate_before)
    total = (
        acquisition
        + _finite_number(weights["retention"], "reward.weights.retention") * retention
        - _finite_number(weights["shock"], "reward.weights.shock") * insertion_shock
        - _finite_number(weights["churn"], "reward.weights.churn") * churn
    )
    reconstructed = {
        "acquisition_auc_delta": acquisition,
        "retention_delta": retention,
        "insertion_shock": insertion_shock,
        "total": total,
    }
    for name, expected_value in reconstructed.items():
        observed = _finite_number(strict[name], f"action {index}.reward.{name}")
        if not math.isclose(observed, expected_value, rel_tol=1.0e-9, abs_tol=1.0e-9):
            raise ValueError(f"action {index}.reward.{name} is not reconstructible")


def _validate_constraints(payload: Mapping[str, JsonValue], *, index: int) -> None:
    strict = _strict_keys(payload, {"candidate", "factual"}, f"action {index}.constraints")
    for name in ("candidate", "factual"):
        _validate_constraint_report(
            _mapping(strict[name], f"action {index}.constraints.{name}"),
            name=f"action {index}.constraints.{name}",
        )


def _validate_constraint_report(payload: Mapping[str, JsonValue], *, name: str) -> None:
    strict = _strict_keys(
        payload,
        {"budget", "observation", "margins", "violations", "feasible", "audit_sha256"},
        name,
    )
    budget_fields = {
        "max_resident_parameters": "resident_parameters",
        "max_active_parameters": "active_parameters",
        "max_training_macs": "training_macs",
        "max_inference_macs": "inference_macs",
        "max_vram_bytes": "vram_bytes",
        "max_structural_actions": "structural_actions",
        "max_insertion_shock": "insertion_shock",
        "max_forgetting": "forgetting",
    }
    budget = _strict_keys(
        _mapping(strict["budget"], f"{name}.budget"), set(budget_fields), f"{name}.budget"
    )
    observation = _strict_keys(
        _mapping(strict["observation"], f"{name}.observation"),
        set(budget_fields.values()),
        f"{name}.observation",
    )
    margins = _mapping(strict["margins"], f"{name}.margins")
    _finite_numbers(list(budget.values()), f"{name}.budget", allow_none=True)
    _finite_numbers(list(observation.values()), f"{name}.observation")
    _finite_numbers(list(margins.values()), f"{name}.margins")
    expected_margins: dict[str, float] = {}
    expected_violations: list[dict[str, JsonValue]] = []
    for budget_name, observation_name in budget_fields.items():
        raw_limit = budget[budget_name]
        if raw_limit is None:
            continue
        limit = _finite_number(raw_limit, f"{name}.{budget_name}")
        observed = _finite_number(observation[observation_name], f"{name}.{observation_name}")
        margin = limit - observed
        expected_margins[observation_name] = margin
        if margin < 0.0:
            expected_violations.append(
                {
                    "name": observation_name,
                    "observed": observed,
                    "limit": limit,
                    "excess": -margin,
                }
            )
    if set(margins) != set(expected_margins) or any(
        not math.isclose(
            _finite_number(margins[key], f"{name}.margins.{key}"),
            expected_value,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        )
        for key, expected_value in expected_margins.items()
    ):
        raise ValueError(f"{name} margins cannot be reconstructed")
    violations = strict["violations"]
    if not isinstance(violations, list):
        raise TypeError("constraint report violations must be a list")
    observed_violations: list[dict[str, JsonValue]] = []
    for violation_index, violation in enumerate(violations):
        item = _strict_object(
            violation,
            {"name", "observed", "limit", "excess"},
            f"constraint report.violations[{violation_index}]",
        )
        if not isinstance(item["name"], str) or not item["name"]:
            raise ValueError("constraint report has an invalid constraint name")
        _finite_numbers(
            [item["observed"], item["limit"], item["excess"]],
            "constraint report violation",
        )
        observed_violations.append(dict(item))
    if observed_violations != expected_violations:
        raise ValueError(f"{name} violations cannot be reconstructed")
    if not isinstance(strict["feasible"], bool):
        raise TypeError("constraint report feasible must be boolean")
    if strict["feasible"] != (not expected_violations):
        raise ValueError(f"{name} feasible flag disagrees with violations")
    stored_hash = _require_sha256(strict["audit_sha256"], "constraint report audit")
    audit_payload: dict[str, JsonValue] = {
        "schema": "phase5-sol.1-constraint-report-v1",
        "budget": dict(budget),
        "observation": dict(observation),
        "margins": dict(margins),
        "violations": cast(list[JsonValue], observed_violations),
    }
    if json_sha256(audit_payload) != stored_hash:
        raise ValueError(f"{name} audit hash mismatch")


def _validate_controller(payload: Mapping[str, JsonValue], *, index: int) -> None:
    strict = _strict_keys(payload, {"bandit", "cql"}, f"action {index}.controller")
    bandit = strict["bandit"]
    if bandit is not None:
        item = _strict_object(
            bandit,
            {
                "selected_action",
                "fallback",
                "exploratory",
                "propensity",
                "estimates",
                "policy_probabilities",
            },
            f"action {index}.controller.bandit",
        )
        if not isinstance(item["selected_action"], str) or not item["selected_action"]:
            raise ValueError(f"action {index} has an invalid bandit action")
        if not isinstance(item["fallback"], bool) or not isinstance(item["exploratory"], bool):
            raise ValueError(f"action {index} has invalid bandit flags")
        propensity = _finite_number(
            item["propensity"], f"action {index}.controller.bandit.propensity"
        )
        if not 0.0 < propensity <= 1.0:
            raise ValueError(f"action {index} has an invalid bandit propensity")
        estimates = item["estimates"]
        if not isinstance(estimates, list):
            raise ValueError(f"action {index}.controller.bandit.estimates must be a list")
        estimate_ids: list[str] = []
        for estimate in estimates:
            estimate_item = _strict_object(
                estimate,
                {"action_id", "mean", "uncertainty", "lower_confidence_bound"},
                f"action {index}.controller.bandit.estimate",
            )
            if not isinstance(estimate_item["action_id"], str):
                raise TypeError(f"action {index} has an invalid bandit estimate")
            estimate_ids.append(estimate_item["action_id"])
            numeric_estimate = _finite_numbers(
                [
                    estimate_item["mean"],
                    estimate_item["uncertainty"],
                    estimate_item["lower_confidence_bound"],
                ],
                f"action {index}.controller.bandit.estimate",
            )
            if numeric_estimate[1] < 0.0:
                raise ValueError(f"action {index} has negative bandit uncertainty")
        if len(estimate_ids) != len(set(estimate_ids)):
            raise ValueError(f"action {index} has duplicate bandit estimates")
        probabilities = _mapping(
            item["policy_probabilities"], f"action {index}.controller.bandit.probabilities"
        )
        probability_values = _finite_numbers(
            list(probabilities.values()), f"action {index}.bandit probabilities"
        )
        if not probabilities or not set(probabilities) <= set(estimate_ids):
            raise ValueError(f"action {index} bandit probabilities lack matching estimates")
        if any(value < 0.0 or value > 1.0 for value in probability_values) or not math.isclose(
            sum(probability_values), 1.0, rel_tol=1.0e-9, abs_tol=1.0e-9
        ):
            raise ValueError(f"action {index} bandit probabilities are not normalized")
        selected_action = item["selected_action"]
        if selected_action not in probabilities or not math.isclose(
            propensity,
            _finite_number(probabilities[selected_action], "selected bandit probability"),
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ):
            raise ValueError(f"action {index} bandit selected propensity is inconsistent")
    cql = strict["cql"]
    if cql is not None:
        item = _strict_object(
            cql,
            {
                "selected_option",
                "fallback",
                "advantage_lcb",
                "out_of_support",
                "selected_action_support",
                "mean_q",
                "uncertainty_q",
            },
            f"action {index}.controller.cql",
        )
        if item["selected_option"] not in _OPTION_VALUES:
            raise ValueError(f"action {index} has an invalid CQL option")
        if not isinstance(item["fallback"], bool) or not isinstance(item["out_of_support"], bool):
            raise ValueError(f"action {index} has invalid CQL flags")
        if item["advantage_lcb"] is not None:
            _finite_number(item["advantage_lcb"], f"action {index}.controller.cql.lcb")
        support = item["selected_action_support"]
        if not isinstance(support, int) or isinstance(support, bool) or support < 0:
            raise ValueError(f"action {index} has invalid CQL support")
        q_payloads: dict[str, Mapping[str, JsonValue]] = {}
        for name in ("mean_q", "uncertainty_q"):
            values = _mapping(item[name], f"action {index}.controller.cql.{name}")
            q_payloads[name] = values
            numeric = _finite_numbers(
                list(values.values()), f"action {index}.controller.cql.{name}"
            )
            if not values or not set(values) <= _OPTION_VALUES or "NOOP" not in values:
                raise ValueError(f"action {index} CQL Q support keys are invalid")
            if name == "uncertainty_q" and any(value < 0.0 for value in numeric):
                raise ValueError(f"action {index} CQL uncertainty cannot be negative")
        if set(q_payloads["mean_q"]) != set(q_payloads["uncertainty_q"]):
            raise ValueError(f"action {index} CQL Q/uncertainty support differs")
        selected_option = item["selected_option"]
        if selected_option not in q_payloads["mean_q"]:
            raise ValueError(f"action {index} selected CQL option has no Q evidence")
        if item["fallback"] is True and selected_option != "NOOP":
            raise ValueError(f"action {index} CQL fallback must select NOOP")


def _validate_transition(payload: Mapping[str, JsonValue], *, index: int) -> None:
    strict = _strict_keys(
        payload,
        {
            "action",
            "reward",
            "factual_reward",
            "duration",
            "terminal",
            "behavior_propensity",
            "next_observation_sha256",
            "reward_audit_sha256",
            "constraint_audit_sha256",
            "constraints_feasible",
            "cql_update",
        },
        f"action {index}.transition",
    )
    if not isinstance(strict["action"], str) or not strict["action"]:
        raise ValueError(f"action {index}.transition.action must be a string")
    if strict["action"] not in _OPTION_VALUES:
        raise ValueError(f"action {index}.transition.action is unknown")
    transition_reward = _finite_number(strict["reward"], f"action {index}.transition.reward")
    factual = _validate_factual_reward(
        _mapping(strict["factual_reward"], f"action {index}.transition.factual_reward"),
        index=index,
    )
    if strict["action"] != factual["executed_action"]:
        raise ValueError(f"action {index}.transition factual action mismatch")
    if not math.isclose(
        transition_reward,
        cast(float, factual["total"]),
        rel_tol=1.0e-9,
        abs_tol=1.0e-9,
    ):
        raise ValueError(f"action {index}.transition factual reward mismatch")
    duration = strict["duration"]
    if not isinstance(duration, int) or isinstance(duration, bool) or duration < 1:
        raise ValueError(f"action {index}.transition.duration must be positive")
    for name in ("terminal", "constraints_feasible"):
        if not isinstance(strict[name], bool):
            raise TypeError(f"action {index}.transition.{name} must be boolean")
    propensity = _finite_number(
        strict["behavior_propensity"], f"action {index}.transition.behavior_propensity"
    )
    if not 0.0 < propensity <= 1.0:
        raise ValueError(f"action {index}.transition propensity is invalid")
    for name in ("next_observation_sha256", "reward_audit_sha256", "constraint_audit_sha256"):
        _require_sha256(strict[name], f"action {index}.transition.{name}")
    if strict["reward_audit_sha256"] != factual["audit_sha256"]:
        raise ValueError(f"action {index}.transition factual reward hash mismatch")
    update = strict["cql_update"]
    if update is not None:
        values = _strict_object(
            update,
            {"loss", "td_loss", "conservative_penalty"},
            f"action {index}.transition.cql_update",
        )
        _finite_numbers(list(values.values()), f"action {index}.transition.cql_update")


def _validate_factual_reward(
    payload: Mapping[str, JsonValue], *, index: int
) -> Mapping[str, JsonValue]:
    expected = {
        "schema_version",
        "source",
        "executed_action",
        "accepted",
        "score_before",
        "score_after",
        "adaptation_delta",
        "structural_churn",
        "churn_weight",
        "total",
        "deployed_branch_sha256",
        "audit_sha256",
    }
    strict = _strict_keys(payload, expected, f"action {index}.transition.factual_reward")
    if strict["schema_version"] != "phase5-sol1-factual-option-reward-v2":
        raise ValueError(f"action {index} has an unsupported factual reward schema")
    if strict["source"] != "DEPLOYED_BRANCH_ONLY":
        raise ValueError(f"action {index} CQL reward is not factual deployed-branch evidence")
    if strict["executed_action"] not in _OPTION_VALUES:
        raise ValueError(f"action {index} factual reward has an unknown option")
    if not isinstance(strict["accepted"], bool):
        raise TypeError(f"action {index} factual reward accepted flag must be boolean")
    before = _finite_number(strict["score_before"], "factual_reward.score_before")
    after = _finite_number(strict["score_after"], "factual_reward.score_after")
    delta = _finite_number(strict["adaptation_delta"], "factual_reward.adaptation_delta")
    churn = strict["structural_churn"]
    if not isinstance(churn, int) or isinstance(churn, bool) or churn < 0:
        raise ValueError(f"action {index} factual reward churn is invalid")
    churn_weight = _finite_number(strict["churn_weight"], "factual_reward.churn_weight")
    if churn_weight < 0.0:
        raise ValueError(f"action {index} factual reward churn weight is negative")
    total = _finite_number(strict["total"], "factual_reward.total")
    if not math.isclose(delta, after - before, rel_tol=1.0e-9, abs_tol=1.0e-9):
        raise ValueError(f"action {index} factual adaptation delta is inconsistent")
    if not math.isclose(total, delta - churn_weight * churn, rel_tol=1.0e-9, abs_tol=1.0e-9):
        raise ValueError(f"action {index} factual reward total is inconsistent")
    if strict["accepted"] is False and churn != 0:
        raise ValueError(f"action {index} shielded NOOP cannot incur structural churn")
    _require_sha256(strict["deployed_branch_sha256"], "factual_reward.deployed_branch")
    stored_hash = _require_sha256(strict["audit_sha256"], "factual_reward.audit")
    evidence = dict(strict)
    del evidence["audit_sha256"]
    if json_sha256(cast(JsonValue, evidence)) != stored_hash:
        raise ValueError(f"action {index} factual reward audit hash mismatch")
    return strict


def _mapping(value: JsonValue, name: str) -> Mapping[str, JsonValue]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return value


def _strict_object(value: JsonValue, expected: set[str], name: str) -> Mapping[str, JsonValue]:
    return _strict_keys(_mapping(value, name), expected, name)


def _strict_keys(
    value: Mapping[str, JsonValue], expected: set[str], name: str
) -> Mapping[str, JsonValue]:
    if set(value) != expected:
        raise ValueError(
            f"{name} keys mismatch; missing={sorted(expected - set(value))}, "
            f"unknown={sorted(set(value) - expected)}"
        )
    return value


def _finite_number(value: JsonValue, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _finite_numbers(
    values: Sequence[JsonValue], name: str, *, allow_none: bool = False
) -> list[float]:
    result: list[float] = []
    for value in values:
        if allow_none and value is None:
            continue
        result.append(_finite_number(value, name))
    return result


def _require_sha256(value: JsonValue, name: str) -> str:
    if not _is_sha256(value):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return cast(str, value)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _ensure_json(value: object) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("artifact field is not strict JSON") from error
