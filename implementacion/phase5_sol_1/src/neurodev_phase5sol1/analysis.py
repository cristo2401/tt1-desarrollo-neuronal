"""Strict subset analysis for Phase 5-SOL.1 capability-pilot artifacts.

The statistical unit is always the historical donor. Child seeds are averaged inside a
donor before estimating a point contrast. Confidence intervals use a deterministic paired
hierarchical bootstrap: donors are resampled first, then paired child seeds within each
selected donor. Missing values are never imputed.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import statistics
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias, cast

import numpy as np

from neurodev_phase5sol1.artifacts import (
    EVIDENCE_STATUS,
    JsonValue,
    canonical_json,
    file_sha256,
    json_sha256,
    load_run_artifact,
)

ANALYSIS_SCHEMA: Final = "phase5-sol1-capability-pilot-analysis-v2"
MetricValue: TypeAlias = float | None
Cell: TypeAlias = tuple[str, str]

_TOP_LEVEL_FIELDS: Final = {
    "schema_version",
    "phase",
    "experiment_scope",
    "evidence_status",
    "results_observed",
    "confirmatory_claims_allowed",
    "campaign_claims_allowed",
    "external_suite_accessed",
    "technical_status",
    "identity",
    "config_sha256",
    "source_sha256",
    "upstream_sha256",
    "arena_sha256",
    "frozen_state_sha256_before",
    "frozen_state_sha256_after",
    "metrics",
    "resources",
    "actions",
    "runtime",
    "notes",
    "artifact_payload_sha256",
}
_MACRO_FIELDS: Final = {
    "macro_acquisition_auc",
    "macro_frozen_generalization_score",
    "macro_recovery_auc",
    "macro_acquisition_peak_to_final_retention",
    "macro_frozen_generalization_gap",
    "maximum_damage",
    "capabilities",
}
_CAPABILITY_FIELDS: Final = {
    "acquisition_auc",
    "acquisition_endpoint",
    "acquisition_peak_to_final_retention",
    "frozen_generalization_score",
    "frozen_generalization_gap",
    "recovery_auc",
    "recovery_endpoint",
    "steps_to_90_percent",
}


class AnalysisError(ValueError):
    """Discovery artifacts do not support the requested strict analysis."""


@dataclass(frozen=True, slots=True)
class ParsedIdentity:
    donor_id: int
    child_seed: int
    condition: str
    controller: str
    run_id: str

    @property
    def cell(self) -> Cell:
        return (self.condition, self.controller)

    @property
    def key(self) -> tuple[int, int, str, str]:
        return (self.donor_id, self.child_seed, self.condition, self.controller)


@dataclass(frozen=True, slots=True)
class ParsedRun:
    path: Path
    artifact_file_sha256: str
    identity: ParsedIdentity
    technical_status: str
    config_sha256: str
    source_sha256: str
    upstream_sha256: dict[str, str]
    arena_sha256: dict[str, str]
    frozen_state_sha256_before: str
    frozen_state_sha256_after: str
    metrics: dict[str, MetricValue]
    capability_names: tuple[str, ...]
    numeric_resource_fields: tuple[str, ...]
    resource_metadata_fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExpectedDesignManifest:
    """Exact preregistered campaign grid; omission means subset-only analysis."""

    donors: tuple[int, ...]
    child_seeds: tuple[int, ...]
    conditions: tuple[str, ...]
    controllers: tuple[str, ...]
    config_sha256: str | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        for name, values in (
            ("donors", self.donors),
            ("child_seeds", self.child_seeds),
            ("conditions", self.conditions),
            ("controllers", self.controllers),
        ):
            if not values or len(values) != len(set(values)):
                raise AnalysisError(f"expected manifest {name} must be non-empty and unique")
        if any(value < 0 for value in (*self.donors, *self.child_seeds)):
            raise AnalysisError("expected manifest ids/seeds must be non-negative")
        if any(not value for value in (*self.conditions, *self.controllers)):
            raise AnalysisError("expected manifest labels cannot be empty")
        for name, value in (
            ("config_sha256", self.config_sha256),
            ("source_sha256", self.source_sha256),
        ):
            if value is not None and not _is_sha256_text(value):
                raise AnalysisError(f"expected manifest {name} must be lowercase SHA-256")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "donors": list(self.donors),
            "child_seeds": list(self.child_seeds),
            "conditions": list(self.conditions),
            "controllers": list(self.controllers),
            "config_sha256": self.config_sha256,
            "source_sha256": self.source_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ExpectedDesignManifest:
        expected = {
            "donors",
            "child_seeds",
            "conditions",
            "controllers",
            "config_sha256",
            "source_sha256",
        }
        if set(payload) != expected:
            raise AnalysisError(_key_mismatch("expected design manifest", expected, set(payload)))

        def integer_tuple(name: str) -> tuple[int, ...]:
            raw = payload[name]
            if not isinstance(raw, list) or any(
                isinstance(value, bool) or not isinstance(value, int) for value in raw
            ):
                raise AnalysisError(f"expected manifest {name} must be an integer list")
            return tuple(cast(list[int], raw))

        def string_tuple(name: str) -> tuple[str, ...]:
            raw = payload[name]
            if not isinstance(raw, list) or any(
                not isinstance(value, str) for value in raw
            ):
                raise AnalysisError(f"expected manifest {name} must be a string list")
            return tuple(cast(list[str], raw))

        hashes: dict[str, str | None] = {}
        for name in ("config_sha256", "source_sha256"):
            raw_hash = payload[name]
            if raw_hash is not None and not isinstance(raw_hash, str):
                raise AnalysisError(f"expected manifest {name} must be a string or null")
            hashes[name] = raw_hash
        return cls(
            donors=integer_tuple("donors"),
            child_seeds=integer_tuple("child_seeds"),
            conditions=string_tuple("conditions"),
            controllers=string_tuple("controllers"),
            config_sha256=hashes["config_sha256"],
            source_sha256=hashes["source_sha256"],
        )


def load_expected_design_manifest(path: Path) -> ExpectedDesignManifest:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisError(f"cannot read expected design manifest: {path}") from error
    if not isinstance(raw, Mapping):
        raise AnalysisError("expected design manifest root must be an object")
    return ExpectedDesignManifest.from_dict(cast(Mapping[str, object], raw))


@dataclass(frozen=True, slots=True)
class ValidatedDesign:
    runs: tuple[ParsedRun, ...]
    donors: tuple[int, ...]
    child_seeds: tuple[int, ...]
    conditions: tuple[str, ...]
    controllers: tuple[str, ...]
    capabilities: tuple[str, ...]
    metric_names: tuple[str, ...]
    numeric_resource_fields: tuple[str, ...]
    resource_metadata_fields: tuple[str, ...]
    config_sha256: str
    source_sha256: str
    upstream_sha256_by_donor: dict[str, dict[str, str]]
    arena_sha256_by_donor_child: dict[str, dict[str, str]]
    preintervention_state_sha256_by_donor_child_controller: dict[str, str]
    scope: str
    expected_manifest_sha256: str | None

    @property
    def expected_runs(self) -> int:
        return (
            len(self.donors) * len(self.child_seeds) * len(self.conditions) * len(self.controllers)
        )


def discover_run_artifacts(root: Path) -> tuple[Path, ...]:
    """Return every JSON input; non-run JSON fails later instead of being skipped."""

    resolved = root.resolve()
    if resolved.is_file():
        return (resolved,)
    if not resolved.is_dir():
        raise AnalysisError(f"artifact input does not exist: {resolved}")
    paths = tuple(sorted(path.resolve() for path in resolved.rglob("*.json")))
    if not paths:
        raise AnalysisError(f"no JSON run artifacts found under {resolved}")
    return paths


def parse_run_artifact(path: Path) -> ParsedRun:
    """Load through artifacts.py, then enforce its complete scientific schema."""

    try:
        payload = load_run_artifact(path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise AnalysisError(f"invalid run artifact {path}: {error}") from error
    if set(payload) != _TOP_LEVEL_FIELDS:
        raise AnalysisError(_key_mismatch("run artifact", _TOP_LEVEL_FIELDS, set(payload)))
    if (
        payload.get("phase") != "5-SOL.1-CAPABILITY-PILOT"
        or payload.get("experiment_scope") != "CAPABILITY_PILOT"
        or payload.get("results_observed") is not True
    ):
        raise AnalysisError("artifact phase/results_observed flags are invalid")
    if payload.get("evidence_status") != EVIDENCE_STATUS:
        raise AnalysisError("artifact is not retrospective contaminated discovery evidence")
    if (
        payload.get("confirmatory_claims_allowed") is not False
        or payload.get("campaign_claims_allowed") is not False
        or payload.get("external_suite_accessed") is not False
    ):
        raise AnalysisError("discovery artifact has invalid confirmatory/external flags")

    identity = _parse_identity(_object(payload["identity"], "identity"))
    status = _string(payload["technical_status"], "technical_status")
    if status not in {"PASS", "FAILED_TECHNICAL"}:
        raise AnalysisError("unknown technical_status")
    frozen_before = _sha256(payload["frozen_state_sha256_before"], "frozen_state_sha256_before")
    frozen_after = _sha256(payload["frozen_state_sha256_after"], "frozen_state_sha256_after")
    if status == "PASS" and frozen_before != frozen_after:
        raise AnalysisError("passing frozen inference changed state")
    _validate_actions(payload["actions"])
    _object(payload["runtime"], "runtime")
    _validate_notes(payload["notes"])
    metrics, capabilities = _parse_metrics(_object(payload["metrics"], "metrics"))
    resource_metrics, metadata_fields = _parse_resources(_object(payload["resources"], "resources"))
    overlap = set(metrics) & set(resource_metrics)
    if overlap:
        raise AnalysisError(f"resource metrics collide with outcomes: {sorted(overlap)}")
    metrics.update(resource_metrics)
    return ParsedRun(
        path=path.resolve(),
        artifact_file_sha256=file_sha256(path),
        identity=identity,
        technical_status=status,
        config_sha256=_sha256(payload["config_sha256"], "config_sha256"),
        source_sha256=_sha256(payload["source_sha256"], "source_sha256"),
        upstream_sha256=_sha256_mapping(payload["upstream_sha256"], "upstream_sha256"),
        arena_sha256=_sha256_mapping(payload["arena_sha256"], "arena_sha256"),
        frozen_state_sha256_before=frozen_before,
        frozen_state_sha256_after=frozen_after,
        metrics=metrics,
        capability_names=capabilities,
        numeric_resource_fields=tuple(sorted(resource_metrics)),
        resource_metadata_fields=tuple(sorted(metadata_fields)),
    )


def validate_balanced_design(
    runs: Sequence[ParsedRun],
    *,
    expected_manifest: ExpectedDesignManifest | None = None,
) -> ValidatedDesign:
    """Validate an observed factorial; only a manifest establishes completeness."""

    if not runs:
        raise AnalysisError("at least one run is required")
    ordered = tuple(sorted(runs, key=lambda run: run.identity.key))
    identities = [run.identity.key for run in ordered]
    if len(identities) != len(set(identities)):
        duplicates = sorted(key for key in set(identities) if identities.count(key) > 1)
        raise AnalysisError(f"duplicate run identities: {duplicates}")
    failures = [run.identity.run_id for run in ordered if run.technical_status != "PASS"]
    if failures:
        raise AnalysisError(
            "technical failures cannot be dropped or imputed: " + ", ".join(failures)
        )

    donors = tuple(sorted({run.identity.donor_id for run in ordered}))
    children = tuple(sorted({run.identity.child_seed for run in ordered}))
    conditions = tuple(sorted({run.identity.condition for run in ordered}))
    controllers = tuple(sorted({run.identity.controller for run in ordered}))
    if expected_manifest is None:
        expected = set(itertools.product(donors, children, conditions, controllers))
        scope = "OBSERVED_SUBSET_ONLY"
        expected_manifest_sha256 = None
    else:
        expected = set(
            itertools.product(
                expected_manifest.donors,
                expected_manifest.child_seeds,
                expected_manifest.conditions,
                expected_manifest.controllers,
            )
        )
        scope = "EXPECTED_MANIFEST_STRICT"
        expected_manifest_sha256 = json_sha256(expected_manifest.to_dict())
    observed = set(identities)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise AnalysisError(
            f"unbalanced donor x child_seed x condition x controller design; "
            f"missing={missing}, extra={extra}"
        )

    first = ordered[0]
    for run in ordered[1:]:
        if set(run.metrics) != set(first.metrics):
            raise AnalysisError(
                f"metric schema differs in {run.identity.run_id}; null must be explicit"
            )
        if run.capability_names != first.capability_names:
            raise AnalysisError(f"capability schema differs in {run.identity.run_id}")
        if run.numeric_resource_fields != first.numeric_resource_fields:
            raise AnalysisError(f"numeric resource schema differs in {run.identity.run_id}")
        if run.resource_metadata_fields != first.resource_metadata_fields:
            raise AnalysisError(f"resource metadata schema differs in {run.identity.run_id}")
        if run.config_sha256 != first.config_sha256:
            raise AnalysisError("runs do not share one discovery config snapshot")
        if run.source_sha256 != first.source_sha256:
            raise AnalysisError("runs do not share one source snapshot")
    if expected_manifest is not None:
        if (
            expected_manifest.config_sha256 is not None
            and first.config_sha256 != expected_manifest.config_sha256
        ):
            raise AnalysisError("runs do not match the expected manifest config snapshot")
        if (
            expected_manifest.source_sha256 is not None
            and first.source_sha256 != expected_manifest.source_sha256
        ):
            raise AnalysisError("runs do not match the expected manifest source snapshot")

    upstream_by_donor: dict[str, dict[str, str]] = {}
    for donor_id in donors:
        donor_runs = [run for run in ordered if run.identity.donor_id == donor_id]
        upstream = donor_runs[0].upstream_sha256
        if any(run.upstream_sha256 != upstream for run in donor_runs[1:]):
            raise AnalysisError(f"upstream hashes change within donor {donor_id}")
        upstream_by_donor[str(donor_id)] = dict(sorted(upstream.items()))

    arena_by_donor_child: dict[str, dict[str, str]] = {}
    for donor_id in donors:
        for child_seed in children:
            block = [
                run
                for run in ordered
                if run.identity.donor_id == donor_id and run.identity.child_seed == child_seed
            ]
            arena = block[0].arena_sha256
            if any(run.arena_sha256 != arena for run in block[1:]):
                raise AnalysisError(
                    "arena hashes change across condition/controller within "
                    f"donor {donor_id}, child_seed {child_seed}"
                )
            arena_by_donor_child[f"d{donor_id}-s{child_seed}"] = dict(sorted(arena.items()))

    preintervention_by_donor_child_controller: dict[str, str] = {}
    for donor_id in donors:
        for child_seed in children:
            for controller in controllers:
                block = [
                    run
                    for run in ordered
                    if run.identity.donor_id == donor_id
                    and run.identity.child_seed == child_seed
                    and run.identity.controller == controller
                ]
                frozen_states = {
                    run.frozen_state_sha256_before
                    for run in block
                }
                if len(frozen_states) != 1:
                    raise AnalysisError(
                        "pre-intervention donor state differs across recovery conditions within "
                        f"donor {donor_id}, child_seed {child_seed}, controller {controller}"
                    )
                key = f"d{donor_id}-s{child_seed}-c{controller}"
                preintervention_by_donor_child_controller[key] = next(iter(frozen_states))

    return ValidatedDesign(
        runs=ordered,
        donors=donors,
        child_seeds=children,
        conditions=conditions,
        controllers=controllers,
        capabilities=first.capability_names,
        metric_names=tuple(sorted(first.metrics)),
        numeric_resource_fields=first.numeric_resource_fields,
        resource_metadata_fields=first.resource_metadata_fields,
        config_sha256=first.config_sha256,
        source_sha256=first.source_sha256,
        upstream_sha256_by_donor=upstream_by_donor,
        arena_sha256_by_donor_child=arena_by_donor_child,
        preintervention_state_sha256_by_donor_child_controller=(
            preintervention_by_donor_child_controller
        ),
        scope=scope,
        expected_manifest_sha256=expected_manifest_sha256,
    )


def analyze_discovery(
    artifact_paths: Sequence[Path],
    *,
    bootstrap_seed: int = 50_901,
    bootstrap_replicates: int = 10_000,
    expected_manifest: ExpectedDesignManifest | None = None,
) -> dict[str, JsonValue]:
    """Analyze a pilot subset; completeness requires an explicit expected manifest."""

    if bootstrap_seed < 0:
        raise AnalysisError("bootstrap seed must be non-negative")
    if bootstrap_replicates < 100:
        raise AnalysisError("hierarchical bootstrap requires at least 100 replicates")
    paths = tuple(Path(path).resolve() for path in artifact_paths)
    if len(paths) != len(set(paths)):
        raise AnalysisError("artifact path list contains duplicates")
    design = validate_balanced_design(
        tuple(parse_run_artifact(path) for path in paths),
        expected_manifest=expected_manifest,
    )
    index = {
        (
            run.identity.condition,
            run.identity.controller,
            run.identity.donor_id,
            run.identity.child_seed,
        ): run
        for run in design.runs
    }

    cell_summaries: list[JsonValue] = []
    for condition in design.conditions:
        for controller in design.controllers:
            metrics = {
                metric: _cell_metric_summary(
                    index,
                    design,
                    (condition, controller),
                    metric,
                )
                for metric in design.metric_names
            }
            cell_summaries.append(
                {
                    "condition": condition,
                    "controller": controller,
                    "metrics": cast(dict[str, JsonValue], metrics),
                }
            )

    contrasts: list[JsonValue] = []
    underpowered = len(design.donors) < 6 or any(
        _cell_summary_underpowered(summary) for summary in cell_summaries
    )
    for controller in design.controllers:
        for left, right in itertools.combinations(design.conditions, 2):
            contrast = _contrast(
                index,
                design,
                family="CONDITION_WITHIN_CONTROLLER",
                left=(left, controller),
                right=(right, controller),
                bootstrap_seed=bootstrap_seed,
                bootstrap_replicates=bootstrap_replicates,
            )
            underpowered = underpowered or _contrast_underpowered(contrast)
            contrasts.append(contrast)
    for condition in design.conditions:
        for left, right in itertools.combinations(design.controllers, 2):
            contrast = _contrast(
                index,
                design,
                family="CONTROLLER_WITHIN_CONDITION",
                left=(condition, left),
                right=(condition, right),
                bootstrap_seed=bootstrap_seed,
                bootstrap_replicates=bootstrap_replicates,
            )
            underpowered = underpowered or _contrast_underpowered(contrast)
            contrasts.append(contrast)

    payload: dict[str, JsonValue] = {
        "schema_version": ANALYSIS_SCHEMA,
        "phase": "5-SOL.1-CAPABILITY-PILOT",
        "experiment_scope": "CAPABILITY_PILOT",
        "analysis_status": (
            "EXPECTED_DESIGN_VALIDATED_PILOT_ANALYSIS"
            if design.scope == "EXPECTED_MANIFEST_STRICT"
            else "CAPABILITY_PILOT_SUBSET_ANALYSIS"
        ),
        "evidence_status": EVIDENCE_STATUS,
        "retrospective": True,
        "results_observed": True,
        "confirmatory_claims_allowed": False,
        "campaign_claims_allowed": False,
        "external_suite_accessed": False,
        "flags": [
            "RETROSPECTIVE_CONTAMINATED_DISCOVERY",
            "NOT_CONFIRMATORY",
            "CAPABILITY_PILOT_NOT_CAMPAIGN",
            *(
                ["EXPECTED_DESIGN_MANIFEST_VALIDATED"]
                if design.scope == "EXPECTED_MANIFEST_STRICT"
                else ["DESIGN_COMPLETENESS_NOT_ESTABLISHED"]
            ),
            *(["UNDERPOWERED_CONTRAST_PRESENT"] if underpowered else []),
        ],
        "design": {
            "status": (
                "MATCHED_EXPECTED_MANIFEST"
                if design.scope == "EXPECTED_MANIFEST_STRICT"
                else "BALANCED_OBSERVED_SUBSET"
            ),
            "scope": design.scope,
            "completeness_established": design.scope == "EXPECTED_MANIFEST_STRICT",
            "statistical_unit": "DONOR",
            "child_seed_handling": "MEAN_WITHIN_DONOR_BEFORE_POINT_CONTRAST",
            "null_policy": "NO_IMPUTATION; NULL_IN_ANY_CHILD_PROPAGATES_TO_DONOR_CELL",
            "donors": list(design.donors),
            "child_seeds": list(design.child_seeds),
            "conditions": list(design.conditions),
            "controllers": list(design.controllers),
            "capabilities": list(design.capabilities),
            "observed_runs": len(design.runs),
            "expected_runs": design.expected_runs,
            "minimum_donors_for_power_label": 6,
            "expected_manifest_sha256": design.expected_manifest_sha256,
        },
        "bootstrap": {
            "method": "PAIRED_HIERARCHICAL_DONOR_THEN_CHILD_SEED",
            "seed": bootstrap_seed,
            "replicates": bootstrap_replicates,
            "confidence_level": 0.95,
            "percentiles": [0.025, 0.975],
            "deterministic_per_contrast_metric_subseed": True,
        },
        "provenance": {
            "config_sha256": design.config_sha256,
            "source_sha256": design.source_sha256,
            "expected_manifest_sha256": design.expected_manifest_sha256,
            "upstream_sha256_by_donor": cast(dict[str, JsonValue], design.upstream_sha256_by_donor),
            "arena_sha256_by_donor_child": cast(
                dict[str, JsonValue], design.arena_sha256_by_donor_child
            ),
            "preintervention_state_sha256_by_donor_child_controller": cast(
                dict[str, JsonValue],
                design.preintervention_state_sha256_by_donor_child_controller,
            ),
            "artifact_files": [
                {
                    "path": str(run.path),
                    "sha256": run.artifact_file_sha256,
                    "run_id": run.identity.run_id,
                }
                for run in design.runs
            ],
        },
        "outcomes": {
            "metric_names": list(design.metric_names),
            "numeric_resource_fields": list(design.numeric_resource_fields),
            "resource_metadata_fields_not_analyzed": list(design.resource_metadata_fields),
        },
        "cell_summaries": cell_summaries,
        "paired_contrasts": contrasts,
    }
    payload["analysis_payload_sha256"] = json_sha256(payload)
    return payload


def analyze_discovery_root(
    root: Path,
    *,
    bootstrap_seed: int = 50_901,
    bootstrap_replicates: int = 10_000,
    expected_manifest: ExpectedDesignManifest | None = None,
) -> dict[str, JsonValue]:
    return analyze_discovery(
        discover_run_artifacts(root),
        bootstrap_seed=bootstrap_seed,
        bootstrap_replicates=bootstrap_replicates,
        expected_manifest=expected_manifest,
    )


def write_json_atomic(path: Path, payload: Mapping[str, JsonValue]) -> str:
    """Durably publish one JSON output and refuse concurrent/accidental overwrite."""

    strict_payload = cast(dict[str, JsonValue], dict(payload))
    # Validation occurs before opening a temporary output.
    canonical_json(strict_payload)
    text = (
        json.dumps(
            strict_payload,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    destination = path.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        directory_descriptor = os.open(destination.parent, directory_flags)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()
    return file_sha256(destination)


def _parse_identity(payload: Mapping[str, JsonValue]) -> ParsedIdentity:
    expected = {"run_id", "donor_id", "child_seed", "condition", "controller"}
    if set(payload) != expected:
        raise AnalysisError(_key_mismatch("identity", expected, set(payload)))
    donor = _integer(payload["donor_id"], "donor_id")
    child = _integer(payload["child_seed"], "child_seed")
    condition = _string(payload["condition"], "condition")
    controller = _string(payload["controller"], "controller")
    run_id = _string(payload["run_id"], "run_id")
    expected_run_id = f"d{donor}-s{child}-{condition}-{controller}"
    if donor < 0 or child < 0 or run_id != expected_run_id:
        raise AnalysisError("identity values/run_id are inconsistent")
    return ParsedIdentity(donor, child, condition, controller, run_id)


def _parse_metrics(
    payload: Mapping[str, JsonValue],
) -> tuple[dict[str, MetricValue], tuple[str, ...]]:
    if set(payload) != _MACRO_FIELDS:
        raise AnalysisError(_key_mismatch("metrics", _MACRO_FIELDS, set(payload)))
    capabilities_raw = _object(payload["capabilities"], "capabilities")
    if not capabilities_raw:
        raise AnalysisError("metrics require at least one capability")
    capabilities: dict[str, dict[str, MetricValue]] = {}
    for name, raw_metric in sorted(capabilities_raw.items()):
        if not name:
            raise AnalysisError("capability name cannot be empty")
        metric = _object(raw_metric, f"capability {name}")
        if set(metric) != _CAPABILITY_FIELDS:
            raise AnalysisError(
                _key_mismatch(f"capability {name}", _CAPABILITY_FIELDS, set(metric))
            )
        parsed: dict[str, MetricValue] = {}
        for key in sorted(_CAPABILITY_FIELDS - {"steps_to_90_percent"}):
            parsed[key] = _number(metric[key], f"{name}.{key}")
        steps = metric["steps_to_90_percent"]
        if steps is None:
            parsed["steps_to_90_percent"] = None
        else:
            value = _integer(steps, f"{name}.steps_to_90_percent")
            if value < 0:
                raise AnalysisError("steps_to_90_percent cannot be negative")
            parsed["steps_to_90_percent"] = float(value)
        capabilities[name] = parsed

    outcome: dict[str, MetricValue] = {
        "acquisition_auc": _number(payload["macro_acquisition_auc"], "macro_acquisition_auc"),
        "frozen_generalization_score": _number(
            payload["macro_frozen_generalization_score"],
            "macro_frozen_generalization_score",
        ),
        "recovery_auc": _number(payload["macro_recovery_auc"], "macro_recovery_auc"),
        "acquisition_peak_to_final_retention": _number(
            payload["macro_acquisition_peak_to_final_retention"],
            "macro_acquisition_peak_to_final_retention",
        ),
        "frozen_generalization_gap": _number(
            payload["macro_frozen_generalization_gap"],
            "macro_frozen_generalization_gap",
        ),
        "maximum_damage": _number(payload["maximum_damage"], "maximum_damage"),
        "acquisition_endpoint": statistics.fmean(
            cast(float, metric["acquisition_endpoint"]) for metric in capabilities.values()
        ),
        "recovery_endpoint": statistics.fmean(
            cast(float, metric["recovery_endpoint"]) for metric in capabilities.values()
        ),
    }
    if cast(float, outcome["maximum_damage"]) < 0.0:
        raise AnalysisError("maximum_damage cannot be negative")
    macro_checks = {
        "acquisition_auc": "acquisition_auc",
        "frozen_generalization_score": "frozen_generalization_score",
        "recovery_auc": "recovery_auc",
        "acquisition_peak_to_final_retention": ("acquisition_peak_to_final_retention"),
        "frozen_generalization_gap": "frozen_generalization_gap",
    }
    for macro_name, capability_name in macro_checks.items():
        expected = statistics.fmean(
            cast(float, metric[capability_name]) for metric in capabilities.values()
        )
        observed = cast(float, outcome[macro_name])
        if not math.isclose(observed, expected, rel_tol=1.0e-9, abs_tol=1.0e-9):
            raise AnalysisError(f"macro {macro_name} is not the unweighted capability mean")
    for capability, capability_metric in capabilities.items():
        for name, metric_value in capability_metric.items():
            outcome[f"capability.{capability}.{name}"] = metric_value
    return outcome, tuple(capabilities)


def _parse_resources(
    payload: Mapping[str, JsonValue],
) -> tuple[dict[str, MetricValue], set[str]]:
    numeric: dict[str, MetricValue] = {}
    metadata: set[str] = set()

    def visit(value: JsonValue, path: str) -> None:
        if isinstance(value, dict):
            if not value:
                raise AnalysisError(f"empty resource object at {path}")
            for key, child in sorted(value.items()):
                if not key or "." in key:
                    raise AnalysisError("resource keys must be non-empty and cannot contain dots")
                visit(child, f"{path}.{key}" if path else key)
            return
        if isinstance(value, (list, bool)):
            raise AnalysisError(f"resource field {path} must not be a list/boolean")
        full_name = f"resource.{path}"
        if value is None:
            numeric[full_name] = None
        elif isinstance(value, (int, float)):
            number = float(value)
            if not math.isfinite(number) or number < 0.0:
                raise AnalysisError(f"resource field {path} must be finite/non-negative")
            numeric[full_name] = number
        elif isinstance(value, str) and value:
            metadata.add(full_name)
        else:
            raise AnalysisError(f"unsupported resource field {path}")

    for key, value in sorted(payload.items()):
        if not key or "." in key:
            raise AnalysisError("resource keys must be non-empty and cannot contain dots")
        visit(value, key)
    if not numeric:
        raise AnalysisError("resources require at least one numeric or explicit null field")
    return numeric, metadata


def _cell_metric_summary(
    index: Mapping[tuple[str, str, int, int], ParsedRun],
    design: ValidatedDesign,
    cell: Cell,
    metric: str,
) -> dict[str, JsonValue]:
    donor_values = {
        donor: _donor_cell_value(index, design, cell, donor, metric) for donor in design.donors
    }
    present = [value for value in donor_values.values() if value is not None]
    return {
        "n_donors": len(present),
        "n_null_donors": len(design.donors) - len(present),
        "status": "ESTIMATED" if len(present) >= 6 else "UNDERPOWERED",
        "mean": statistics.fmean(present) if present else None,
        "median": statistics.median(present) if present else None,
        "standard_deviation": (statistics.stdev(present) if len(present) >= 2 else None),
        "donor_values": {str(donor): donor_values[donor] for donor in design.donors},
    }


def _donor_cell_value(
    index: Mapping[tuple[str, str, int, int], ParsedRun],
    design: ValidatedDesign,
    cell: Cell,
    donor: int,
    metric: str,
) -> MetricValue:
    values = [
        index[(cell[0], cell[1], donor, child)].metrics[metric] for child in design.child_seeds
    ]
    if any(value is None for value in values):
        return None
    return statistics.fmean(cast(float, value) for value in values)


def _contrast(
    index: Mapping[tuple[str, str, int, int], ParsedRun],
    design: ValidatedDesign,
    *,
    family: str,
    left: Cell,
    right: Cell,
    bootstrap_seed: int,
    bootstrap_replicates: int,
) -> dict[str, JsonValue]:
    metrics: dict[str, JsonValue] = {}
    for metric in design.metric_names:
        metrics[metric] = _paired_metric(
            index,
            design,
            left,
            right,
            metric,
            bootstrap_seed=bootstrap_seed,
            bootstrap_replicates=bootstrap_replicates,
            seed_label=f"{family}|{left}|{right}|{metric}",
        )
    return {
        "family": family,
        "estimand": "LEFT_MINUS_RIGHT",
        "left": {"condition": left[0], "controller": left[1]},
        "right": {"condition": right[0], "controller": right[1]},
        "metrics": metrics,
    }


def _paired_metric(
    index: Mapping[tuple[str, str, int, int], ParsedRun],
    design: ValidatedDesign,
    left: Cell,
    right: Cell,
    metric: str,
    *,
    bootstrap_seed: int,
    bootstrap_replicates: int,
    seed_label: str,
) -> dict[str, JsonValue]:
    child_pairs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    donor_effects: dict[int, MetricValue] = {}
    for donor in design.donors:
        left_values = [
            index[(left[0], left[1], donor, child)].metrics[metric] for child in design.child_seeds
        ]
        right_values = [
            index[(right[0], right[1], donor, child)].metrics[metric]
            for child in design.child_seeds
        ]
        if any(value is None for value in (*left_values, *right_values)):
            donor_effects[donor] = None
            continue
        left_array = np.asarray(cast(list[float], left_values), dtype=np.float64)
        right_array = np.asarray(cast(list[float], right_values), dtype=np.float64)
        child_pairs[donor] = (left_array, right_array)
        donor_effects[donor] = float(np.mean(left_array) - np.mean(right_array))
    effects = [cast(float, donor_effects[donor]) for donor in child_pairs]
    n = len(effects)
    low: float | None = None
    high: float | None = None
    if n:
        low, high = _hierarchical_ci(
            child_pairs,
            seed=_derived_seed(bootstrap_seed, seed_label),
            replicates=bootstrap_replicates,
        )
    return {
        "unit": "DONOR",
        "n_donors": n,
        "n_null_donors": len(design.donors) - n,
        "status": "ESTIMATED" if n >= 6 else "UNDERPOWERED",
        "mean_difference": statistics.fmean(effects) if effects else None,
        "median_difference": statistics.median(effects) if effects else None,
        "standard_deviation": statistics.stdev(effects) if len(effects) >= 2 else None,
        "fraction_positive": (
            sum(value > 0.0 for value in effects) / len(effects) if effects else None
        ),
        "ci95_low": low,
        "ci95_high": high,
        "donor_effects": {str(donor): donor_effects[donor] for donor in design.donors},
        "excluded_null_donors": [donor for donor in design.donors if donor_effects[donor] is None],
        "null_imputed": False,
    }


def _hierarchical_ci(
    child_pairs: Mapping[int, tuple[np.ndarray, np.ndarray]],
    *,
    seed: int,
    replicates: int,
) -> tuple[float, float]:
    donors = tuple(sorted(child_pairs))
    rng = np.random.default_rng(seed)
    differences = np.stack(
        [child_pairs[donor][0] - child_pairs[donor][1] for donor in donors],
        axis=0,
    )
    child_count = differences.shape[1]
    donor_draw = rng.integers(0, len(donors), size=(replicates, len(donors)))
    child_draw = rng.integers(
        0,
        child_count,
        size=(replicates, len(donors), child_count),
    )
    selected_donors = differences[donor_draw]
    selected_children = np.take_along_axis(selected_donors, child_draw, axis=2)
    estimates = selected_children.mean(axis=(1, 2))
    quantiles = np.quantile(estimates, (0.025, 0.975), method="linear")
    return float(quantiles[0]), float(quantiles[1])


def _derived_seed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _contrast_underpowered(contrast: JsonValue) -> bool:
    payload = _object(contrast, "contrast")
    metrics = _object(payload["metrics"], "contrast metrics")
    return any(
        _object(metric, "contrast metric").get("status") == "UNDERPOWERED"
        for metric in metrics.values()
    )


def _cell_summary_underpowered(summary: JsonValue) -> bool:
    payload = _object(summary, "cell summary")
    metrics = _object(payload["metrics"], "cell metrics")
    return any(
        _object(metric, "cell metric").get("status") == "UNDERPOWERED"
        for metric in metrics.values()
    )


def _validate_actions(value: JsonValue) -> None:
    if not isinstance(value, list):
        raise AnalysisError("actions must be a list")
    for index, action in enumerate(value):
        if not isinstance(action, dict):
            raise AnalysisError(f"action {index} must be an object")


def _validate_notes(value: JsonValue) -> None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise AnalysisError("notes must be a string list")


def _object(value: JsonValue, name: str) -> dict[str, JsonValue]:
    if not isinstance(value, dict):
        raise AnalysisError(f"{name} must be an object")
    return value


def _string(value: JsonValue, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise AnalysisError(f"{name} must be a non-empty string")
    return value


def _integer(value: JsonValue, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise AnalysisError(f"{name} must be an integer")
    return value


def _number(value: JsonValue, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise AnalysisError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise AnalysisError(f"{name} must be finite")
    return result


def _sha256(value: JsonValue, name: str) -> str:
    result = _string(value, name)
    if not _is_sha256_text(result):
        raise AnalysisError(f"{name} must be lowercase SHA-256")
    return result


def _is_sha256_text(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _sha256_mapping(value: JsonValue, name: str) -> dict[str, str]:
    payload = _object(value, name)
    if not payload:
        raise AnalysisError(f"{name} cannot be empty")
    return {key: _sha256(item, f"{name}.{key}") for key, item in sorted(payload.items())}


def _key_mismatch(name: str, expected: set[str], actual: set[str]) -> str:
    return (
        f"{name} keys mismatch; missing={sorted(expected - actual)}, "
        f"unknown={sorted(actual - expected)}"
    )
