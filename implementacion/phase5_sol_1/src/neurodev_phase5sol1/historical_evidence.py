"""Fail-closed catalog of structured historical evidence used by SOL.1.

This module never deserializes a model checkpoint and never discovers evaluation
partitions.  It reads only the JSON/JSONL artifacts and analysis source files named in
the pinned manifest.  Reported values are extracted from those structured artifacts;
the manifest contains paths and semantics, not copied result values.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Final

MANIFEST_SCHEMA: Final = "phase5-sol1-historical-evidence-manifest-v1"
CATALOG_SCHEMA: Final = "phase5-sol1-historical-evidence-catalog-v1"
REFERENCE_MANIFEST_SHA256: Final = (
    "1154b15e661324d36a44bd0e9a58aa9f9259e7c37801e2a3e10753ca4e91c189"
)

_MANIFEST_RELATIVE_PATH: Final = Path(
    "phase5_sol_1/configs/historical_evidence_manifest.json"
)
_PERMITTED_SUFFIXES: Final = (".json", ".jsonl", ".py")
_FORBIDDEN_PATH_PARTS: Final = {"test", "tests", "validation", "sealed"}
_SEALED_ACCESS_FLAGS: Final = {
    "official_test_loaded",
    "official_test_used",
    "legacy_validation_or_test_loaded",
    "validation_loaded",
    "test_loaded",
}


class HistoricalEvidenceError(ValueError):
    """A historical artifact failed an integrity or semantic check."""


class Comparability(StrEnum):
    DIRECT_PROTOCOL_MATCH = "DIRECT_PROTOCOL_MATCH"
    CONTEXTUAL_DIFFERENT_PROTOCOL = "CONTEXTUAL_DIFFERENT_PROTOCOL"
    EXTERNAL_PROCESS_BASELINE = "EXTERNAL_PROCESS_BASELINE"


class EvidenceStatus(StrEnum):
    STRUCTURED_VERIFIED = "STRUCTURED_VERIFIED"
    STRUCTURED_VERIFIED_NO_CI = "STRUCTURED_VERIFIED_NO_CI"


class MetricUnit(StrEnum):
    FRACTION_ACCURACY = "FRACTION_ACCURACY"
    FRACTION_ACCURACY_DELTA = "FRACTION_ACCURACY_DELTA"
    NORMALIZED_SCORE = "NORMALIZED_SCORE"
    NORMALIZED_SCORE_DELTA = "NORMALIZED_SCORE_DELTA"
    FRACTION_RETENTION = "FRACTION_RETENTION"
    NORMALIZED_AUC = "NORMALIZED_AUC"
    NORMALIZED_AUC_DELTA = "NORMALIZED_AUC_DELTA"


JsonPrimitive = None | bool | int | float | str | list["JsonPrimitive"] | dict[str, "JsonPrimitive"]


def _finite(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HistoricalEvidenceError(f"{label} must be a JSON number")
    selected = float(value)
    if not math.isfinite(selected):
        raise HistoricalEvidenceError(f"{label} must be finite")
    return selected


def _integer(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise HistoricalEvidenceError(f"{label} must be an integer >= {minimum}")
    return value


def _nonempty_string(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HistoricalEvidenceError(f"{label} must be a non-empty string")
    return value


def _mapping(value: object, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise HistoricalEvidenceError(f"{label} must be a JSON object")
    return value


def _sequence(value: object, *, label: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise HistoricalEvidenceError(f"{label} must be a JSON array")
    return value


def _exact_keys(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] | None = None,
    label: str,
) -> None:
    allowed = required | (optional or set())
    actual = set(value)
    missing = required - actual
    extra = actual - allowed
    if missing or extra:
        raise HistoricalEvidenceError(
            f"{label} has invalid keys; missing={sorted(missing)}, extra={sorted(extra)}"
        )


def _json_primitive(value: object, *, label: str = "payload") -> JsonPrimitive:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HistoricalEvidenceError(f"{label} contains a non-finite number")
        return value
    if isinstance(value, list):
        return [_json_primitive(item, label=label) for item in value]
    if isinstance(value, tuple):
        return [_json_primitive(item, label=label) for item in value]
    if isinstance(value, Mapping):
        result: dict[str, JsonPrimitive] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise HistoricalEvidenceError(f"{label} contains a non-string key")
            result[key] = _json_primitive(item, label=label)
        return result
    raise HistoricalEvidenceError(f"{label} contains non-JSON value {type(value).__name__}")


def canonical_json_bytes(value: object) -> bytes:
    """Return the one canonical byte representation used by catalog hashes."""

    primitive = _json_primitive(value)
    return json.dumps(
        primitive,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


@dataclass(frozen=True, slots=True)
class ConfidenceInterval95:
    lower: float
    upper: float
    status: str
    method: str
    resamples: int | None = None
    bootstrap_seed: int | None = None

    def __post_init__(self) -> None:
        if not all(math.isfinite(item) for item in (self.lower, self.upper)):
            raise HistoricalEvidenceError("confidence interval bounds must be finite")
        if self.lower > self.upper:
            raise HistoricalEvidenceError("confidence interval lower bound exceeds upper")
        _nonempty_string(self.status, label="confidence interval status")
        _nonempty_string(self.method, label="confidence interval method")
        if self.resamples is not None:
            _integer(self.resamples, label="confidence interval resamples", minimum=1)
        if self.bootstrap_seed is not None:
            _integer(self.bootstrap_seed, label="confidence interval seed", minimum=0)

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {
            "lower": self.lower,
            "upper": self.upper,
            "status": self.status,
            "method": self.method,
            "resamples": self.resamples,
            "bootstrap_seed": self.bootstrap_seed,
        }


@dataclass(frozen=True, slots=True)
class ObservedRange:
    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(item) for item in (self.minimum, self.maximum)):
            raise HistoricalEvidenceError("observed range must be finite")
        if self.minimum > self.maximum:
            raise HistoricalEvidenceError("observed range minimum exceeds maximum")

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {"minimum": self.minimum, "maximum": self.maximum}


@dataclass(frozen=True, slots=True)
class HistoricalMetric:
    metric_id: str
    condition: str
    semantic: str
    unit: MetricUnit
    estimate: float
    seeds: tuple[int, ...]
    n: int
    aggregation_unit: str
    higher_is_better: bool
    analysis_status: str
    evidence_status: EvidenceStatus
    source_document: str
    source_path: str
    source_sha256: str
    estimate_pointer: str
    ci95: ConfidenceInterval95 | None
    observed_range: ObservedRange | None

    def __post_init__(self) -> None:
        for label, value in (
            ("metric id", self.metric_id),
            ("condition", self.condition),
            ("semantic", self.semantic),
            ("aggregation unit", self.aggregation_unit),
            ("analysis status", self.analysis_status),
            ("source document", self.source_document),
            ("source path", self.source_path),
            ("estimate pointer", self.estimate_pointer),
        ):
            _nonempty_string(value, label=label)
        if not math.isfinite(self.estimate):
            raise HistoricalEvidenceError("metric estimate must be finite")
        if self.n != len(self.seeds) or self.n < 1:
            raise HistoricalEvidenceError("metric n must equal its explicit seed count")
        if len(set(self.seeds)) != len(self.seeds) or any(seed < 0 for seed in self.seeds):
            raise HistoricalEvidenceError("metric seeds must be unique non-negative integers")
        if len(self.source_sha256) != 64:
            raise HistoricalEvidenceError("metric source hash is not SHA256")
        if self.ci95 is None and self.observed_range is None:
            raise HistoricalEvidenceError("metric must report a CI or an observed range")
        if self.ci95 is not None:
            if not self.ci95.lower <= self.estimate <= self.ci95.upper:
                raise HistoricalEvidenceError("metric estimate lies outside its reported CI")
            if self.evidence_status is not EvidenceStatus.STRUCTURED_VERIFIED:
                raise HistoricalEvidenceError("CI-bearing metric has inconsistent evidence status")
        else:
            if self.evidence_status is not EvidenceStatus.STRUCTURED_VERIFIED_NO_CI:
                raise HistoricalEvidenceError("range-only metric has inconsistent evidence status")
        if self.observed_range is not None and not (
            self.observed_range.minimum <= self.estimate <= self.observed_range.maximum
        ):
            raise HistoricalEvidenceError("metric estimate lies outside its observed range")

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {
            "metric_id": self.metric_id,
            "condition": self.condition,
            "semantic": self.semantic,
            "unit": self.unit.value,
            "estimate": self.estimate,
            "seeds": list(self.seeds),
            "n": self.n,
            "aggregation_unit": self.aggregation_unit,
            "higher_is_better": self.higher_is_better,
            "analysis_status": self.analysis_status,
            "evidence_status": self.evidence_status.value,
            "source_document": self.source_document,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "estimate_pointer": self.estimate_pointer,
            "ci95": None if self.ci95 is None else self.ci95.to_dict(),
            "observed_range": (
                None if self.observed_range is None else self.observed_range.to_dict()
            ),
        }


@dataclass(frozen=True, slots=True)
class DocumentEvidence:
    document_id: str
    role: str
    path: str
    sha256: str

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {
            "document_id": self.document_id,
            "role": self.role,
            "path": self.path,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class SourceFileDigest:
    path: str
    sha256: str

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class SourceSetEvidence:
    aggregate_sha256: str
    files: tuple[SourceFileDigest, ...]

    @property
    def file_count(self) -> int:
        return len(self.files)

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {
            "aggregate_sha256": self.aggregate_sha256,
            "file_count": self.file_count,
            "files": [item.to_dict() for item in self.files],
        }


@dataclass(frozen=True, slots=True)
class ComparisonDeclaration:
    comparison_class: Comparability
    directly_comparable: bool
    scope: str
    execution_requirement: str
    bridge_equivalent: bool

    def __post_init__(self) -> None:
        _nonempty_string(self.scope, label="comparison scope")
        _nonempty_string(self.execution_requirement, label="execution requirement")
        if self.directly_comparable != (
            self.comparison_class is Comparability.DIRECT_PROTOCOL_MATCH
        ):
            raise HistoricalEvidenceError("comparison class contradicts directly_comparable")
        if (
            self.comparison_class is Comparability.EXTERNAL_PROCESS_BASELINE
            and (self.execution_requirement != "EXTERNAL_PROCESS" or self.bridge_equivalent)
        ):
            raise HistoricalEvidenceError(
                "external-process baselines cannot be bridge equivalents"
            )

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {
            "class": self.comparison_class.value,
            "directly_comparable": self.directly_comparable,
            "scope": self.scope,
            "execution_requirement": self.execution_requirement,
            "bridge_equivalent": self.bridge_equivalent,
        }


@dataclass(frozen=True, slots=True)
class HistoricalComparator:
    comparator_id: str
    phase: str
    comparison: ComparisonDeclaration
    claim_status: str
    documents: tuple[DocumentEvidence, ...]
    analysis_source: SourceFileDigest
    source_set: SourceSetEvidence
    metrics: tuple[HistoricalMetric, ...]

    def __post_init__(self) -> None:
        _nonempty_string(self.comparator_id, label="comparator id")
        _nonempty_string(self.phase, label="phase")
        _nonempty_string(self.claim_status, label="claim status")
        if not self.documents or not self.metrics:
            raise HistoricalEvidenceError("comparators require documents and metrics")
        if len({item.document_id for item in self.documents}) != len(self.documents):
            raise HistoricalEvidenceError("duplicate document id")
        if len({item.metric_id for item in self.metrics}) != len(self.metrics):
            raise HistoricalEvidenceError("duplicate metric id")
        if self.comparator_id == "PHASE5_89_GATED_MODAL_STAGED":
            if self.comparison.comparison_class is not Comparability.EXTERNAL_PROCESS_BASELINE:
                raise HistoricalEvidenceError("original Phase 5.89 must be external-process")
            if self.comparison.bridge_equivalent:
                raise HistoricalEvidenceError("Phase 5.89 bridge cannot be declared equivalent")

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {
            "comparator_id": self.comparator_id,
            "phase": self.phase,
            "comparison": self.comparison.to_dict(),
            "claim_status": self.claim_status,
            "documents": [item.to_dict() for item in self.documents],
            "analysis_source": self.analysis_source.to_dict(),
            "source_set": self.source_set.to_dict(),
            "metrics": [item.to_dict() for item in self.metrics],
        }


@dataclass(frozen=True, slots=True)
class HistoricalEvidenceCatalog:
    manifest_path: str
    manifest_sha256: str
    comparators: tuple[HistoricalComparator, ...]
    sealed_evaluation_access: str
    checkpoint_deserialization: str
    readme_metric_policy: str
    narrative_only_evidence: tuple[dict[str, JsonPrimitive], ...]

    def __post_init__(self) -> None:
        if len({item.comparator_id for item in self.comparators}) != len(self.comparators):
            raise HistoricalEvidenceError("duplicate comparator id")
        if len(self.comparators) < 1:
            raise HistoricalEvidenceError("catalog cannot be empty")
        if self.sealed_evaluation_access != "FORBIDDEN":
            raise HistoricalEvidenceError("sealed evaluation access must remain forbidden")
        if self.checkpoint_deserialization != "FORBIDDEN":
            raise HistoricalEvidenceError("checkpoint deserialization must remain forbidden")

    def to_dict(self) -> dict[str, JsonPrimitive]:
        return {
            "schema": CATALOG_SCHEMA,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "policy": {
                "sealed_evaluation_access": self.sealed_evaluation_access,
                "checkpoint_deserialization": self.checkpoint_deserialization,
                "readme_metric_policy": self.readme_metric_policy,
                "narrative_only_evidence": list(self.narrative_only_evidence),
            },
            "comparators": [item.to_dict() for item in self.comparators],
        }

    @property
    def catalog_sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def audited_payload(self) -> dict[str, JsonPrimitive]:
        payload = self.to_dict()
        payload["catalog_sha256"] = self.catalog_sha256
        return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise HistoricalEvidenceError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle, object_pairs_hook=_object_without_duplicate_keys)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise HistoricalEvidenceError(f"cannot read structured artifact {path}: {error}") from error
    return _mapping(value, label=str(path))


def _decode_pointer_token(token: str) -> str:
    result: list[str] = []
    index = 0
    while index < len(token):
        if token[index] != "~":
            result.append(token[index])
            index += 1
            continue
        if index + 1 >= len(token) or token[index + 1] not in {"0", "1"}:
            raise HistoricalEvidenceError(f"invalid JSON pointer escape in {token!r}")
        result.append("~" if token[index + 1] == "0" else "/")
        index += 2
    return "".join(result)


def json_pointer(document: object, pointer: str) -> object:
    """Resolve a strict RFC 6901 pointer and fail when any component is absent."""

    if pointer == "":
        return document
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise HistoricalEvidenceError(f"invalid JSON pointer {pointer!r}")
    current = document
    for encoded in pointer[1:].split("/"):
        token = _decode_pointer_token(encoded)
        if isinstance(current, Mapping):
            if token not in current:
                raise HistoricalEvidenceError(f"missing metric/schema field at {pointer!r}")
            current = current[token]
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
            if not token.isdecimal() or (len(token) > 1 and token.startswith("0")):
                raise HistoricalEvidenceError(f"invalid array index in pointer {pointer!r}")
            index = int(token)
            if index >= len(current):
                raise HistoricalEvidenceError(f"array index outside document at {pointer!r}")
            current = current[index]
        else:
            raise HistoricalEvidenceError(f"pointer traverses a scalar at {pointer!r}")
    return current


def _strict_json_equal(left: object, right: object) -> bool:
    if (
        isinstance(left, (int, float))
        and not isinstance(left, bool)
        and isinstance(right, (int, float))
        and not isinstance(right, bool)
    ):
        return float(left) == float(right)
    return type(left) is type(right) and left == right


def _scan_sealed_flags(value: object, *, location: str) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in _SEALED_ACCESS_FLAGS and item is True:
                raise HistoricalEvidenceError(f"sealed evaluation flag is true in {location}: {key}")
            _scan_sealed_flags(item, location=location)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            _scan_sealed_flags(item, location=location)


def _safe_relative_path(value: object, *, label: str) -> str:
    selected = _nonempty_string(value, label=label)
    pure = PurePosixPath(selected)
    if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
        raise HistoricalEvidenceError(f"{label} must remain inside the workspace")
    lowered = {part.lower() for part in pure.parts}
    if lowered & _FORBIDDEN_PATH_PARTS:
        raise HistoricalEvidenceError(f"{label} attempts to access a sealed/test partition")
    return selected


def _resolve_file(workspace_root: Path, relative: object, *, label: str) -> tuple[Path, str]:
    selected = _safe_relative_path(relative, label=label)
    path = (workspace_root / selected).resolve()
    try:
        path.relative_to(workspace_root)
    except ValueError as error:
        raise HistoricalEvidenceError(f"{label} escapes workspace root") from error
    if not path.is_file():
        raise HistoricalEvidenceError(f"missing historical source {selected}")
    if not selected.endswith(_PERMITTED_SUFFIXES):
        raise HistoricalEvidenceError(f"forbidden evidence file type: {selected}")
    return path, selected


def _parse_document(
    workspace_root: Path,
    specification: object,
) -> tuple[DocumentEvidence, Mapping[str, Any]]:
    spec = _mapping(specification, label="document specification")
    _exact_keys(
        spec,
        required={"id", "role", "path", "sha256", "assertions"},
        label="document specification",
    )
    document_id = _nonempty_string(spec["id"], label="document id")
    role = _nonempty_string(spec["role"], label="document role")
    path, relative = _resolve_file(workspace_root, spec["path"], label="document path")
    expected_sha = _nonempty_string(spec["sha256"], label="document SHA256")
    actual_sha = _sha256_file(path)
    if actual_sha != expected_sha:
        raise HistoricalEvidenceError(
            f"document SHA256 mismatch for {relative}: expected {expected_sha}, got {actual_sha}"
        )
    payload = _read_json(path)
    _scan_sealed_flags(payload, location=relative)
    assertions = _sequence(spec["assertions"], label="document assertions")
    if not assertions:
        raise HistoricalEvidenceError(f"document {document_id} has no schema/status assertions")
    for item in assertions:
        assertion = _mapping(item, label="document assertion")
        _exact_keys(assertion, required={"pointer", "equals"}, label="document assertion")
        pointer = _nonempty_string(assertion["pointer"], label="assertion pointer")
        actual = json_pointer(payload, pointer)
        if not _strict_json_equal(actual, assertion["equals"]):
            raise HistoricalEvidenceError(
                f"assertion failed for {relative}{pointer}: "
                f"expected {assertion['equals']!r}, got {actual!r}"
            )
    return DocumentEvidence(document_id, role, relative, actual_sha), payload


def _parse_analysis_source(
    workspace_root: Path,
    specification: object,
) -> SourceFileDigest:
    spec = _mapping(specification, label="analysis source")
    _exact_keys(spec, required={"path", "sha256"}, label="analysis source")
    path, relative = _resolve_file(workspace_root, spec["path"], label="analysis source path")
    if not relative.endswith(".py"):
        raise HistoricalEvidenceError("analysis source must be Python source, never a checkpoint")
    expected = _nonempty_string(spec["sha256"], label="analysis source SHA256")
    actual = _sha256_file(path)
    if actual != expected:
        raise HistoricalEvidenceError(
            f"analysis source SHA256 mismatch for {relative}: expected {expected}, got {actual}"
        )
    return SourceFileDigest(relative, actual)


def _parse_source_set(workspace_root: Path, specification: object) -> SourceSetEvidence:
    spec = _mapping(specification, label="source set")
    _exact_keys(
        spec,
        required={
            "patterns",
            "exclude_patterns",
            "expected_file_count",
            "expected_aggregate_sha256",
        },
        label="source set",
    )
    patterns = tuple(
        _safe_relative_path(item, label="source glob")
        for item in _sequence(spec["patterns"], label="source patterns")
    )
    excludes = tuple(
        _nonempty_string(item, label="source exclusion")
        for item in _sequence(spec["exclude_patterns"], label="source exclusions")
    )
    if not patterns:
        raise HistoricalEvidenceError("source set must contain a glob")
    matched: dict[str, Path] = {}
    for pattern in patterns:
        for candidate in workspace_root.glob(pattern):
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            try:
                relative = resolved.relative_to(workspace_root).as_posix()
            except ValueError as error:
                raise HistoricalEvidenceError("source glob escaped workspace root") from error
            if any(
                fnmatch.fnmatch(relative, excluded)
                or fnmatch.fnmatch(PurePosixPath(relative).name, excluded)
                for excluded in excludes
            ):
                continue
            _resolve_file(workspace_root, relative, label="source-set file")
            matched[relative] = resolved
    expected_count = _integer(
        spec["expected_file_count"], label="expected source file count", minimum=1
    )
    if len(matched) != expected_count:
        raise HistoricalEvidenceError(
            f"source set file count mismatch: expected {expected_count}, got {len(matched)}"
        )
    aggregate = hashlib.sha256()
    files: list[SourceFileDigest] = []
    for relative in sorted(matched):
        digest = _sha256_file(matched[relative])
        aggregate.update(f"{digest}  {relative}\n".encode())
        files.append(SourceFileDigest(relative, digest))
    actual_aggregate = aggregate.hexdigest()
    expected_aggregate = _nonempty_string(
        spec["expected_aggregate_sha256"], label="expected source-set SHA256"
    )
    if actual_aggregate != expected_aggregate:
        raise HistoricalEvidenceError(
            "source set SHA256 mismatch: "
            f"expected {expected_aggregate}, got {actual_aggregate}"
        )
    return SourceSetEvidence(actual_aggregate, tuple(files))


def _parse_interval(
    document: Mapping[str, Any],
    specification: object,
) -> ConfidenceInterval95:
    spec = _mapping(specification, label="metric interval")
    _exact_keys(
        spec,
        required={"status"},
        optional={
            "array_pointer",
            "lower_pointer",
            "upper_pointer",
            "method",
            "method_pointer",
            "resamples",
            "resamples_pointer",
            "bootstrap_seed_pointer",
        },
        label="metric interval",
    )
    has_array = "array_pointer" in spec
    has_bounds = "lower_pointer" in spec or "upper_pointer" in spec
    if has_array == has_bounds:
        raise HistoricalEvidenceError("interval needs either array_pointer or two bound pointers")
    if has_array:
        interval = _sequence(
            json_pointer(document, _nonempty_string(spec["array_pointer"], label="CI pointer")),
            label="CI array",
        )
        if len(interval) != 2:
            raise HistoricalEvidenceError("CI array must contain exactly two values")
        lower = _finite(interval[0], label="CI lower")
        upper = _finite(interval[1], label="CI upper")
    else:
        if "lower_pointer" not in spec or "upper_pointer" not in spec:
            raise HistoricalEvidenceError("both CI bound pointers are required")
        lower = _finite(
            json_pointer(
                document, _nonempty_string(spec["lower_pointer"], label="CI lower pointer")
            ),
            label="CI lower",
        )
        upper = _finite(
            json_pointer(
                document, _nonempty_string(spec["upper_pointer"], label="CI upper pointer")
            ),
            label="CI upper",
        )
    if ("method" in spec) == ("method_pointer" in spec):
        raise HistoricalEvidenceError("CI method needs exactly one literal or pointer")
    method_value = (
        spec["method"]
        if "method" in spec
        else json_pointer(
            document, _nonempty_string(spec["method_pointer"], label="CI method pointer")
        )
    )
    if "resamples" in spec and "resamples_pointer" in spec:
        raise HistoricalEvidenceError("CI resamples cannot be both literal and pointer")
    resamples_value = None
    if "resamples" in spec:
        resamples_value = spec["resamples"]
    elif "resamples_pointer" in spec:
        resamples_value = json_pointer(
            document,
            _nonempty_string(spec["resamples_pointer"], label="CI resamples pointer"),
        )
    bootstrap_seed = None
    if "bootstrap_seed_pointer" in spec:
        bootstrap_seed = _integer(
            json_pointer(
                document,
                _nonempty_string(
                    spec["bootstrap_seed_pointer"], label="bootstrap seed pointer"
                ),
            ),
            label="bootstrap seed",
            minimum=0,
        )
    return ConfidenceInterval95(
        lower=lower,
        upper=upper,
        status=_nonempty_string(spec["status"], label="CI status"),
        method=_nonempty_string(method_value, label="CI method"),
        resamples=(
            None
            if resamples_value is None
            else _integer(resamples_value, label="CI resamples", minimum=1)
        ),
        bootstrap_seed=bootstrap_seed,
    )


def _parse_observed_range(
    document: Mapping[str, Any], specification: object
) -> ObservedRange:
    spec = _mapping(specification, label="observed range")
    _exact_keys(
        spec,
        required={"minimum_pointer", "maximum_pointer"},
        label="observed range",
    )
    return ObservedRange(
        minimum=_finite(
            json_pointer(
                document,
                _nonempty_string(spec["minimum_pointer"], label="minimum pointer"),
            ),
            label="observed minimum",
        ),
        maximum=_finite(
            json_pointer(
                document,
                _nonempty_string(spec["maximum_pointer"], label="maximum pointer"),
            ),
            label="observed maximum",
        ),
    )


def _parse_metric(
    specification: object,
    *,
    documents: Mapping[str, Mapping[str, Any]],
    evidence: Mapping[str, DocumentEvidence],
) -> HistoricalMetric:
    spec = _mapping(specification, label="metric specification")
    _exact_keys(
        spec,
        required={
            "id",
            "document",
            "condition",
            "semantic",
            "unit",
            "estimate_pointer",
            "seeds",
            "aggregation_unit",
            "higher_is_better",
            "analysis_status",
        },
        optional={"n_pointer", "n_from_seeds", "interval", "observed_range"},
        label="metric specification",
    )
    document_id = _nonempty_string(spec["document"], label="metric document")
    if document_id not in documents:
        raise HistoricalEvidenceError(f"metric references unknown document {document_id}")
    document = documents[document_id]
    source = evidence[document_id]
    seeds = tuple(
        _integer(item, label="metric seed", minimum=0)
        for item in _sequence(spec["seeds"], label="metric seeds")
    )
    if ("n_pointer" in spec) == (spec.get("n_from_seeds") is True):
        raise HistoricalEvidenceError("metric n needs exactly one source")
    if "n_pointer" in spec:
        n = _integer(
            json_pointer(
                document, _nonempty_string(spec["n_pointer"], label="metric n pointer")
            ),
            label="metric n",
            minimum=1,
        )
    else:
        if set(spec) & {"n_from_seeds"} and spec["n_from_seeds"] is not True:
            raise HistoricalEvidenceError("n_from_seeds must be true when present")
        n = len(seeds)
    estimate_pointer = _nonempty_string(spec["estimate_pointer"], label="estimate pointer")
    estimate = _finite(json_pointer(document, estimate_pointer), label="metric estimate")
    interval = _parse_interval(document, spec["interval"]) if "interval" in spec else None
    observed = (
        _parse_observed_range(document, spec["observed_range"])
        if "observed_range" in spec
        else None
    )
    if interval is None and observed is None:
        raise HistoricalEvidenceError("metric has neither CI nor observed range")
    higher = spec["higher_is_better"]
    if not isinstance(higher, bool):
        raise HistoricalEvidenceError("higher_is_better must be boolean")
    try:
        unit = MetricUnit(_nonempty_string(spec["unit"], label="metric unit"))
    except ValueError as error:
        raise HistoricalEvidenceError(f"unknown metric unit {spec['unit']!r}") from error
    return HistoricalMetric(
        metric_id=_nonempty_string(spec["id"], label="metric id"),
        condition=_nonempty_string(spec["condition"], label="metric condition"),
        semantic=_nonempty_string(spec["semantic"], label="metric semantic"),
        unit=unit,
        estimate=estimate,
        seeds=seeds,
        n=n,
        aggregation_unit=_nonempty_string(
            spec["aggregation_unit"], label="aggregation unit"
        ),
        higher_is_better=higher,
        analysis_status=_nonempty_string(spec["analysis_status"], label="analysis status"),
        evidence_status=(
            EvidenceStatus.STRUCTURED_VERIFIED
            if interval is not None
            else EvidenceStatus.STRUCTURED_VERIFIED_NO_CI
        ),
        source_document=document_id,
        source_path=source.path,
        source_sha256=source.sha256,
        estimate_pointer=estimate_pointer,
        ci95=interval,
        observed_range=observed,
    )


def _validate_links(
    specifications: object,
    *,
    documents: Mapping[str, Mapping[str, Any]],
    evidence: Mapping[str, DocumentEvidence],
) -> None:
    for item in _sequence(specifications, label="document links"):
        link = _mapping(item, label="document link")
        actual: object
        expected: object
        if "equals_document_sha256" in link:
            _exact_keys(
                link,
                required={"document", "pointer", "equals_document_sha256"},
                label="hash link",
            )
            left_id = _nonempty_string(link["document"], label="link document")
            right_id = _nonempty_string(
                link["equals_document_sha256"], label="linked hash document"
            )
            if left_id not in documents or right_id not in evidence:
                raise HistoricalEvidenceError("link references unknown document")
            actual = json_pointer(
                documents[left_id],
                _nonempty_string(link["pointer"], label="link pointer"),
            )
            expected = evidence[right_id].sha256
        else:
            _exact_keys(
                link,
                required={
                    "left_document",
                    "left_pointer",
                    "right_document",
                    "right_pointer",
                },
                label="value link",
            )
            left_id = _nonempty_string(link["left_document"], label="left document")
            right_id = _nonempty_string(link["right_document"], label="right document")
            if left_id not in documents or right_id not in documents:
                raise HistoricalEvidenceError("link references unknown document")
            actual = json_pointer(
                documents[left_id],
                _nonempty_string(link["left_pointer"], label="left pointer"),
            )
            expected = json_pointer(
                documents[right_id],
                _nonempty_string(link["right_pointer"], label="right pointer"),
            )
        if not _strict_json_equal(actual, expected):
            raise HistoricalEvidenceError(
                f"cross-document link mismatch: expected {expected!r}, got {actual!r}"
            )


def _parse_comparator(workspace_root: Path, specification: object) -> HistoricalComparator:
    spec = _mapping(specification, label="comparator")
    _exact_keys(
        spec,
        required={
            "id",
            "phase",
            "comparison",
            "claim_status",
            "documents",
            "links",
            "analysis_source",
            "source_set",
            "metrics",
        },
        label="comparator",
    )
    comparison_spec = _mapping(spec["comparison"], label="comparison declaration")
    _exact_keys(
        comparison_spec,
        required={
            "class",
            "directly_comparable",
            "scope",
            "execution_requirement",
            "bridge_equivalent",
        },
        label="comparison declaration",
    )
    try:
        comparison_class = Comparability(
            _nonempty_string(comparison_spec["class"], label="comparison class")
        )
    except ValueError as error:
        raise HistoricalEvidenceError(
            f"unknown comparison class {comparison_spec['class']!r}"
        ) from error
    directly_comparable = comparison_spec["directly_comparable"]
    bridge_equivalent = comparison_spec["bridge_equivalent"]
    if not isinstance(directly_comparable, bool) or not isinstance(bridge_equivalent, bool):
        raise HistoricalEvidenceError("comparison booleans must be booleans")
    comparison = ComparisonDeclaration(
        comparison_class=comparison_class,
        directly_comparable=directly_comparable,
        scope=_nonempty_string(comparison_spec["scope"], label="comparison scope"),
        execution_requirement=_nonempty_string(
            comparison_spec["execution_requirement"], label="execution requirement"
        ),
        bridge_equivalent=bridge_equivalent,
    )
    document_records: list[DocumentEvidence] = []
    document_payloads: dict[str, Mapping[str, Any]] = {}
    evidence_by_id: dict[str, DocumentEvidence] = {}
    for document_spec in _sequence(spec["documents"], label="documents"):
        record, payload = _parse_document(workspace_root, document_spec)
        if record.document_id in document_payloads:
            raise HistoricalEvidenceError(f"duplicate document {record.document_id}")
        document_records.append(record)
        document_payloads[record.document_id] = payload
        evidence_by_id[record.document_id] = record
    _validate_links(spec["links"], documents=document_payloads, evidence=evidence_by_id)
    analysis_source = _parse_analysis_source(workspace_root, spec["analysis_source"])
    source_set = _parse_source_set(workspace_root, spec["source_set"])
    metrics = tuple(
        _parse_metric(item, documents=document_payloads, evidence=evidence_by_id)
        for item in _sequence(spec["metrics"], label="metrics")
    )
    return HistoricalComparator(
        comparator_id=_nonempty_string(spec["id"], label="comparator id"),
        phase=_nonempty_string(spec["phase"], label="phase"),
        comparison=comparison,
        claim_status=_nonempty_string(spec["claim_status"], label="claim status"),
        documents=tuple(document_records),
        analysis_source=analysis_source,
        source_set=source_set,
        metrics=metrics,
    )


def _parse_narrative_evidence(value: object) -> tuple[dict[str, JsonPrimitive], ...]:
    result: list[dict[str, JsonPrimitive]] = []
    for item in _sequence(value, label="narrative-only evidence"):
        record = _mapping(item, label="narrative-only evidence item")
        _exact_keys(
            record,
            required={"id", "source_path", "description", "status"},
            label="narrative-only evidence item",
        )
        if record["status"] != "NARRATIVE_ONLY_UNVERIFIED":
            raise HistoricalEvidenceError("narrative evidence cannot be marked verified")
        if any(key in record for key in ("estimate", "value", "ci95")):
            raise HistoricalEvidenceError("narrative evidence cannot carry quantitative results")
        result.append(
            {
                "id": _nonempty_string(record["id"], label="narrative evidence id"),
                "source_path": _nonempty_string(
                    record["source_path"], label="narrative source path"
                ),
                "description": _nonempty_string(
                    record["description"], label="narrative description"
                ),
                "status": "NARRATIVE_ONLY_UNVERIFIED",
            }
        )
    return tuple(result)


def load_historical_evidence(
    workspace_root: Path,
    manifest_path: Path,
    *,
    expected_manifest_sha256: str,
) -> HistoricalEvidenceCatalog:
    """Validate a pinned manifest and every named structured/source artifact.

    ``expected_manifest_sha256`` is mandatory so an edited manifest cannot authorize
    replacement source files or changed metric pointers.
    """

    root = workspace_root.resolve()
    if not root.is_dir():
        raise HistoricalEvidenceError(f"workspace root is not a directory: {root}")
    selected_manifest = manifest_path.resolve()
    if not selected_manifest.is_file():
        raise HistoricalEvidenceError(f"historical manifest is missing: {selected_manifest}")
    actual_manifest_sha = _sha256_file(selected_manifest)
    if actual_manifest_sha != expected_manifest_sha256:
        raise HistoricalEvidenceError(
            "historical manifest SHA256 mismatch: "
            f"expected {expected_manifest_sha256}, got {actual_manifest_sha}"
        )
    manifest = _read_json(selected_manifest)
    _exact_keys(
        manifest,
        required={"schema", "policy", "comparators"},
        label="historical evidence manifest",
    )
    if manifest["schema"] != MANIFEST_SCHEMA:
        raise HistoricalEvidenceError(f"unsupported manifest schema {manifest['schema']!r}")
    policy = _mapping(manifest["policy"], label="historical evidence policy")
    _exact_keys(
        policy,
        required={
            "sealed_evaluation_access",
            "checkpoint_deserialization",
            "readme_metric_policy",
            "narrative_only_evidence",
        },
        label="historical evidence policy",
    )
    sealed_access = _nonempty_string(
        policy["sealed_evaluation_access"], label="sealed evaluation policy"
    )
    checkpoint_policy = _nonempty_string(
        policy["checkpoint_deserialization"], label="checkpoint policy"
    )
    readme_policy = _nonempty_string(policy["readme_metric_policy"], label="README policy")
    if readme_policy != "EXCLUDED_WHEN_STRUCTURED_ARTIFACT_EXISTS":
        raise HistoricalEvidenceError("structured metrics cannot be replaced by README claims")
    comparators = tuple(
        _parse_comparator(root, item)
        for item in _sequence(manifest["comparators"], label="comparators")
    )
    required_ids = {
        "PHASE5_CANONICAL",
        "PHASE5_85_DUAL",
        "PHASE5_86_FULL_INHERITED_DUAL",
        "PHASE5_89_GATED_MODAL_STAGED",
        "PHASE5_SOL_V12_ALGEBRA",
    }
    actual_ids = {item.comparator_id for item in comparators}
    if actual_ids != required_ids:
        raise HistoricalEvidenceError(
            f"historical comparator set mismatch: expected {sorted(required_ids)}, "
            f"got {sorted(actual_ids)}"
        )
    try:
        manifest_relative = selected_manifest.relative_to(root).as_posix()
    except ValueError:
        manifest_relative = str(selected_manifest)
    return HistoricalEvidenceCatalog(
        manifest_path=manifest_relative,
        manifest_sha256=actual_manifest_sha,
        comparators=comparators,
        sealed_evaluation_access=sealed_access,
        checkpoint_deserialization=checkpoint_policy,
        readme_metric_policy=readme_policy,
        narrative_only_evidence=_parse_narrative_evidence(policy["narrative_only_evidence"]),
    )


def load_reference_historical_evidence(
    workspace_root: Path | None = None,
) -> HistoricalEvidenceCatalog:
    """Load the repository reference catalog using its code-pinned manifest hash."""

    root = (
        Path(__file__).resolve().parents[3]
        if workspace_root is None
        else workspace_root.resolve()
    )
    return load_historical_evidence(
        root,
        root / _MANIFEST_RELATIVE_PATH,
        expected_manifest_sha256=REFERENCE_MANIFEST_SHA256,
    )


def audit_historical_sources(workspace_root: Path | None = None) -> dict[str, JsonPrimitive]:
    """Return a JSON-primitive, canonically hashed audit payload."""

    return load_reference_historical_evidence(workspace_root).audited_payload()


__all__ = [
    "CATALOG_SCHEMA",
    "MANIFEST_SCHEMA",
    "REFERENCE_MANIFEST_SHA256",
    "Comparability",
    "ConfidenceInterval95",
    "DocumentEvidence",
    "EvidenceStatus",
    "HistoricalComparator",
    "HistoricalEvidenceCatalog",
    "HistoricalEvidenceError",
    "HistoricalMetric",
    "MetricUnit",
    "ObservedRange",
    "SourceFileDigest",
    "SourceSetEvidence",
    "audit_historical_sources",
    "canonical_json_bytes",
    "canonical_sha256",
    "json_pointer",
    "load_historical_evidence",
    "load_reference_historical_evidence",
]
