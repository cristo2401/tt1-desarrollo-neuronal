"""Fail-closed scientific gate joining structure and optimizer evidence."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from .contracts import JsonValue, as_json_mapping, canonical_json, canonical_sha256
from .provenance import file_sha256


class GateEvidenceError(RuntimeError):
    """Raised when a supplied evidence artifact is malformed or inconsistent."""


@dataclass(frozen=True, slots=True)
class GateInputs:
    gate_s_analysis: Path | None = None
    update_ir_certification: Path | None = None
    gate_u_analysis: Path | None = None
    gate_s_external: Path | None = None
    gate_u_external: Path | None = None
    factorial_external: Path | None = None


def evaluate_galaxy2_gate(
    inputs: GateInputs,
    *,
    output_path: Path | None = None,
) -> dict[str, JsonValue]:
    """Join independently frozen artifacts; missing evidence always means no advance."""

    checks: dict[str, JsonValue] = {}
    gate_s_sha, gate_s_pass = _internal_analysis(
        inputs.gate_s_analysis,
        schema="phase5-galaxy2-search-analysis-v1",
        hash_field="analysis_sha256",
        pass_field="gate_s_internal_pass",
    )
    checks["gate_s_internal_attribution"] = gate_s_pass
    certification_sha, certification_pass = _certification(inputs.update_ir_certification)
    checks["optimizer_update_ir_certification"] = certification_pass
    gate_u_sha, gate_u_pass = _internal_analysis(
        inputs.gate_u_analysis,
        schema="phase5-galaxy2-update-search-analysis-v1",
        hash_field="analysis_sha256",
        pass_field="gate_u_internal_pass",
    )
    checks["gate_u_internal_attribution"] = gate_u_pass
    if inputs.gate_u_analysis is not None and certification_sha is not None:
        update_payload = _read(inputs.gate_u_analysis)
        if update_payload.get("update_certification_sha256") != certification_sha:
            raise GateEvidenceError("Gate-U analysis is not linked to the supplied certification")
    checks["gate_s_external_replication"] = _external_evidence(
        inputs.gate_s_external,
        gate="S",
        required_links=() if gate_s_sha is None else (gate_s_sha,),
    )
    checks["gate_u_external_replication"] = _external_evidence(
        inputs.gate_u_external,
        gate="U",
        required_links=() if gate_u_sha is None else (gate_u_sha,),
    )
    factorial_links = tuple(
        value for value in (gate_s_sha, certification_sha, gate_u_sha) if value is not None
    )
    checks["structure_update_factorial"] = _external_evidence(
        inputs.factorial_external,
        gate="FACTORIAL",
        required_links=factorial_links,
    )
    complete = all(value is True for value in checks.values()) and len(checks) == 6
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-gate-decision-v1",
        "phase": "5-GALAXY.2",
        "status": (
            "READY_FOR_GALAXY3_PREREGISTRATION"
            if complete
            else "GALAXY2_EVIDENCE_INCOMPLETE_DO_NOT_ADVANCE"
        ),
        "checks": checks,
        "linked_artifacts": {
            "gate_s_analysis_sha256": gate_s_sha,
            "update_ir_certification_sha256": certification_sha,
            "gate_u_analysis_sha256": gate_u_sha,
        },
        "gate_s_pass": gate_s_pass and checks["gate_s_external_replication"] is True,
        "gate_u_pass": (
            certification_pass
            and gate_u_pass
            and checks["gate_u_external_replication"] is True
        ),
        "factorial_pass": checks["structure_update_factorial"] is True,
        "galaxy2_advance_allowed": complete,
        "neural_generator_authorized": complete,
        "confirmatory_claims_allowed": False,
        "superiority_claims_allowed": False,
        "missing_evidence_is_treated_as_failure": True,
    }
    payload["decision_sha256"] = canonical_sha256(payload)
    if output_path is not None:
        _write_exclusive(output_path, canonical_json(payload) + "\n")
    return payload


def _internal_analysis(
    path: Path | None,
    *,
    schema: str,
    hash_field: str,
    pass_field: str,
) -> tuple[str | None, bool]:
    if path is None:
        return None, False
    payload = _read(path)
    if payload.get("schema") != schema:
        raise GateEvidenceError(f"unexpected analysis schema in {path}")
    observed = payload.get(hash_field)
    if not isinstance(observed, str):
        raise GateEvidenceError(f"missing analysis hash in {path}")
    unsigned = dict(payload)
    del unsigned[hash_field]
    if canonical_sha256(unsigned) != observed:
        raise GateEvidenceError(f"analysis hash mismatch in {path}")
    if payload.get("galaxy2_advance_allowed") is not False:
        raise GateEvidenceError("component analysis must not authorize advancement")
    return observed, payload.get(pass_field) is True


def _certification(path: Path | None) -> tuple[str | None, bool]:
    if path is None:
        return None, False
    payload = _read(path)
    if payload.get("schema") != "phase5-galaxy2-optimizer-update-certification-v1":
        raise GateEvidenceError("unexpected optimizer certification schema")
    observed = payload.get("certification_sha256")
    if not isinstance(observed, str):
        raise GateEvidenceError("optimizer certification hash is absent")
    unsigned = dict(payload)
    del unsigned["certification_sha256"]
    if canonical_sha256(unsigned) != observed:
        raise GateEvidenceError("optimizer certification hash mismatch")
    passed = payload.get("status") == "OPTIMIZER_UPDATE_IR_VALIDATED_NOT_DISCOVERY"
    return observed, passed


def _external_evidence(
    path: Path | None,
    *,
    gate: str,
    required_links: tuple[str, ...],
) -> bool:
    if path is None or not required_links:
        return False
    payload = _read(path)
    if payload.get("schema") != "phase5-galaxy2-external-evidence-v1":
        raise GateEvidenceError("unexpected external evidence schema")
    observed_hash = payload.get("evidence_sha256")
    if not isinstance(observed_hash, str):
        raise GateEvidenceError("external evidence hash is absent")
    unsigned = dict(payload)
    del unsigned["evidence_sha256"]
    if canonical_sha256(unsigned) != observed_hash:
        raise GateEvidenceError("external evidence hash mismatch")
    links = payload.get("linked_artifact_sha256")
    if not isinstance(links, list) or not all(isinstance(item, str) for item in links):
        raise GateEvidenceError("external evidence links are invalid")
    raw_reference = as_json_mapping(payload.get("raw_analysis"), "raw external analysis")
    if set(raw_reference) != {"path", "sha256"}:
        raise GateEvidenceError("external evidence must reference one immutable raw analysis")
    raw_relative = raw_reference.get("path")
    raw_sha = raw_reference.get("sha256")
    if not isinstance(raw_relative, str) or not isinstance(raw_sha, str):
        raise GateEvidenceError("raw external analysis reference is malformed")
    raw_relative_path = Path(raw_relative)
    if raw_relative_path.is_absolute() or ".." in raw_relative_path.parts:
        raise GateEvidenceError("raw external analysis path must be safe and relative")
    raw_path = path.parent / raw_relative_path
    if file_sha256(raw_path) != raw_sha:
        raise GateEvidenceError("raw external analysis file hash mismatch")
    raw = _read(raw_path)
    raw_observed_hash = raw.get("analysis_sha256")
    raw_unsigned = dict(raw)
    raw_unsigned.pop("analysis_sha256", None)
    if not isinstance(raw_observed_hash, str) or canonical_sha256(raw_unsigned) != raw_observed_hash:
        raise GateEvidenceError("raw external analysis semantic hash mismatch")
    raw_links = raw.get("linked_artifact_sha256")
    records = raw.get("lineages")
    if not isinstance(raw_links, list) or not all(isinstance(item, str) for item in raw_links):
        raise GateEvidenceError("raw external links are invalid")
    if not isinstance(records, list):
        raise GateEvidenceError("raw external analysis has no lineage records")
    raw_pass = _derive_external_pass(raw, records, gate=gate, required_links=required_links)
    required_conditions = (
        payload.get("gate") == gate,
        payload.get("status") == "EXTERNAL_GATE_PASS",
        all(item in links for item in required_links),
        all(item in raw_links for item in required_links),
        raw_pass,
    )
    return all(required_conditions)


def _derive_external_pass(
    payload: dict[str, JsonValue],
    records: list[JsonValue],
    *,
    gate: str,
    required_links: tuple[str, ...],
) -> bool:
    if payload.get("schema") != "phase5-galaxy2-external-analysis-v1":
        raise GateEvidenceError("unexpected raw external analysis schema")
    if payload.get("gate") != gate:
        raise GateEvidenceError("raw external analysis gate mismatch")
    if payload.get("preregistered_before_results") is not True:
        return False
    if payload.get("frozen_no_update") is not True:
        return False
    if payload.get("official_test_accessed") is not False:
        return False
    identifiers: set[str] = set()
    families: set[str] = set()
    effects: list[float] = []
    for raw_record in records:
        record = as_json_mapping(raw_record, "external lineage")
        identifier = record.get("lineage_id")
        family = record.get("heldout_family")
        effect = record.get("effect")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise GateEvidenceError("external lineage identifiers must be unique")
        if not isinstance(family, str) or not family:
            raise GateEvidenceError("external lineage family is missing")
        if isinstance(effect, bool) or not isinstance(effect, (int, float)):
            raise GateEvidenceError("external lineage effect must be numeric")
        identifiers.add(identifier)
        families.add(family)
        effects.append(float(effect))
        if record.get("resource_matching_pass") is not True:
            return False
        if record.get("catastrophic") is not False:
            return False
    raw_links = payload.get("linked_artifact_sha256")
    if not isinstance(raw_links, list):
        return False
    return bool(
        len(identifiers) >= 20
        and len(families) >= 2
        and effects
        and sum(effects) / len(effects) >= 0.01
        and all(item in raw_links for item in required_links)
    )


def _read(path: Path) -> dict[str, JsonValue]:
    try:
        return as_json_mapping(json.loads(path.read_text(encoding="utf-8")), str(path))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise GateEvidenceError(f"cannot read evidence artifact {path}") from error


def _write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
