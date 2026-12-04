from __future__ import annotations

import hashlib
import json
from pathlib import Path

from neurodev_galaxy2.contracts import JsonValue, SearchStratum, canonical_json, canonical_sha256
from neurodev_galaxy2.controls import MatchStatus, match_static_controls
from neurodev_galaxy2.gate import GateInputs, evaluate_galaxy2_gate
from neurodev_galaxy2.generation import Gene, GeneKind, ProgramGenome
from neurodev_galaxy2.r2_api import Layout, verify_program


def _write_hashed(path: Path, payload: dict[str, JsonValue], field: str) -> str:
    observed = canonical_sha256(payload)
    payload[field] = observed
    path.write_text(canonical_json(payload) + "\n")
    return observed


def _external(path: Path, gate: str, links: list[str]) -> None:
    raw_path = path.with_name(f"{path.stem}.raw.json")
    raw: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-external-analysis-v1",
        "gate": gate,
        "linked_artifact_sha256": [item for item in links],
        "preregistered_before_results": True,
        "frozen_no_update": True,
        "official_test_accessed": False,
        "lineages": [
            {
                "lineage_id": f"lineage-{index:02d}",
                "heldout_family": f"family-{index % 2}",
                "effect": 0.02,
                "resource_matching_pass": True,
                "catastrophic": False,
            }
            for index in range(20)
        ],
    }
    _write_hashed(raw_path, raw, "analysis_sha256")
    raw_file_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-external-evidence-v1",
        "gate": gate,
        "status": "EXTERNAL_GATE_PASS",
        "linked_artifact_sha256": [item for item in links],
        "raw_analysis": {"path": raw_path.name, "sha256": raw_file_sha},
    }
    _write_hashed(path, payload, "evidence_sha256")


def test_zero_cost_program_has_finite_explicit_no_match() -> None:
    verified = verify_program(
        ProgramGenome(
            Layout.SET,
            SearchStratum.STATELESS,
            (Gene(GeneKind.IDENTITY),),
        ).to_program()
    )
    match = match_static_controls(verified, widths=(1, 2))
    assert match.parameter_status is MatchStatus.NO_FEASIBLE_MATCH
    assert match.compute_status is MatchStatus.NO_FEASIBLE_MATCH
    assert match.parameter_mismatch == 1.0
    assert match.compute_mismatch == 1.0
    assert "Infinity" not in canonical_json(match.to_dict())


def test_gate_refuses_missing_evidence(tmp_path: Path) -> None:
    result = evaluate_galaxy2_gate(GateInputs())
    assert result["galaxy2_advance_allowed"] is False
    assert result["status"] == "GALAXY2_EVIDENCE_INCOMPLETE_DO_NOT_ADVANCE"


def test_gate_requires_all_linked_external_evidence(tmp_path: Path) -> None:
    gate_s = tmp_path / "gate_s.json"
    gate_u = tmp_path / "gate_u.json"
    certification = tmp_path / "certification.json"
    s_sha = _write_hashed(
        gate_s,
        {
            "schema": "phase5-galaxy2-search-analysis-v1",
            "gate_s_internal_pass": True,
            "galaxy2_advance_allowed": False,
        },
        "analysis_sha256",
    )
    u_sha = _write_hashed(
        gate_u,
        {
            "schema": "phase5-galaxy2-update-search-analysis-v1",
            "gate_u_internal_pass": True,
            "update_certification_sha256": "PLACEHOLDER",
            "galaxy2_advance_allowed": False,
        },
        "analysis_sha256",
    )
    c_sha = _write_hashed(
        certification,
        {
            "schema": "phase5-galaxy2-optimizer-update-certification-v1",
            "status": "OPTIMIZER_UPDATE_IR_VALIDATED_NOT_DISCOVERY",
        },
        "certification_sha256",
    )
    gate_u_payload = json.loads(gate_u.read_text())
    gate_u_payload["update_certification_sha256"] = c_sha
    gate_u_payload.pop("analysis_sha256")
    _write_hashed(gate_u, gate_u_payload, "analysis_sha256")
    u_sha = json.loads(gate_u.read_text())["analysis_sha256"]
    s_external = tmp_path / "s_external.json"
    u_external = tmp_path / "u_external.json"
    factorial = tmp_path / "factorial.json"
    _external(s_external, "S", [s_sha])
    _external(u_external, "U", [u_sha])
    _external(factorial, "FACTORIAL", [s_sha, c_sha, u_sha])
    output = tmp_path / "decision.json"
    result = evaluate_galaxy2_gate(
        GateInputs(gate_s, certification, gate_u, s_external, u_external, factorial),
        output_path=output,
    )
    assert result["galaxy2_advance_allowed"] is True
    assert result["status"] == "READY_FOR_GALAXY3_PREREGISTRATION"
    assert json.loads(output.read_text()) == result
