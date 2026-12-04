from __future__ import annotations

import json
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any, cast

import pytest

from neurodev_phase5sol1.arena import Capability
from neurodev_phase5sol1.evolution_pilot import (
    EVOLUTION_PILOT_SCHEMA,
    EXPERIMENT_SCOPE,
    PHASE_NAME,
    EvolutionCondition,
    EvolutionPilotConfig,
    load_evolution_pilot,
    run_evolution_pilot,
    write_evolution_pilot,
)
from neurodev_phase5sol1.regulatory_dna import RegulatoryDNA, enumerate_single_mutations


@cache
def _tiny(condition: EvolutionCondition) -> dict[str, object]:
    return cast(
        dict[str, object],
        run_evolution_pilot(
            seed=103,
            condition=condition,
            device="cpu",
            config=EvolutionPilotConfig.tiny(),
        ),
    )


def _mapping(value: object) -> dict[str, Any]:
    assert isinstance(value, dict)
    return cast(dict[str, Any], value)


def _pairs(payload: dict[str, object]) -> list[dict[str, Any]]:
    acquisition = _mapping(payload["acquisition"])
    raw = acquisition["paired_evaluations"]
    assert isinstance(raw, list)
    return [_mapping(item) for item in raw]


@pytest.mark.parametrize("condition", list(EvolutionCondition))
def test_tiny_condition_is_auditable_capability_pilot(condition: EvolutionCondition) -> None:
    payload = _tiny(condition)
    assert payload["schema_version"] == EVOLUTION_PILOT_SCHEMA
    assert payload["phase"] == PHASE_NAME
    assert payload["experiment_scope"] == EXPERIMENT_SCOPE
    assert payload["technical_status"] == "PASS"
    assert payload["results_observed"] is True
    assert payload["external_suite_accessed"] is False
    assert payload["campaign_claims_allowed"] is False
    assert payload["confirmatory_claims_allowed"] is False
    assert payload["equal_compute_claims_allowed"] is False
    assert payload["superiority_claims_allowed"] is False
    assert payload["source_sha256_start"] == payload["source_sha256_end"]
    assert len(json.dumps(payload, allow_nan=False)) > 100

    config = EvolutionPilotConfig.tiny()
    pairs = _pairs(payload)
    assert len(pairs) == config.generations
    resources = _mapping(payload["resources"])
    assert resources["candidate_evaluations"] == config.generations
    assert resources["search_units"] == config.generations
    assert resources["twin_branches"] == 2 * config.generations
    assert str(resources["resource_counting"]).startswith("PROXY_UNMATCHED")
    for pair in pairs:
        assert pair["paired_start_exact"] is True
        assert pair["parent_start_sha256"] == pair["candidate_start_sha256"]
        parent_program = RegulatoryDNA.from_dict(pair["parent_dna"])
        candidate_program = RegulatoryDNA.from_dict(pair["candidate_dna"])
        assert parent_program.sha256() == pair["parent_dna_sha256"]
        assert candidate_program.sha256() == pair["candidate_dna_sha256"]
        committed = pair["selection"]["committed"]
        assert pair["selection"]["selection_exact"] is True
        assert pair["selection"]["rollback_performed"] is (not committed)
        assert pair["selection"]["rollback_exact"] is (True if not committed else None)
        assert pair["logical_work"]["candidate_evaluations"] == 1
        assert pair["logical_work"]["search_units"] == 1
        assert pair["logical_work"]["twin_branches"] == 2
        if condition is EvolutionCondition.NO_MUTATION_SHAM:
            assert pair["single_step"] is False
            assert pair["mutation"]["kind"] == "NO_MUTATION"
            assert parent_program == candidate_program
        else:
            assert pair["single_step"] is True
            assert pair["mutation"]["mutation_sha256"]
            assert candidate_program.sha256() in {
                mutation.candidate.sha256()
                for mutation in enumerate_single_mutations(parent_program)
            }


def test_all_conditions_have_identical_logical_work_and_fresh_body_schedule() -> None:
    payloads = [_tiny(condition) for condition in EvolutionCondition]
    assert len({payload["matched_design_sha256"] for payload in payloads}) == 1
    assert len({tuple(cast(list[str], payload["fresh_body_hashes"])) for payload in payloads}) == 1
    work = [
        (
            _mapping(payload["resources"])["candidate_evaluations"],
            _mapping(payload["resources"])["search_units"],
            _mapping(payload["resources"])["acquisition_optimizer_updates"],
            _mapping(payload["resources"])["acquisition_probe_batch_evaluations"],
        )
        for payload in payloads
    ]
    assert len(set(work)) == 1


def test_no_mutation_sham_twins_are_exact_and_pay_full_work() -> None:
    payload = _tiny(EvolutionCondition.NO_MUTATION_SHAM)
    for pair in _pairs(payload):
        parent = _mapping(pair["parent"])
        candidate = _mapping(pair["candidate"])
        evidence = _mapping(pair["evidence"])
        assert pair["parent_dna_sha256"] == pair["candidate_dna_sha256"]
        assert parent["branch_sha256"] == candidate["branch_sha256"]
        assert parent["full_state_sha256"] == candidate["full_state_sha256"]
        assert parent["genome_sha256"] == candidate["genome_sha256"]
        assert parent["curves"] == candidate["curves"]
        assert evidence["adaptation_delta"] == 0.0
        assert evidence["retention_delta"] == 0.0
        assert evidence["maximum_damage"] == 0.0
        assert evidence["resident_parameter_delta"] == 0
        assert evidence["training_mac_delta"] == 0.0
        assert pair["active_parameter_delta"] == 0
        assert pair["selection"]["selected_branch"] == "PARENT_ROLLBACK"
        assert pair["selection"]["engine_audit_role"] == "NONE"
        assert pair["logical_work"]["optimizer_updates"] == 2


def test_lineage_crosses_only_the_selected_branch_and_declared_dna() -> None:
    for condition in EvolutionCondition:
        payload = _tiny(condition)
        pairs = _pairs(payload)
        for index, pair in enumerate(pairs):
            selection = _mapping(pair["selection"])
            selected = _mapping(pair["candidate"] if selection["committed"] else pair["parent"])
            assert pair["outgoing_genome_sha256"] == selected["genome_sha256"]
            expected_dna = (
                pair["candidate_dna_sha256"]
                if selection["committed"]
                else pair["parent_dna_sha256"]
            )
            assert pair["outgoing_dna_sha256"] == expected_dna
            if index + 1 < len(pairs):
                assert pairs[index + 1]["incoming_genome_sha256"] == pair["outgoing_genome_sha256"]
                assert pairs[index + 1]["parent_dna_sha256"] == pair["outgoing_dna_sha256"]
        if condition in {
            EvolutionCondition.REFERENCE_FIXED,
            EvolutionCondition.NO_MUTATION_SHAM,
        }:
            assert payload["final_dna_sha256"] == payload["initial_dna_sha256"]


def test_engine_roles_and_shuffled_mutation_kind_control_are_explicit() -> None:
    reference = _pairs(_tiny(EvolutionCondition.REFERENCE_FIXED))
    evolved = _pairs(_tiny(EvolutionCondition.EVOLVED))
    shuffled = _pairs(_tiny(EvolutionCondition.SHUFFLED_MATCHED))
    random_safe = _pairs(_tiny(EvolutionCondition.RANDOM_SAFE))
    assert all(
        pair["selection"]["engine_audit_role"] == "COUNTERFACTUAL_GATE_ONLY"
        and pair["selection"]["committed"] is False
        for pair in reference
    )
    assert all(
        pair["selection"]["engine_audit_role"] == "LIVE_ENGINE_DECISION"
        for pair in (*evolved, *shuffled, *random_safe)
    )
    assert shuffled[0]["mutation"]["kind"] == evolved[0]["mutation"]["kind"]


def test_frozen_inference_and_fresh_body_recovery_are_separate() -> None:
    payload = _tiny(EvolutionCondition.EVOLVED)
    frozen = _mapping(payload["frozen_inference"])
    assert frozen["hash_invariant"] is True
    assert frozen["state_sha256_before"] == frozen["state_sha256_after"]
    assert frozen["dna_sha256_before"] == frozen["dna_sha256_after"]
    assert set(frozen["scores"]) == {capability.value for capability in Capability}

    recovery = _mapping(payload["fresh_body_recovery"])
    assert recovery["comparison_validity"] == "RESOURCE_UNMATCHED_MECHANISTIC_RECOVERY_ONLY"
    assert recovery["fresh_body_pair_exact"] is True
    assert recovery["fresh_body_sha256_inherited"] == recovery["fresh_body_sha256_reset"]
    arena = _mapping(payload["arena_sha256"])
    assert recovery["train_dataset_sha256"] == arena["fresh_recovery_train"]
    assert recovery["train_dataset_sha256"] not in {
        digest for name, digest in arena.items() if name != "fresh_recovery_train"
    }
    for arm in ("inherited", "reset"):
        summary = _mapping(recovery[arm])
        assert set(summary["auc"]) == {capability.value for capability in Capability}
        assert set(summary["endpoint"]) == {capability.value for capability in Capability}


def test_pareto_archive_program_hashes_are_reconstructible() -> None:
    payload = _tiny(EvolutionCondition.EVOLVED)
    archive = _mapping(payload["pareto_archive"])
    contexts = cast(list[dict[str, Any]], archive["context_stratified_observed_resource_feasible"])
    assert archive["observed_resource_feasible_size"] == sum(
        context["size"] for context in contexts
    )
    for context in contexts:
        assert context["size"] == len(context["entries"])
        for entry in context["entries"]:
            program = RegulatoryDNA.from_dict(cast(dict[str, object], entry["program"]))
            assert program.sha256() == entry["program_sha256"]
            assert entry["evidence"]["candidate_sha256"] == entry["program_sha256"]


def test_atomic_writer_roundtrip_and_no_overwrite(tmp_path: Path) -> None:
    config = replace(EvolutionPilotConfig.tiny(), generations=1)
    path, digest = write_evolution_pilot(
        tmp_path,
        seed=104,
        condition=EvolutionCondition.NO_MUTATION_SHAM,
        device="cpu",
        config=config,
    )
    loaded = load_evolution_pilot(path)
    assert loaded["artifact_payload_sha256"]
    assert len(digest) == 64
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_evolution_pilot(
            tmp_path,
            seed=104,
            condition=EvolutionCondition.NO_MUTATION_SHAM,
            device="cpu",
            config=config,
        )
    assert path.read_bytes() == original


def test_loader_rejects_tampering(tmp_path: Path) -> None:
    config = replace(EvolutionPilotConfig.tiny(), generations=1)
    path, _ = write_evolution_pilot(
        tmp_path,
        seed=105,
        condition=EvolutionCondition.REFERENCE_FIXED,
        device="cpu",
        config=config,
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["technical_status"] = "TAMPERED"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_evolution_pilot(path)


def test_tiny_and_canonical_profiles_are_declared_but_not_auto_executed() -> None:
    tiny = EvolutionPilotConfig.tiny()
    canonical = EvolutionPilotConfig.canonical()
    assert canonical.generations > tiny.generations
    assert canonical.pairs_per_capability > tiny.pairs_per_capability
    assert canonical.updates_per_evaluation > tiny.updates_per_evaluation
