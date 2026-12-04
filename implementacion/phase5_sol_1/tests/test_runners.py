from __future__ import annotations

import pytest

from neurodev_phase5sol1.artifacts import load_run_artifact
from neurodev_phase5sol1.runners import (
    CapabilityPilotConfig,
    ControllerCondition,
    MemoryMode,
    RecoveryCondition,
    run_capability_pilot,
    write_capability_pilot,
)


@pytest.mark.parametrize(
    "controller",
    [ControllerCondition.NOOP_SAFE, ControllerCondition.FIXED_HEURISTIC],
)
def test_tiny_three_pass_pilot_is_strict_and_frozen(controller: ControllerCondition) -> None:
    artifact = run_capability_pilot(
        seed=11,
        controller_condition=controller,
        recovery_condition=RecoveryCondition.FULL_INHERITED,
        device="cpu",
        config=CapabilityPilotConfig(
            pairs_per_capability=1,
            batch_size=4,
            updates_per_stage=1,
            recovery_updates_per_stage=1,
            decision_interval=1,
            shadow_updates=1,
            bootstrap_controller_updates=2,
        ),
    )
    payload = artifact.to_dict()
    assert payload["technical_status"] == "PASS"
    assert payload["phase"] == "5-SOL.1-CAPABILITY-PILOT"
    assert payload["experiment_scope"] == "CAPABILITY_PILOT"
    assert payload["campaign_claims_allowed"] is False
    assert payload["frozen_state_sha256_before"] == payload["frozen_state_sha256_after"]
    assert payload["external_suite_accessed"] is False


def test_tiny_learned_controller_records_causal_action() -> None:
    artifact = run_capability_pilot(
        seed=12,
        controller_condition=ControllerCondition.BANDIT_ONLY,
        recovery_condition=RecoveryCondition.FULL_RESET,
        device="cpu",
        config=CapabilityPilotConfig(
            pairs_per_capability=1,
            batch_size=4,
            updates_per_stage=1,
            recovery_updates_per_stage=1,
            decision_interval=1,
            shadow_updates=1,
            bootstrap_controller_updates=2,
        ),
    )
    assert artifact.actions
    acquisition = [
        action for action in artifact.actions if action.get("pass") == "ACQUISITION_DISCOVERY"
    ]
    assert acquisition
    assert all(action["reward"]["pair_sha256"] for action in acquisition)
    prequential = [action["reward"]["prequential_block_sha256"] for action in acquisition]
    retention = [action["reward"]["retention_block_sha256"] for action in acquisition]
    assert len(set(prequential + retention)) == len(prequential) + len(retention)


def test_cql_uses_only_implemented_legal_options_and_deploys_in_recovery() -> None:
    artifact = run_capability_pilot(
        seed=21,
        controller_condition=ControllerCondition.LIFECYCLE_CQL,
        recovery_condition=RecoveryCondition.FULL_INHERITED,
        device="cpu",
        config=CapabilityPilotConfig(
            pairs_per_capability=1,
            batch_size=4,
            updates_per_stage=2,
            recovery_updates_per_stage=1,
            decision_interval=1,
            shadow_updates=1,
            bootstrap_controller_updates=2,
        ),
    )
    acquisition = [
        action for action in artifact.actions if action.get("pass") == "ACQUISITION_DISCOVERY"
    ]
    recovery = [
        action for action in artifact.actions if action.get("pass") == "RECOVERY_DEPLOYMENT"
    ]
    supported = {"NOOP", "EXPRESS", "DORMANT", "PRUNE", "ROLLBACK"}
    assert acquisition
    assert {str(action["proposal"]["option"]) for action in acquisition} <= supported
    assert {str(action["execution"]["option"]) for action in acquisition} <= supported
    assert all(action["transition"] is not None for action in acquisition)
    for action_index, action in enumerate(acquisition):
        transition = action["transition"]
        assert transition["duration"] >= 1
        assert transition["action"] == action["execution"]["option"]
        factual = transition["factual_reward"]
        assert factual["source"] == "DEPLOYED_BRANCH_ONLY"
        assert factual["executed_action"] == action["execution"]["option"]
        assert factual["accepted"] == action["execution"]["accepted"]
        expected_branch = (
            action["state"]["candidate_branch_sha256"]
            if action["execution"]["accepted"]
            else action["state"]["noop_branch_sha256"]
        )
        assert factual["deployed_branch_sha256"] == expected_branch
        expected_churn = (
            action["reward"]["structural_churn"] if action["execution"]["accepted"] else 0
        )
        assert factual["structural_churn"] == expected_churn
        expected_total = (
            factual["score_after"]
            - factual["score_before"]
            - factual["churn_weight"] * factual["structural_churn"]
        )
        assert transition["reward"] == pytest.approx(expected_total)
        assert transition["reward"] == pytest.approx(factual["total"])
        assert transition["reward_audit_sha256"] == factual["audit_sha256"]
        if action_index + 1 < len(acquisition):
            assert transition["terminal"] is False
            assert (
                transition["next_observation_sha256"]
                == acquisition[action_index + 1]["observation"]["vector_sha256"]
            )
        else:
            assert transition["terminal"] is True
    assert recovery
    committed_layouts: set[str] = set()
    for action in recovery:
        options = action["legal_actions"]["options"]
        rollback_index = options.index("ROLLBACK")
        assert action["legal_actions"]["mask"][rollback_index] == (
            action["layout"] in committed_layouts
        )
        if not action["execution"]["accepted"]:
            assert action["execution"]["option"] == "NOOP"
        else:
            committed_layouts.add(action["layout"])


def test_fixed_policy_receives_resource_matched_shadow_shams() -> None:
    artifact = run_capability_pilot(
        seed=22,
        controller_condition=ControllerCondition.FIXED_HEURISTIC,
        recovery_condition=RecoveryCondition.FULL_RESET,
        device="cpu",
        config=CapabilityPilotConfig(
            pairs_per_capability=1,
            batch_size=4,
            updates_per_stage=1,
            recovery_updates_per_stage=1,
            decision_interval=1,
            shadow_updates=1,
            bootstrap_controller_updates=2,
        ),
    )
    acquisition = [
        action for action in artifact.actions if action.get("pass") == "ACQUISITION_DISCOVERY"
    ]
    assert acquisition
    assert all(action["resource_sham"] is True for action in acquisition)
    assert float(artifact.resources["shadow_probe_macs"]) > 0.0


def test_pilot_abates_schedule_id_and_uses_fresh_recovery_training_stream() -> None:
    artifact = run_capability_pilot(
        seed=23,
        controller_condition=ControllerCondition.BANDIT_ONLY,
        recovery_condition=RecoveryCondition.FULL_RESET,
        device="cpu",
        config=CapabilityPilotConfig(
            pairs_per_capability=1,
            batch_size=4,
            updates_per_stage=1,
            recovery_updates_per_stage=1,
            decision_interval=1,
            shadow_updates=1,
            bootstrap_controller_updates=2,
        ),
    )
    assert artifact.arena_sha256["fresh_body_recovery_train"] != artifact.arena_sha256["train"]
    for action in artifact.actions:
        observation = action["observation"]
        age_index = observation["feature_names"].index("age_fraction")
        assert observation["vector"][age_index] == 0.0
    assert artifact.runtime["source_sha256_start"] == artifact.runtime["source_sha256_end"]
    assert artifact.runtime["resource_counting"].startswith("PROXY_UNMATCHED")


def test_paired_noop_twins_are_exact_and_churn_is_auditable() -> None:
    artifact = run_capability_pilot(
        seed=24,
        controller_condition=ControllerCondition.NOOP_SAFE,
        recovery_condition=RecoveryCondition.FULL_RESET,
        device="cpu",
        config=CapabilityPilotConfig(
            pairs_per_capability=1,
            controller_probe_pairs=1,
            batch_size=4,
            updates_per_stage=1,
            recovery_updates_per_stage=1,
            decision_interval=1,
            shadow_updates=1,
            bootstrap_controller_updates=2,
        ),
    )
    acquisition = [
        action for action in artifact.actions if action["pass"] == "ACQUISITION_DISCOVERY"
    ]
    assert acquisition
    for action in acquisition:
        assert action["reward"]["total"] == pytest.approx(0.0, abs=1.0e-10)
        assert action["reward"]["structural_churn"] == 0
        assert action["state"]["candidate_branch_sha256"] == action["state"]["noop_branch_sha256"]


def test_explicit_two_chunk_memory_mode_runs_without_cross_batch_state() -> None:
    artifact = run_capability_pilot(
        seed=25,
        controller_condition=ControllerCondition.FIXED_HEURISTIC,
        recovery_condition=RecoveryCondition.FULL_RESET,
        device="cpu",
        config=CapabilityPilotConfig(
            pairs_per_capability=1,
            controller_probe_pairs=1,
            batch_size=4,
            updates_per_stage=1,
            recovery_updates_per_stage=1,
            decision_interval=1,
            shadow_updates=1,
            bootstrap_controller_updates=2,
            memory_mode=MemoryMode.EPISODIC_TWO_CHUNK,
        ),
    )
    assert artifact.runtime["memory_mode"] == "EPISODIC_TWO_CHUNK"
    assert artifact.runtime["memory_scope"] == "TWO_CHUNKS_WITHIN_SAME_EXAMPLE_RESET_PER_BATCH"


def test_writer_refuses_overwrite(tmp_path) -> None:  # type: ignore[no-untyped-def]
    config = CapabilityPilotConfig(
        pairs_per_capability=1,
        batch_size=4,
        updates_per_stage=1,
        recovery_updates_per_stage=1,
        decision_interval=1,
        shadow_updates=1,
        bootstrap_controller_updates=2,
    )
    path, _ = write_capability_pilot(
        tmp_path,
        seed=13,
        controller_condition=ControllerCondition.NOOP_SAFE,
        recovery_condition=RecoveryCondition.FULL_RESET,
        device="cpu",
        config=config,
    )
    load_run_artifact(path)
    with pytest.raises(FileExistsError):
        write_capability_pilot(
            tmp_path,
            seed=13,
            controller_condition=ControllerCondition.NOOP_SAFE,
            recovery_condition=RecoveryCondition.FULL_RESET,
            device="cpu",
            config=config,
        )
