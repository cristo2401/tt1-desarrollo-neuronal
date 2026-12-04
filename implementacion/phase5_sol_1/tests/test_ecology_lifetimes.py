from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import pytest
import torch

from neurodev_phase5sol1.controller import DEFAULT_OPTIONS, DetachedObservation, OptionKind
from neurodev_phase5sol1.ecology import EcologyExposure, EcologyFamily, make_fresh_interface
from neurodev_phase5sol1.ecology_lifetimes import (
    CONTROLLER_OBSERVATION_FEATURES,
    EcologyLifetimeBatch,
    EcologyLifetimeConfig,
    FreshLifetimeBody,
    LifetimeControllerKind,
    run_ecology_lifetimes,
)
from neurodev_phase5sol1.genome import LearnedGenome
from neurodev_phase5sol1.lineage import LineageCondition, export_lineage

_INPUT_SHAPES = {
    EcologyFamily.TEXT20: (4096,),
    EcologyFamily.HAR: (1152,),
    EcologyFamily.K49LT: (784,),
    EcologyFamily.CIFAR100: (3072,),
    EcologyFamily.CARTPOLE: (4,),
    EcologyFamily.ACROBOT: (8, 6),
}
_OUTPUT_DIMENSIONS = {
    EcologyFamily.TEXT20: 20,
    EcologyFamily.HAR: 6,
    EcologyFamily.K49LT: 49,
    EcologyFamily.CIFAR100: 100,
    EcologyFamily.CARTPOLE: 2,
    EcologyFamily.ACROBOT: 3,
}


class TinyEcologyFactory:
    def __init__(self) -> None:
        self.calls: list[tuple[EcologyFamily, EcologyExposure, int]] = []

    def batches(
        self,
        family: EcologyFamily,
        exposure: EcologyExposure,
        *,
        seed: int,
    ) -> tuple[EcologyLifetimeBatch, ...]:
        self.calls.append((family, exposure, seed))
        generator = torch.Generator().manual_seed(seed)
        shape = (2, *_INPUT_SHAPES[family])
        observations = torch.randn(shape, generator=generator) * 0.1
        targets = torch.randint(
            _OUTPUT_DIMENSIONS[family], (2,), generator=generator, dtype=torch.long
        )
        valid = torch.ones((2, 8), dtype=torch.bool) if family is EcologyFamily.ACROBOT else None
        source = hashlib.sha256(f"{family.value}:{exposure.value}:{seed}".encode()).hexdigest()
        return (
            EcologyLifetimeBatch(
                family=family,
                exposure=exposure,
                observations=observations,
                targets=targets,
                sample_indices=torch.tensor([seed % 97, seed % 97 + 1]),
                source_sha256=source,
                valid=valid,
            ),
        )

    def provenance(self) -> Mapping[str, object]:
        return {
            "factory": type(self).__name__,
            "synthetic_tiny_fixture": True,
            "confirmatory": False,
        }


def _config() -> EcologyLifetimeConfig:
    return EcologyLifetimeConfig(
        acquisition_steps=1,
        recovery_steps=1,
        ppo_epochs=1,
        ppo_minibatch_lives=1,
        controller_minimum_support=1,
        device="cpu",
    )


def test_noop_lifetimes_cover_williams_ecology_with_only_legal_exposures() -> None:
    factory = TinyEcologyFactory()
    artifact = run_ecology_lifetimes(
        seed=41,
        lineage_condition=LineageCondition.RESET,
        controller_kind=LifetimeControllerKind.NOOP_SAFE,
        data_factory=factory,
        config=_config(),
    ).to_dict()

    lives = artifact["lives"]
    assert isinstance(lives, list)
    assert len(lives) == len(EcologyFamily)
    schedule = artifact["schedule"]
    assert isinstance(schedule, dict)
    assert len(schedule["family_order"]) == len(EcologyFamily)
    assert len(set(schedule["family_order"])) == len(EcologyFamily)
    ledger = artifact["exposure_ledger"]
    assert isinstance(ledger, list) and ledger
    assert {item["exposure"] for item in ledger} == {
        EcologyExposure.TRAIN.value,
        EcologyExposure.INTERNAL_DEVELOPMENT.value,
    }
    assert all(not item["validation_exposed"] for item in ledger)
    assert all(not item["sealed_test_exposed"] for item in ledger)
    assert artifact["confirmatory"] is False
    assert artifact["confirmatory_claims_prohibited"] is True
    assert artifact["allowed_claims"] == ["DESCRIPTIVE", "HYPOTHESIS_GENERATING"]
    assert artifact["determinism"] == {
        "fail_closed": True,
        "torch_deterministic_algorithms": True,
        "cudnn_benchmark": False,
        "cudnn_deterministic": True,
    }
    json.dumps(artifact, sort_keys=True, allow_nan=False)

    for life in lives:
        assert life["interface_fresh"]
        assert life["body_fresh"]
        assert life["optimizer_fresh"]
        assert life["episodic_memory_fresh"]
        assert life["calendar_feature_disabled"]
        assert life["interface_manifest"]["inside_genome"] is False
        assert life["bundle_excludes_adapter_head_body_optimizer_memory"]
        assert life["initial_internal_evaluation"]["hash_invariant"]
        assert life["final_internal_evaluation"]["hash_invariant"]
        assert life["fresh_body_recovery"]["genome_controller_regulatory_frozen"]
        assert all(
            action["deployed_action"] == OptionKind.NOOP.value
            for action in life["structural_actions"]
        )
        assert all(action["calendar_feature_value"] == 0.0 for action in life["structural_actions"])
        assert all(
            OptionKind.NOOP.value in action["legal_actions"]
            for action in life["structural_actions"]
        )

    matrix = artifact["retention_matrix"]
    assert isinstance(matrix, list) and len(matrix) == len(EcologyFamily)
    for index, row in enumerate(matrix):
        assert row["hash_invariant"]
        assert sum(score is not None for score in row["scores"].values()) == index + 1


def test_fixed_and_noop_conditions_share_every_paired_seed_and_order() -> None:
    noop = run_ecology_lifetimes(
        seed=53,
        lineage_condition=LineageCondition.FULL,
        controller_kind=LifetimeControllerKind.NOOP_SAFE,
        data_factory=TinyEcologyFactory(),
        config=_config(),
    ).to_dict()
    fixed = run_ecology_lifetimes(
        seed=53,
        lineage_condition=LineageCondition.FULL,
        controller_kind=LifetimeControllerKind.FIXED_DNA,
        data_factory=TinyEcologyFactory(),
        config=_config(),
    ).to_dict()

    assert noop["schedule"] == fixed["schedule"]
    noop_lives = noop["lives"]
    fixed_lives = fixed["lives"]
    assert isinstance(noop_lives, list) and isinstance(fixed_lives, list)
    assert [life["paired_seeds"] for life in noop_lives] == [
        life["paired_seeds"] for life in fixed_lives
    ]
    noop_ledger = noop["exposure_ledger"]
    fixed_ledger = fixed["exposure_ledger"]
    assert isinstance(noop_ledger, list) and isinstance(fixed_ledger, list)
    assert [item["paired_seed"] for item in noop_ledger] == [
        item["paired_seed"] for item in fixed_ledger
    ]
    for life_index, life in enumerate(fixed_lives):
        if life_index > 0:
            inherited = set(life["inherited_components"])
            assert {
                "SKILL_WEIGHTS",
                "PROTOTYPES",
                "GENES",
                "REGULATION",
                "REGULATORY_DNA",
            } <= inherited
        action = life["structural_actions"][0]
        assert action["deployed_action"] in {
            OptionKind.EXPRESS.value,
            OptionKind.NOOP.value,
        }


def test_recurrent_ppo_uses_factual_rollouts_and_controller_only_inheritance() -> None:
    artifact = run_ecology_lifetimes(
        seed=67,
        lineage_condition=LineageCondition.CONTROLLER_ONLY,
        controller_kind=LifetimeControllerKind.MASKED_RECURRENT_PPO,
        data_factory=TinyEcologyFactory(),
        config=_config(),
    ).to_dict()
    lives = artifact["lives"]
    assert isinstance(lives, list)
    assert artifact["lineage_bundle_schema"] == "phase5-sol1-lineage-v3"
    assert artifact["ppo_state_in_lineage"] is True
    assert artifact["ppo_optimizer_slots_in_lineage"] is False
    assert artifact["ppo_recurrent_hidden_in_lineage"] is False
    assert "lineage_bundle_ppo_limitation" not in artifact
    for life_index, life in enumerate(lives):
        update = life["controller_update"]
        assert update["update_mode"] == "FACTUAL_MASKED_RECURRENT_PPO"
        assert update["factual_transitions"] == 1
        assert update["recurrent_state_reset"]
        assert len(life["factual_rollout_sha256"]) == 64
        action = life["structural_actions"][0]
        assert action["deployed_action"] in action["legal_actions"]
        assert len(action["observation_schema_sha256"]) == 64
        if life_index == 0:
            assert life["inherited_components"] == []
        else:
            assert life["inherited_components"] == ["PPO"]
        assert life["lineage_schema"] == "phase5-sol1-lineage-v3"
        assert life["ppo_state_in_lineage"] is True
        assert len(life["ppo_state_sha256"]) == 64
        assert life["ppo_optimizer_slots_in_lineage"] is False
        assert life["ppo_recurrent_hidden_in_lineage"] is False
        assert "ppo_v2_sidecar" not in life


def test_identical_seed_and_condition_produce_identical_auditable_artifact() -> None:
    first = run_ecology_lifetimes(
        seed=73,
        lineage_condition=LineageCondition.RESET,
        controller_kind=LifetimeControllerKind.NOOP_SAFE,
        data_factory=TinyEcologyFactory(),
        config=_config(),
    )
    second = run_ecology_lifetimes(
        seed=73,
        lineage_condition=LineageCondition.RESET,
        controller_kind=LifetimeControllerKind.NOOP_SAFE,
        data_factory=TinyEcologyFactory(),
        config=_config(),
    )
    assert first.artifact_sha256 == second.artifact_sha256
    assert first.to_dict() == second.to_dict()


def test_controller_observation_schema_contains_no_semantic_identity() -> None:
    forbidden = (
        "dataset_id",
        "dataset_name",
        "task_id",
        "task_name",
        "family_id",
        "family_name",
        "sample_id",
        "source_name",
        "target_label",
        "class_label",
    )
    assert not any(
        fragment in feature for feature in CONTROLLER_OBSERVATION_FEATURES for fragment in forbidden
    )
    observation = DetachedObservation.from_mapping(
        {name: 0.0 for name in CONTROLLER_OBSERVATION_FEATURES}
    )
    assert observation.feature_names == CONTROLLER_OBSERVATION_FEATURES
    with pytest.raises(ValueError, match="forbidden"):
        DetachedObservation.from_mapping({"family_id": 1.0, "current_loss": 0.2})


def test_lineage_bundle_never_contains_fresh_body_adapter_or_task_head() -> None:
    genome = LearnedGenome()
    interface = make_fresh_interface(EcologyFamily.CARTPOLE, seed=3)
    body = FreshLifetimeBody()
    bundle = export_lineage(genome, source_life_index=0)
    inherited_names = {name for tensors in bundle.genome_components.values() for name in tensors}
    fresh_names = {
        *(f"interface.{name}" for name in interface.state_dict()),
        *(f"body.{name}" for name in body.state_dict()),
    }
    assert not inherited_names & fresh_names
    assert bundle.schema == "phase5-sol1-lineage-v3"
    assert not {
        "phenotype",
        "adapter",
        "head",
        "body",
        "optimizer",
        "episodic_memory",
    } & set(bundle.state_dict())


@pytest.mark.parametrize(
    ("kind", "expected_mode", "updated"),
    [
        (
            LifetimeControllerKind.CAUSAL_BANDIT,
            "PAIRED_CAUSAL_EVIDENCE_REQUIRED_NOT_FABRICATED",
            False,
        ),
        (
            LifetimeControllerKind.DISCRETE_CQL,
            "FACTUAL_DISCRETE_CQL",
            True,
        ),
    ],
)
def test_existing_bandit_and_cql_adapters_are_explicit_about_update_evidence(
    kind: LifetimeControllerKind,
    expected_mode: str,
    updated: bool,
) -> None:
    artifact = run_ecology_lifetimes(
        seed=79,
        lineage_condition=LineageCondition.CONTROLLER_ONLY,
        controller_kind=kind,
        data_factory=TinyEcologyFactory(),
        config=_config(),
    ).to_dict()
    lives = artifact["lives"]
    assert isinstance(lives, list)
    for life in lives:
        update = life["controller_update"]
        assert update["update_mode"] == expected_mode
        assert update["updated"] is updated
        assert all(
            action["deployed_action"] in action["legal_actions"]
            for action in life["structural_actions"]
        )
    assert OptionKind.NOOP in DEFAULT_OPTIONS


def test_cql_bootstraps_legal_behavior_and_trains_on_inherited_replay() -> None:
    artifact = run_ecology_lifetimes(
        seed=83,
        lineage_condition=LineageCondition.CONTROLLER_ONLY,
        controller_kind=LifetimeControllerKind.DISCRETE_CQL,
        data_factory=TinyEcologyFactory(),
        config=_config(),
    ).to_dict()
    lives = artifact["lives"]
    assert isinstance(lives, list)
    deployed = [life["structural_actions"][0]["deployed_action"] for life in lives]
    assert OptionKind.EXPRESS.value in deployed
    assert all(
        life["controller_update"]["behavior_policy"]
        == "LEAST_SUPPORTED_ABI_LEGAL_BOOTSTRAP_THEN_CQL_LCB_WITH_NOOP_FALLBACK"
        for life in lives
    )
    assert lives[0]["controller_update"]["replay_size_before_life"] == 0
    for life in lives[1:]:
        update = life["controller_update"]
        assert update["inherited_replay_used"] is True
        assert update["replay_transitions_used"] > update["current_life_transitions"]
        assert update["replay_size_before_life"] > 0
    assert all(
        action["behavior_propensity"] > 0.0
        and action["deployed_action"] in action["legal_actions"]
        for life in lives
        for action in life["structural_actions"]
    )
