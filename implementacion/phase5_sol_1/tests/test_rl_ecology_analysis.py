from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from neurodev_phase5sol1.ecology import (
    RL_INTERNAL_DEVELOPMENT_SEED_OFFSET,
    EcologyFamily,
    reference_rl_specs,
)
from neurodev_phase5sol1.rl_ecology_analysis import (
    LOCKED_REPLICATION_CONFIG_SHA256,
    RLEcologyAnalysisError,
    analyze_rl_ecology_replication,
    discover_locked_rl_artifacts,
    load_locked_rl_replication_config,
    summarize_hierarchical_metric,
    validate_rl_ecology_design,
    write_rl_ecology_analysis,
)
from neurodev_phase5sol1.rl_ecology_pilot import (
    RL_ECOLOGY_ARTIFACT_STATUS,
    RL_ECOLOGY_RUN_SCHEMA,
    RLEcologyCondition,
    RLInheritanceCondition,
    counterbalanced_rl_order,
)

PHASE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PHASE_ROOT / "configs" / "rl_ecology_replication_v1.json"
SCRIPT_PATH = PHASE_ROOT / "scripts" / "run_rl_ecology_pilots.sh"


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def _labeled_sha256(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _seed_map(seed: int, life_index: int) -> dict[str, int]:
    start = RL_INTERNAL_DEVELOPMENT_SEED_OFFSET + seed * 100 + life_index * 10
    return {
        "environment_training": start,
        "environment_evaluation": start + 1,
        "genome_initialization": start + 2,
        "interface_initialization": start + 3,
        "epsilon_actions": start + 4,
        "replay_sampling": start + 5,
        "ppo_lineage": RL_INTERNAL_DEVELOPMENT_SEED_OFFSET + seed * 100 + 6,
        "ppo_sampling": start + 7,
        "ppo_update": start + 8,
    }


def _metric_level(
    seed: int,
    condition: RLEcologyCondition,
    inheritance: RLInheritanceCondition,
    life_index: int,
) -> float:
    condition_offset = {
        RLEcologyCondition.NO_PRIMITIVES: 0.0,
        RLEcologyCondition.FIXED_REGULATORY_DNA: 2.0,
        RLEcologyCondition.PPO_STRUCTURAL: 3.0,
        RLEcologyCondition.ALL_COMPATIBLE: 4.0,
    }[condition]
    inheritance_offset = 1.5 if inheritance is RLInheritanceCondition.FULL else 0.0
    return float(seed - 59600) + condition_offset + inheritance_offset + life_index * 0.25


def _life_payload(
    *,
    seed: int,
    life_index: int,
    family: EcologyFamily,
    condition: RLEcologyCondition,
    inheritance: RLInheritanceCondition,
    config: Any,
) -> dict[str, object]:
    life_seeds = _seed_map(seed, life_index)
    training_reset_seeds = [life_seeds["environment_training"]]
    evaluation_reset_seeds = [life_seeds["environment_evaluation"]]
    level = _metric_level(seed, condition, inheritance, life_index)
    ppo = condition is RLEcologyCondition.PPO_STRUCTURAL
    inherited = life_index == 1 and inheritance is RLInheritanceCondition.FULL
    if condition is RLEcologyCondition.NO_PRIMITIVES:
        skills: list[str] = []
    elif condition is RLEcologyCondition.ALL_COMPATIBLE:
        skills = (
            ["BOTTLENECK_RESIDUAL", "GLOBAL_ATTENTION", "GATED_MEMORY"]
            if family is EcologyFamily.CARTPOLE
            else [
                "BOTTLENECK_RESIDUAL",
                "CAUSAL_CONV1D",
                "GLOBAL_ATTENTION",
                "CAUSAL_ATTENTION",
                "GATED_MEMORY",
            ]
        )
    else:
        skills = ["GLOBAL_ATTENTION"]
    decisions = (
        [
            {
                "interaction": index * config.pilot_config.structural_decision_interval,
                "changed": index % 2 == 0,
                "environment_action_control": False,
            }
            for index in range(config.pilot_config.expected_structural_decisions_per_life)
        ]
        if ppo
        else []
    )
    source_pins = config.payload["source_pins"]
    assert isinstance(source_pins, Mapping)
    spec = next(item for item in reference_rl_specs() if item.family is family)
    source_key = (
        "cartpole_config_sha256"
        if family is EcologyFamily.CARTPOLE
        else "acrobot_config_sha256"
    )
    first_life_pair_label = f"{seed}|{condition.value}|life0"
    stream_label = (
        first_life_pair_label
        if life_index == 0
        else f"{seed}|{condition.value}|{inheritance.value}|life1"
    )
    before_hash = _labeled_sha256(f"online-before|{stream_label}")
    after_hash = _labeled_sha256(f"online-after|{stream_label}")
    frozen_hash = _labeled_sha256(f"frozen|{stream_label}")
    return {
        "life_index": life_index,
        "family": family.value,
        "environment_id": "CartPole-v1" if family is EcologyFamily.CARTPOLE else "Acrobot-v1",
        "layout": "SET" if family is EcologyFamily.CARTPOLE else "SEQUENCE",
        "exposure": "INTERNAL_DEVELOPMENT",
        "condition": condition.value,
        "inheritance": {
            "genome_transport_applied": inherited,
            "regulatory_dna_transport_applied": inherited,
            "ppo_transport_applied": inherited and ppo,
            "ppo_optimizer_slots_inherited": False,
            "ppo_recurrent_hidden_inherited": False,
            "ppo_optimizer_fresh_before_training": True,
            "ppo_recurrent_hidden_fresh_before_training": True,
            "ppo_lineage_state_scope": (
                "HERITABLE_POLICY_SUPPORT_OOD_DUALS_HPARAMS_NO_OPTIMIZER_NO_HIDDEN"
            ),
            "fresh_interface": True,
            "fresh_phenotype_head": True,
            "fresh_body": True,
            "fresh_dqn_optimizer": True,
            "fresh_replay_empty_at_life_start": True,
            "fresh_target_created_at_life_start": True,
        },
        "seeds": life_seeds,
        "seed_registry_sha256": _canonical_sha256(life_seeds),
        "source": {
            "environment_spec_sha256": spec.sha256(),
            "source_config_file": spec.source_config_file,
            "source_config_sha256": source_pins[source_key],
            "source_parsed": False,
        },
        "environment_type": "SyntheticAuditEnvironment",
        "environment_action_controller": "DQN_EPSILON_GREEDY",
        "structural_controller_environment_action_access": False,
        "training": {
            "environment_steps": config.pilot_config.environment_steps_per_life,
            "dqn_updates": config.pilot_config.expected_dqn_updates_per_life,
            "mean_reward": level / 10.0,
            "episode_segment_returns": [level - 0.5, level + 0.5],
            "stream_sha256": _labeled_sha256(f"training-stream|{stream_label}"),
            "reset_seeds": training_reset_seeds,
            "reset_seed_registry_sha256": _canonical_sha256(training_reset_seeds),
            "online_model_sha256_before_training": before_hash,
            "online_model_sha256_after_training": after_hash,
            "learner_changed": True,
        },
        "evaluation": {
            "environment_steps": config.pilot_config.evaluation_steps_per_life,
            "evaluation_calls": 1,
            "mean_segment_return": level + 0.75,
            "stream_sha256": _labeled_sha256(f"evaluation-stream|{stream_label}"),
            "reset_seeds": evaluation_reset_seeds,
            "reset_seed_registry_sha256": _canonical_sha256(evaluation_reset_seeds),
            "frozen_state_sha256_before": frozen_hash,
            "frozen_state_sha256_after": frozen_hash,
            "hash_invariant": True,
            "gradient_updates": 0,
        },
        "structural": {
            "initial_plan": {
                "schema": "phase5-sol1-implantation-plan-v1",
                "skills": skills,
            },
            "final_plan": {
                "schema": "phase5-sol1-implantation-plan-v1",
                "skills": skills,
            },
            "plan_decisions": decisions,
            "ppo_status": (
                "UPDATED_FROM_FACTUAL_OUTER_ROLLOUT"
                if ppo
                else "NOT_APPLICABLE_STATIC_CONDITION"
            ),
            "ppo_sha256": (
                _labeled_sha256(f"ppo|{stream_label}") if ppo else None
            ),
            "ppo_sha256_scope": "HERITABLE_STATE_EXCLUDES_OPTIMIZER_AND_HIDDEN",
        },
        "resources": {
            "resident_parameters": 20_000 + 100 * len(skills) + (1_000 if ppo else 0),
            "total_environment_interactions": (
                config.pilot_config.environment_steps_per_life
                + config.pilot_config.evaluation_steps_per_life
            ),
            "dqn_optimizer_updates": config.pilot_config.expected_dqn_updates_per_life,
            "outer_ppo_optimizer_updates": 1 if ppo else 0,
        },
        "metrics": {
            "damage": 1.0 / (level + 2.0),
            "retention": 0.5 + level / 100.0,
            "recovery": 0.4 + level / 100.0,
        },
        "genome_final_sha256": _labeled_sha256(f"genome|{stream_label}"),
        "regulatory_dna_final_sha256": _labeled_sha256(f"dna|{stream_label}"),
        "sealed_evaluation_access": False,
        "validation_or_test_seed_used": False,
    }


def _artifact_payload(
    *,
    seed: int,
    condition: RLEcologyCondition,
    inheritance: RLInheritanceCondition,
    config: Any,
) -> dict[str, object]:
    order = counterbalanced_rl_order(seed)
    lives = [
        _life_payload(
            seed=seed,
            life_index=index,
            family=family,
            condition=condition,
            inheritance=inheritance,
            config=config,
        )
        for index, family in enumerate(order)
    ]
    signature = {
        "environment_steps": config.pilot_config.environment_steps_per_life,
        "dqn_updates": config.pilot_config.expected_dqn_updates_per_life,
        "evaluation_steps": config.pilot_config.evaluation_steps_per_life,
        "evaluation_calls": 1,
    }
    source_pins = config.payload["source_pins"]
    assert isinstance(source_pins, Mapping)
    payload: dict[str, object] = {
        "schema": RL_ECOLOGY_RUN_SCHEMA,
        "status": RL_ECOLOGY_ARTIFACT_STATUS,
        "confirmatory": False,
        "seed": seed,
        "condition": condition.value,
        "inheritance_condition": inheritance.value,
        "counterbalance": {
            "method": "TWO_PERIOD_WILLIAMS_BY_SEED_PARITY",
            "order": [family.value for family in order],
        },
        "config": config.artifact_config,
        "config_sha256": config.artifact_config_sha256,
        "implementation_source_sha256": source_pins["rl_ecology_pilot_py_sha256"],
        "matched_work_contract": {
            "unit": "LIFE",
            "signatures": [copy.deepcopy(signature), copy.deepcopy(signature)],
            "same_environment_steps": True,
            "same_dqn_updates": True,
            "same_evaluation_steps": True,
            "same_evaluation_calls": True,
            "outer_ppo_updates_reported_separately": True,
        },
        "lives": lives,
        "totals": {
            "training_environment_interactions": (
                2 * config.pilot_config.environment_steps_per_life
            ),
            "evaluation_environment_interactions": (
                2 * config.pilot_config.evaluation_steps_per_life
            ),
            "dqn_optimizer_updates": (
                2 * config.pilot_config.expected_dqn_updates_per_life
            ),
            "evaluation_calls": 2,
        },
        "environment_action_controller": "DQN_EPSILON_GREEDY",
        "outer_ppo_scope": "SLOW_PRIMITIVE_PLAN_ONLY",
        "online_environment_interactions": True,
        "action_imitation_objective": False,
        "replay_fresh_per_life": True,
        "target_network_fresh_per_life": True,
        "optimizer_fresh_per_life": True,
        "ppo_optimizer_slots_in_lineage": False,
        "ppo_recurrent_hidden_in_lineage": False,
        "seed_namespace": "INTERNAL_DEVELOPMENT",
        "validation_access": False,
        "sealed_test_access": False,
    }
    payload["artifact_sha256"] = _canonical_sha256(payload)
    return payload


def _write_payload(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")


def _rehash_and_write(path: Path, payload: dict[str, object]) -> None:
    payload.pop("artifact_sha256", None)
    payload["artifact_sha256"] = _canonical_sha256(payload)
    _write_payload(path, payload)


@pytest.fixture
def synthetic_design(tmp_path: Path) -> tuple[Any, tuple[Path, ...]]:
    config = load_locked_rl_replication_config()
    for seed, condition, inheritance in config.expected_cells:
        payload = _artifact_payload(
            seed=seed,
            condition=condition,
            inheritance=inheritance,
            config=config,
        )
        _write_payload(tmp_path / config.artifact_name(seed, condition, inheritance), payload)
    return config, discover_locked_rl_artifacts(tmp_path, config=config)


def test_locked_protocol_has_exact_factorial_and_resource_budget() -> None:
    config = load_locked_rl_replication_config()

    assert config.file_sha256 == LOCKED_REPLICATION_CONFIG_SHA256
    assert config.seeds == tuple(range(59601, 59609))
    assert config.conditions == tuple(RLEcologyCondition)
    assert config.inheritances == (
        RLInheritanceCondition.FULL,
        RLInheritanceCondition.RESET,
    )
    assert len(config.expected_cells) == 64
    assert config.pilot_config.environment_steps_per_life == 768
    assert config.pilot_config.evaluation_steps_per_life == 192
    assert config.pilot_config.expected_dqn_updates_per_life == 85
    assert config.pilot_config.expected_structural_decisions_per_life == 6


def test_balanced_design_and_analysis_are_paired_retrospective_and_no_imputation(
    synthetic_design: tuple[Any, tuple[Path, ...]],
) -> None:
    config, paths = synthetic_design
    design = validate_rl_ecology_design(paths, config=config)
    analysis = analyze_rl_ecology_replication(paths, config=config)
    payload = analysis.payload

    assert len(design.runs) == 64
    assert payload["status"] == "RETROSPECTIVE_ANALYSIS_NOT_CONFIRMATORY"
    assert payload["confirmatory_claims_allowed"] is False
    assert payload["causal_superiority_claims_allowed"] is False
    assert payload["imputed_values"] == 0
    assert payload["validation_or_test_access"] is False
    design_audit = payload["design"]
    assert isinstance(design_audit, dict)
    assert design_audit["balanced"] is True
    assert design_audit["pairing_validated"] is True
    assert design_audit["first_life_donor_state_exact_across_full_reset"] is True
    donor_components = design_audit[
        "first_life_donor_components_by_seed_condition"
    ]
    assert isinstance(donor_components, dict)
    assert len(donor_components) == 32
    assert design_audit["runs"] == 64

    cells = payload["cell_summaries"]
    assert isinstance(cells, dict)
    full = cells["NO_PRIMITIVES__FULL"]
    assert isinstance(full, dict)
    endpoint = full["evaluation_mean_segment_return"]
    damage = full["damage"]
    auc = full["online_return_auc"]
    assert isinstance(endpoint, dict) and endpoint["n_seeds"] == 8
    assert endpoint["status"] == "RETROSPECTIVE_NOT_CONFIRMATORY"
    assert isinstance(damage, dict) and damage["estimate"] is not None
    assert isinstance(auc, dict) and auc["estimate"] is None
    assert auc["status"] == "NOT_RECORDED"

    contrasts = payload["paired_contrasts"]
    assert isinstance(contrasts, dict)
    inheritance_contrast = contrasts["NO_PRIMITIVES__FULL_MINUS_RESET"]
    assert isinstance(inheritance_contrast, dict)
    return_contrast = inheritance_contrast["evaluation_mean_segment_return"]
    assert isinstance(return_contrast, dict)
    assert return_contrast["estimate"] == pytest.approx(1.5)
    assert return_contrast["n_paired_seeds"] == 8
    assert return_contrast["status"] == "PAIRED_RETROSPECTIVE_NOT_CONFIRMATORY"


def test_hierarchical_bootstrap_is_deterministic_underpowered_and_null_strict() -> None:
    values = {seed: (float(seed), float(seed + 1)) for seed in range(5)}
    first = summarize_hierarchical_metric(
        values,
        bootstrap_resamples=500,
        bootstrap_seed=901,
        minimum_seeds=6,
    )
    second = summarize_hierarchical_metric(
        values,
        bootstrap_resamples=500,
        bootstrap_seed=901,
        minimum_seeds=6,
    )
    missing = summarize_hierarchical_metric(
        {0: (1.0, 2.0), 1: (None, 3.0)},
        bootstrap_resamples=20,
        bootstrap_seed=1,
        minimum_seeds=6,
    )
    absent = summarize_hierarchical_metric(
        {0: (None, None), 1: (None, None)},
        bootstrap_resamples=20,
        bootstrap_seed=1,
        minimum_seeds=6,
    )

    assert first == second
    assert first["status"] == "UNDERPOWERED_RETROSPECTIVE_NOT_CONFIRMATORY"
    assert missing["estimate"] is None
    assert missing["status"] == "MISSING_VALUES_NO_IMPUTATION"
    assert absent["estimate"] is None
    assert absent["status"] == "NOT_RECORDED"


def test_validator_fails_closed_on_unbalanced_hash_pair_and_seed_tampering(
    synthetic_design: tuple[Any, tuple[Path, ...]],
) -> None:
    config, paths = synthetic_design
    with pytest.raises(RLEcologyAnalysisError, match="balanced design requires"):
        validate_rl_ecology_design(paths[:-1], config=config)

    hash_path = paths[0]
    hash_payload = json.loads(hash_path.read_text(encoding="utf-8"))
    hash_payload["status"] = "TAMPERED"
    _write_payload(hash_path, hash_payload)
    with pytest.raises(RLEcologyAnalysisError, match="artifact SHA256 mismatch"):
        validate_rl_ecology_design(paths, config=config)

    seed = config.seeds[0]
    condition = config.conditions[0]
    full_path = hash_path.parent / config.artifact_name(
        seed, condition, RLInheritanceCondition.FULL
    )
    _rehash_and_write(
        full_path,
        _artifact_payload(
            seed=seed,
            condition=condition,
            inheritance=RLInheritanceCondition.FULL,
            config=config,
        ),
    )
    reset_path = hash_path.parent / config.artifact_name(
        seed, condition, RLInheritanceCondition.RESET
    )
    reset_payload = json.loads(reset_path.read_text(encoding="utf-8"))
    reset_payload["lives"][0]["training"]["stream_sha256"] = _labeled_sha256("diverged")
    _rehash_and_write(reset_path, reset_payload)
    with pytest.raises(RLEcologyAnalysisError, match="diverged before inheritance"):
        validate_rl_ecology_design(paths, config=config)

    reset_payload = _artifact_payload(
        seed=seed,
        condition=condition,
        inheritance=RLInheritanceCondition.RESET,
        config=config,
    )
    donor_lives = reset_payload["lives"]
    assert isinstance(donor_lives, list)
    donor_life_zero = donor_lives[0]
    assert isinstance(donor_life_zero, dict)
    donor_life_zero["genome_final_sha256"] = _labeled_sha256("diverged-first-life-donor")
    _rehash_and_write(reset_path, reset_payload)
    with pytest.raises(
        RLEcologyAnalysisError,
        match="first-life donor state differs before inheritance",
    ):
        validate_rl_ecology_design(paths, config=config)

    reset_payload = _artifact_payload(
        seed=seed,
        condition=condition,
        inheritance=RLInheritanceCondition.RESET,
        config=config,
    )
    seed_map = reset_payload["lives"][0]["seeds"]
    assert isinstance(seed_map, dict)
    seed_map["environment_training"] = RL_INTERNAL_DEVELOPMENT_SEED_OFFSET - 1
    reset_payload["lives"][0]["seed_registry_sha256"] = _canonical_sha256(seed_map)
    _rehash_and_write(reset_path, reset_payload)
    with pytest.raises(RLEcologyAnalysisError, match="escaped internal-development"):
        validate_rl_ecology_design(paths, config=config)


def test_locked_config_tamper_and_analysis_overwrite_fail_closed(
    tmp_path: Path,
    synthetic_design: tuple[Any, tuple[Path, ...]],
) -> None:
    tampered = tmp_path / "tampered-config.json"
    payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    payload["seeds"][0] += 1
    tampered.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RLEcologyAnalysisError, match="config SHA256 mismatch"):
        load_locked_rl_replication_config(tampered)

    config, paths = synthetic_design
    analysis = analyze_rl_ecology_replication(paths, config=config)
    output = tmp_path / "analysis" / "summary.json"
    write_rl_ecology_analysis(output, analysis)
    stored = json.loads(output.read_text(encoding="utf-8"))
    assert stored["analysis_sha256"] == analysis.analysis_sha256
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        write_rl_ecology_analysis(output, analysis)


def test_operational_script_requires_exact_ack_without_starting_campaign() -> None:
    completed = subprocess.run(
        [str(SCRIPT_PATH)],
        cwd=PHASE_ROOT,
        env={key: value for key, value in os.environ.items() if key != "RL_ECOLOGY_ACK"},
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )

    assert completed.returncode == 64
    assert "ACK_RUN_RL_ECOLOGY_REPLICATION_V1" in completed.stderr
    assert "ml-repro-pytorch" in SCRIPT_PATH.read_text(encoding="utf-8")
