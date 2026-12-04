"""Campaña curricular real en tres pasadas, sin actualizar el controlador congelado."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch
from neurodev_phase5.experiments.learned_suite import (
    HISTORIES,
    LearnedStructuralNeedSuite,
    NeedVariant,
    SuitePartition,
)
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed
from torch import Tensor

from neurodev_phase55.controller import (
    OPTION_NAMES,
    ControllerDecision,
    FrozenController,
    OptionFrozenController,
    SafeFrozenController,
    estimate_utilities,
    load_controller,
    make_state,
    update_genome,
)
from neurodev_phase55.modules import EXPERT_KINDS, ExpertKind, JointModularOrganism
from neurodev_phase55.trial_bank import TrialRecord, batch_descriptors


class CampaignCondition(StrEnum):
    JOINT_RL = "JOINT_RL"
    SAFE_JOINT_RL = "SAFE_JOINT_RL"
    SAFE_GENOME_FROZEN_RL = "SAFE_GENOME_FROZEN_RL"
    LEGACY_JOINT_RL = "LEGACY_JOINT_RL"
    OPTION_JOINT_RL = "OPTION_JOINT_RL"
    OPTION_GENOME_FROZEN_RL = "OPTION_GENOME_FROZEN_RL"
    OPTION_MEMORY_RESET_RL = "OPTION_MEMORY_RESET_RL"
    GENOME_FROZEN_RL = "GENOME_FROZEN_RL"
    PHENOTYPE_ONLY_RL = "PHENOTYPE_ONLY_RL"
    MYOPIC_SEVEN = "MYOPIC_SEVEN"
    LEGACY_MYOPIC_FOUR = "LEGACY_MYOPIC_FOUR"
    RANDOM_SAFE = "RANDOM_SAFE"
    STATIC_MLP = "STATIC_MLP"


class RecoveryCondition(StrEnum):
    INHERITED = "INHERITED_WEIGHTS_GENOME"
    GENOME_RESET = "INHERITED_WEIGHTS_GENOME_RESET"
    REINITIALIZED = "REINITIALIZED_MATCHED_ANATOMY"
    STATIC_COLD = "STATIC_MLP_COLD"


@dataclass(frozen=True, slots=True)
class CurriculumConfig:
    sequence_length: int = 24
    input_dimension: int = 16
    model_dimension: int = 48
    maximum_branches: int = 6
    parameter_cap: int = 500_000
    tasks: int = 12
    steps_per_task: int = 56
    batch_size: int = 160
    replay_batch_size: int = 64
    evaluation_size: int = 1024
    learning_rate: float = 8.0e-4
    weight_decay: float = 1.0e-4
    recovery_steps: int = 48
    recovery_evaluation_size: int = 1536


@dataclass(frozen=True, slots=True)
class TaskSpecification:
    analysis_need: str
    variant: int
    intensity: float

    def as_variant(self) -> NeedVariant:
        return NeedVariant(
            StructuralNeed(self.analysis_need), self.variant, self.intensity
        )


def make_curriculum(history: str, seed: int, tasks: int) -> tuple[TaskSpecification, ...]:
    if history not in HISTORIES:
        raise ValueError("unknown history")
    needs = HISTORIES[history]
    offset = seed % 97
    return tuple(
        TaskSpecification(
            needs[index % len(needs)].value,
            offset + index,
            0.82 + 0.09 * ((seed + index) % 5),
        )
        for index in range(tasks)
    )


def _accuracy(
    model: JointModularOrganism,
    observations: Tensor,
    targets: Tensor,
    expert_index: int,
) -> float:
    model.eval()
    with torch.inference_mode():
        logits, _ = model(observations, mode="hard", forced_index=expert_index)
        return float((logits.argmax(dim=-1) == targets).float().mean().cpu())


def _fallback_index(
    model: JointModularOrganism,
    desired: ExpertKind,
    utilities: tuple[float, ...],
) -> int:
    matches = [index for index, kind in enumerate(model.kinds) if kind is desired]
    if matches:
        return matches[0]
    return max(
        range(len(model.kinds)),
        key=lambda index: utilities[EXPERT_KINDS.index(model.kinds[index])],
    )


def _deterministic_random_index(descriptors: tuple[float, ...], seed: int) -> int:
    payload = json.dumps((descriptors, seed), sort_keys=True).encode()
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % len(EXPERT_KINDS)


def _policy_decision(
    *,
    condition: CampaignCondition,
    controller: FrozenController | SafeFrozenController | OptionFrozenController | None,
    descriptors: tuple[float, ...],
    utilities: tuple[float, ...],
    counts: tuple[int, ...],
    genome: tuple[float, ...],
    step_fraction: float,
    parameter_pressure: float,
    previous_reward: float,
    running_reward: float,
    novelty: float,
    seed: int,
    update_controller_memory: bool,
    sample_controller_action: bool,
) -> ControllerDecision:
    if condition in {
        CampaignCondition.JOINT_RL,
        CampaignCondition.SAFE_JOINT_RL,
        CampaignCondition.SAFE_GENOME_FROZEN_RL,
        CampaignCondition.LEGACY_JOINT_RL,
        CampaignCondition.OPTION_JOINT_RL,
        CampaignCondition.OPTION_GENOME_FROZEN_RL,
        CampaignCondition.OPTION_MEMORY_RESET_RL,
        CampaignCondition.GENOME_FROZEN_RL,
        CampaignCondition.PHENOTYPE_ONLY_RL,
    }:
        if controller is None:
            raise ValueError("RL condition requires a frozen controller")
        state = make_state(
            descriptors=descriptors,
            utilities=utilities,
            counts=counts,
            genome=genome,
            step_fraction=step_fraction,
            parameter_pressure=parameter_pressure,
            previous_reward=previous_reward,
            running_reward=running_reward,
            novelty=novelty,
        )
        if isinstance(controller, OptionFrozenController):
            if (
                condition is CampaignCondition.OPTION_MEMORY_RESET_RL
                and update_controller_memory
            ):
                controller.reset_memory()
            return controller.decide_with_memory(
                state,
                deterministic=not sample_controller_action,
                update_memory=update_controller_memory,
            )
        return controller.decide(state)
    if condition is CampaignCondition.MYOPIC_SEVEN:
        phenotype_index = max(range(len(utilities)), key=utilities.__getitem__)
    elif condition is CampaignCondition.LEGACY_MYOPIC_FOUR:
        allowed = (0, 1, 3, 4)
        phenotype_index = max(allowed, key=utilities.__getitem__)
    elif condition is CampaignCondition.RANDOM_SAFE:
        phenotype_index = _deterministic_random_index(descriptors, seed)
    else:
        phenotype_index = 0
    phenotype_probabilities = tuple(
        1.0 if index == phenotype_index else 0.0 for index in range(len(EXPERT_KINDS))
    )
    return ControllerDecision(
        phenotype_index,
        0,
        0.0,
        phenotype_probabilities,
        (1.0,) + (0.0,) * (2 * len(EXPERT_KINDS)),
    )


def _checkpoint_payload(
    model: JointModularOrganism,
    *,
    condition: CampaignCondition,
    seed: int,
    history: str,
    genome: tuple[float, ...],
    counts: tuple[int, ...],
    config: CurriculumConfig,
) -> dict[str, Any]:
    return {
        "state_dict": model.state_dict(),
        "kinds": tuple(kind.value for kind in model.kinds),
        "condition": condition.value,
        "seed": seed,
        "history": history,
        "genome": genome,
        "counts": counts,
        "config": asdict(config),
    }


def _load_organism(payload: dict[str, Any], device: torch.device) -> JointModularOrganism:
    config = CurriculumConfig(**payload["config"])
    model = JointModularOrganism(
        input_dimension=config.input_dimension,
        model_dimension=config.model_dimension,
        kinds=tuple(ExpertKind(kind) for kind in payload["kinds"]),
        maximum_branches=config.maximum_branches,
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    return model


def _select_existing_for_batch(
    *,
    observations: Tensor,
    model: JointModularOrganism,
    condition: CampaignCondition,
    controller: FrozenController | SafeFrozenController | OptionFrozenController | None,
    reference_records: list[TrialRecord],
    counts: tuple[int, ...],
    genome: tuple[float, ...],
    step_fraction: float,
    previous_reward: float,
    running_reward: float,
    previous_descriptors: tuple[float, ...] | None,
    seed: int,
    update_controller_memory: bool,
    sample_controller_action: bool,
) -> tuple[int, ControllerDecision, tuple[float, ...], tuple[float, ...]]:
    descriptors = batch_descriptors(observations)
    utilities = estimate_utilities(descriptors, reference_records)
    novelty = 1.0
    if previous_descriptors is not None:
        difference = torch.tensor(descriptors) - torch.tensor(previous_descriptors)
        novelty = float(difference.square().mean().sqrt().clamp_max(5.0))
    decision = _policy_decision(
        condition=condition,
        controller=controller,
        descriptors=descriptors,
        utilities=utilities,
        counts=counts,
        genome=genome,
        step_fraction=step_fraction,
        parameter_pressure=model.parameter_count / 500_000.0,
        previous_reward=previous_reward,
        running_reward=running_reward,
        novelty=novelty,
        seed=seed,
        update_controller_memory=update_controller_memory,
        sample_controller_action=sample_controller_action,
    )
    expert_index = _fallback_index(model, decision.phenotype, utilities)
    return expert_index, decision, descriptors, utilities


def run_lifetime(
    *,
    condition: CampaignCondition,
    seed: int,
    history: str,
    controller_path: Path | None,
    reference_records: list[TrialRecord],
    config: CurriculumConfig,
    device: torch.device,
    output_path: Path,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    controller = load_controller(controller_path, device) if controller_path else None
    if isinstance(controller, OptionFrozenController):
        controller.reset_memory()
    suite = LearnedStructuralNeedSuite(
        seed, config.sequence_length, config.input_dimension
    )
    curriculum = make_curriculum(history, seed, config.tasks)
    model = JointModularOrganism(
        input_dimension=config.input_dimension,
        model_dimension=config.model_dimension,
        maximum_branches=config.maximum_branches,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    counts = (1,) + (0,) * (len(EXPERT_KINDS) - 1)
    genome = (0.0,) * len(EXPERT_KINDS)
    previous_reward = 0.0
    running_reward = 0.0
    previous_descriptors: tuple[float, ...] | None = None
    route_for_task: list[int] = []
    task_events: list[dict[str, Any]] = []
    accuracy_matrix: list[list[float]] = []
    started_at = time.perf_counter()
    for task_index, task in enumerate(curriculum):
        variant = task.as_variant()
        probe = suite.sample(
            variant,
            config.evaluation_size,
            partition=SuitePartition.META,
            step=700_000 + task_index,
            device=device,
        )
        _, decision, descriptors, utilities = _select_existing_for_batch(
            observations=probe.observations,
            model=model,
            condition=condition,
            controller=controller,
            reference_records=reference_records,
            counts=counts,
            genome=genome,
            step_fraction=task_index / max(1, config.tasks - 1),
            previous_reward=previous_reward,
            running_reward=running_reward,
            previous_descriptors=previous_descriptors,
            seed=seed + task_index,
            update_controller_memory=True,
            sample_controller_action=condition in {
                CampaignCondition.OPTION_JOINT_RL,
                CampaignCondition.OPTION_GENOME_FROZEN_RL,
                CampaignCondition.OPTION_MEMORY_RESET_RL,
            },
        )
        kind = decision.phenotype
        added = False
        if (
            kind not in model.kinds
            and len(model.experts) < config.maximum_branches
            and condition is not CampaignCondition.STATIC_MLP
        ):
            expert_index = model.add_expert(kind)
            optimizer.add_param_group(
                {"params": list(model.experts[expert_index].parameters())}
            )
            model.expose(expert_index)
            added = True
        else:
            expert_index = _fallback_index(model, kind, utilities)
            kind = model.kinds[expert_index]
        updated_counts = list(counts)
        updated_counts[EXPERT_KINDS.index(kind)] += 1
        counts = tuple(updated_counts)
        if condition in {
            CampaignCondition.JOINT_RL,
            CampaignCondition.SAFE_JOINT_RL,
            CampaignCondition.LEGACY_JOINT_RL,
        }:
            genome = update_genome(
                genome, decision.genotype_index, controller.model.config.genome_step
            ) if controller is not None else genome
        elif condition in {
            CampaignCondition.OPTION_JOINT_RL,
            CampaignCondition.OPTION_MEMORY_RESET_RL,
        }:
            if not isinstance(controller, OptionFrozenController):
                raise TypeError("option condition requires option controller")
            genome = controller.apply_genome(genome, decision)
        route_for_task.append(expert_index)
        initial_accuracy = _accuracy(
            model, probe.observations, probe.targets, expert_index
        )
        for step in range(config.steps_per_task):
            model.train()
            batch = suite.sample(
                variant,
                config.batch_size,
                partition=SuitePartition.META,
                step=task_index * 1000 + step,
                device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(
                batch.observations, mode="hard", forced_index=expert_index
            )
            loss = torch.nn.functional.cross_entropy(logits.float(), batch.targets)
            if task_index > 0 and config.replay_batch_size > 0:
                replay_index = (step + seed) % task_index
                replay_task = curriculum[replay_index]
                replay = suite.sample(
                    replay_task.as_variant(),
                    config.replay_batch_size,
                    partition=SuitePartition.META,
                    step=500_000 + task_index * 1000 + step,
                    device=device,
                )
                replay_logits, _ = model(
                    replay.observations,
                    mode="hard",
                    forced_index=route_for_task[replay_index],
                )
                loss = loss + 0.45 * torch.nn.functional.cross_entropy(
                    replay_logits.float(), replay.targets
                )
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
        final_accuracy = _accuracy(
            model, probe.observations, probe.targets, expert_index
        )
        evaluation_row: list[float] = []
        for evaluation_index, evaluation_task in enumerate(curriculum[: task_index + 1]):
            evaluation = suite.sample(
                evaluation_task.as_variant(),
                config.evaluation_size,
                partition=SuitePartition.TEST,
                step=800_000 + task_index,
                device=device,
            )
            inferred_index, _, _, _ = _select_existing_for_batch(
                observations=evaluation.observations,
                model=model,
                condition=condition,
                controller=controller,
                reference_records=reference_records,
                counts=counts,
                genome=genome,
                step_fraction=task_index / max(1, config.tasks - 1),
                previous_reward=previous_reward,
                running_reward=running_reward,
                previous_descriptors=previous_descriptors,
                seed=seed + 10_000 + evaluation_index,
                update_controller_memory=False,
                sample_controller_action=False,
            )
            evaluation_row.append(
                _accuracy(
                    model,
                    evaluation.observations,
                    evaluation.targets,
                    inferred_index,
                )
            )
        accuracy_matrix.append(evaluation_row)
        forgetting = 0.0
        if task_index > 0:
            forgetting = sum(
                max(row[index] for row in accuracy_matrix if index < len(row))
                - evaluation_row[index]
                for index in range(task_index)
            ) / task_index
        previous_reward = (
            final_accuracy - initial_accuracy - 0.35 * forgetting
            - 0.01 * model.parameter_count / config.parameter_cap
        )
        running_reward = 0.85 * running_reward + 0.15 * previous_reward
        previous_descriptors = descriptors
        task_events.append(
            {
                "task_index": task_index,
                "analysis_need": task.analysis_need,
                "variant": task.variant,
                "selected_kind": kind.value,
                "requested_kind": decision.phenotype.value,
                "genotype_action": decision.genotype_index,
                "genotype_probabilities": decision.genotype_probabilities,
                "phenotype_probabilities": decision.phenotype_probabilities,
                "genotype_option": (
                    OPTION_NAMES[decision.genotype_index]
                    if isinstance(controller, OptionFrozenController)
                    else None
                ),
                "added": added,
                "initial_accuracy": initial_accuracy,
                "final_accuracy": final_accuracy,
                "mean_retained_accuracy": sum(evaluation_row) / len(evaluation_row),
                "forgetting": forgetting,
                "parameters": model.parameter_count,
                "active_parameters": sum(
                    parameter.numel()
                    for parameter in model.experts[expert_index].parameters()
                ),
                "genome": genome,
                "estimated_utilities": utilities,
                "task_id_given_to_controller": False,
                "official_test_loaded": False,
            }
        )
    before_hash = hashlib.sha256(
        b"".join(
            parameter.detach().cpu().numpy().tobytes()
            for parameter in model.parameters()
        )
    ).hexdigest()
    inference_records: list[dict[str, Any]] = []
    if isinstance(controller, OptionFrozenController):
        controller.reset_memory()
    for task_index, task in enumerate(curriculum):
        evaluation = suite.sample(
            task.as_variant(),
            config.recovery_evaluation_size,
            partition=SuitePartition.TEST,
            step=990_000,
            device=device,
        )
        inferred_index, decision, _, _ = _select_existing_for_batch(
            observations=evaluation.observations,
            model=model,
            condition=condition,
            controller=controller,
            reference_records=reference_records,
            counts=counts,
            genome=genome,
            step_fraction=1.0,
            previous_reward=previous_reward,
            running_reward=running_reward,
            previous_descriptors=previous_descriptors,
            seed=seed + 20_000 + task_index,
            update_controller_memory=True,
            sample_controller_action=False,
        )
        inference_records.append(
            {
                "task_index": task_index,
                "analysis_need": task.analysis_need,
                "accuracy": _accuracy(
                    model,
                    evaluation.observations,
                    evaluation.targets,
                    inferred_index,
                ),
                "inferred_kind": model.kinds[inferred_index].value,
                "requested_kind": decision.phenotype.value,
            }
        )
    after_hash = hashlib.sha256(
        b"".join(
            parameter.detach().cpu().numpy().tobytes()
            for parameter in model.parameters()
        )
    ).hexdigest()
    checkpoint_path = output_path.with_suffix(".pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        _checkpoint_payload(
            model,
            condition=condition,
            seed=seed,
            history=history,
            genome=genome,
            counts=counts,
            config=config,
        ),
        checkpoint_path,
    )
    result: dict[str, Any] = {
        "schema": "phase5.5-lifetime-v1",
        "condition": condition.value,
        "seed": seed,
        "history": history,
        "curriculum": [asdict(task) for task in curriculum],
        "pass_1_acquisition": task_events,
        "accuracy_matrix": accuracy_matrix,
        "pass_2_frozen_inference": inference_records,
        "inference_weights_unchanged": before_hash == after_hash,
        "final_genome": genome,
        "final_anatomy": tuple(kind.value for kind in model.kinds),
        "final_parameters": model.parameter_count,
        "wall_seconds": time.perf_counter() - started_at,
        "controller_updates_during_lifetime": 0,
        "official_test_loaded": False,
        "checkpoint": str(checkpoint_path),
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_recovery(
    *,
    checkpoint_path: Path,
    recovery_condition: RecoveryCondition,
    controller_path: Path | None,
    reference_records: list[TrialRecord],
    device: torch.device,
    output_path: Path,
) -> list[dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = CurriculumConfig(**payload["config"])
    source_condition = CampaignCondition(payload["condition"])
    controller = load_controller(controller_path, device) if controller_path else None
    records: list[dict[str, Any]] = []
    for need_index, need in enumerate(
        (
            StructuralNeed.LOCAL_MOTIF,
            StructuralNeed.DELAYED_CUE,
            StructuralNeed.DISTANT_MATCH,
            StructuralNeed.GLOBAL_COMBINATION,
        )
    ):
        seed = int(payload["seed"]) + 30_000 + need_index
        torch.manual_seed(seed)
        if recovery_condition in {
            RecoveryCondition.INHERITED,
            RecoveryCondition.GENOME_RESET,
        }:
            model = _load_organism(copy.deepcopy(payload), device)
        elif recovery_condition is RecoveryCondition.REINITIALIZED:
            model = JointModularOrganism(
                input_dimension=config.input_dimension,
                model_dimension=config.model_dimension,
                kinds=tuple(ExpertKind(kind) for kind in payload["kinds"]),
                maximum_branches=config.maximum_branches,
            ).to(device)
        else:
            model = JointModularOrganism(
                input_dimension=config.input_dimension,
                model_dimension=config.model_dimension,
                maximum_branches=config.maximum_branches,
            ).to(device)
        suite = LearnedStructuralNeedSuite(
            seed, config.sequence_length, config.input_dimension
        )
        variant = NeedVariant(need, 400 + need_index, 1.05)
        training_probe = suite.sample(
            variant,
            config.recovery_evaluation_size,
            partition=SuitePartition.META,
            step=770_000,
            device=device,
        )
        genome = tuple(float(value) for value in payload["genome"])
        if recovery_condition in {
            RecoveryCondition.GENOME_RESET,
            RecoveryCondition.REINITIALIZED,
            RecoveryCondition.STATIC_COLD,
        }:
            genome = (0.0,) * len(EXPERT_KINDS)
        counts = tuple(int(value) for value in payload["counts"])
        if isinstance(controller, OptionFrozenController):
            controller.reset_memory()
        expert_index, decision, _, _ = _select_existing_for_batch(
            observations=training_probe.observations,
            model=model,
            condition=source_condition,
            controller=controller,
            reference_records=reference_records,
            counts=counts,
            genome=genome,
            step_fraction=1.0,
            previous_reward=0.0,
            running_reward=0.0,
            previous_descriptors=None,
            seed=seed,
            update_controller_memory=True,
            sample_controller_action=False,
        )
        evaluation = suite.sample(
            variant,
            config.recovery_evaluation_size,
            partition=SuitePartition.TEST,
            step=880_000,
            device=device,
        )
        checkpoints = {0, 4, 8, 16, 24, 32, config.recovery_steps}
        curve = [_accuracy(model, evaluation.observations, evaluation.targets, expert_index)]
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        started_at = time.perf_counter()
        for step in range(1, config.recovery_steps + 1):
            batch = suite.sample(
                variant,
                config.batch_size,
                partition=SuitePartition.META,
                step=900_000 + step,
                device=device,
            )
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(
                batch.observations, mode="hard", forced_index=expert_index
            )
            loss = torch.nn.functional.cross_entropy(logits.float(), batch.targets)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            if step in checkpoints:
                curve.append(
                    _accuracy(model, evaluation.observations, evaluation.targets, expert_index)
                )
        records.append(
            {
                "schema": "phase5.5-recovery-v1",
                "source_condition": source_condition.value,
                "recovery_condition": recovery_condition.value,
                "seed": int(payload["seed"]),
                "history": str(payload["history"]),
                "analysis_need": need.value,
                "curve_steps": tuple(sorted(checkpoints)),
                "accuracy_curve": curve,
                "accuracy_auc": sum(curve) / len(curve),
                "selected_kind": model.kinds[expert_index].value,
                "requested_kind": decision.phenotype.value,
                "parameters": model.parameter_count,
                "wall_seconds": time.perf_counter() - started_at,
                "controller_updates": 0,
                "official_test_loaded": False,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records
