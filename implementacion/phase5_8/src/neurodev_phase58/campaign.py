"""Campaña real de adquisición, inferencia congelada y recuperación genética."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch
from neurodev_phase5.experiments.learned_suite import (
    LearnedStructuralNeedSuite,
    NeedVariant,
    SuitePartition,
)
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed
from neurodev_phase55.controller import (
    FrozenController,
    estimate_utilities,
    load_controller,
    make_state,
)
from neurodev_phase55.curriculum import TaskSpecification, make_curriculum
from neurodev_phase55.modules import EXPERT_KINDS, ExpertKind, JointModularOrganism
from neurodev_phase55.trial_bank import TrialRecord, batch_descriptors
from torch import Tensor, nn

from neurodev_phase58.genome import (
    GenomeKind,
    GenomeOutput,
    GenomeSpec,
    HeritableGenome,
    InheritanceComponent,
    combine_logits,
    inherited_copy,
    parameter_groups,
)


class GeneticTrainingMode(StrEnum):
    JOINT = "JOINT"
    DUAL = "DUAL"
    CONSOLIDATED = "CONSOLIDATED"


class RecoveryCondition(StrEnum):
    INHERITED_ALL = "INHERITED_ALL"
    BODY_GENOME_RESET = "INHERITED_BODY_GENOME_RESET"
    BODY_REINITIALIZED_GENOME = "REINITIALIZED_BODY_INHERITED_GENOME"
    REINITIALIZED_ALL = "REINITIALIZED_ALL"
    ATTENTION_ONLY = "INHERITED_ATTENTION_ONLY"
    RESIDUAL_ONLY = "INHERITED_RESIDUAL_ONLY"
    HEAD_ONLY = "INHERITED_HEAD_ONLY"
    SWAPPED_GENOME = "INHERITED_SWAPPED_GENOME"


@dataclass(frozen=True, slots=True)
class GeneticTrainingConfig:
    mode: GeneticTrainingMode = GeneticTrainingMode.CONSOLIDATED
    genome_learning_rate: float = 6.0e-4
    genome_weight_decay: float = 5.0e-5
    genome_loss_weight: float = 0.40
    replay_weight: float = 0.45
    consolidation_weight: float = 0.08
    importance_decay: float = 0.90
    genome_trainable: bool = True
    reset_each_task: bool = False
    capacity_matched_body: bool = False


@dataclass(frozen=True, slots=True)
class LifetimeConfig:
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
    body_learning_rate: float = 8.0e-4
    body_weight_decay: float = 1.0e-4
    recovery_steps: int = 48
    recovery_evaluation_size: int = 1536
    training_partition: str = "T_META_P5"
    evaluation_partition: str = "T_TEST_P5"


@dataclass(frozen=True, slots=True)
class ConditionSpec:
    name: str
    genome: GenomeSpec
    training: GeneticTrainingConfig


@dataclass(slots=True)
class ConsolidationState:
    anchors: dict[str, Tensor]
    importance: dict[str, Tensor]


def _partition(value: str) -> SuitePartition:
    return SuitePartition(value)


def _hash_modules(body: nn.Module, genome: nn.Module) -> str:
    digest = hashlib.sha256()
    for module in (body, genome):
        for parameter in module.parameters():
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _forward(
    body: JointModularOrganism,
    genome: HeritableGenome,
    observations: Tensor,
    expert_index: int,
) -> tuple[Tensor, GenomeOutput]:
    body_logits, _ = body(observations, mode="hard", forced_index=expert_index)
    genome_output = genome(observations)
    return combine_logits(body_logits, genome_output, genome.spec), genome_output


def _accuracy(
    body: JointModularOrganism,
    genome: HeritableGenome,
    observations: Tensor,
    targets: Tensor,
    expert_index: int,
) -> float:
    body.eval()
    genome.eval()
    with torch.inference_mode():
        logits, _ = _forward(body, genome, observations, expert_index)
        return float((logits.argmax(dim=-1) == targets).float().mean().cpu())


def _genome_only_accuracy(
    genome: HeritableGenome, observations: Tensor, targets: Tensor
) -> float:
    genome.eval()
    with torch.inference_mode():
        logits = genome(observations).logits
        return float((logits.argmax(dim=-1) == targets).float().mean().cpu())


def _fallback_index(
    body: JointModularOrganism,
    desired: ExpertKind,
    utilities: tuple[float, ...],
) -> int:
    matches = [index for index, kind in enumerate(body.kinds) if kind is desired]
    if matches:
        return matches[0]
    return max(
        range(len(body.kinds)),
        key=lambda index: utilities[EXPERT_KINDS.index(body.kinds[index])],
    )


def _select_kind(
    *,
    observations: Tensor,
    body: JointModularOrganism,
    controller: FrozenController,
    reference_records: list[TrialRecord],
    counts: tuple[int, ...],
    task_fraction: float,
    previous_reward: float,
    running_reward: float,
    previous_descriptors: tuple[float, ...] | None,
) -> tuple[ExpertKind, tuple[float, ...], tuple[float, ...], float]:
    descriptors = batch_descriptors(observations)
    utilities = estimate_utilities(descriptors, reference_records)
    novelty = 1.0
    if previous_descriptors is not None:
        difference = torch.tensor(descriptors) - torch.tensor(previous_descriptors)
        novelty = float(difference.square().mean().sqrt().clamp_max(5.0))
    state = make_state(
        descriptors=descriptors,
        utilities=utilities,
        counts=counts,
        genome=(0.0,) * len(EXPERT_KINDS),
        step_fraction=task_fraction,
        parameter_pressure=body.parameter_count / 500_000.0,
        previous_reward=previous_reward,
        running_reward=running_reward,
        novelty=novelty,
    )
    decision = controller.decide(state, deterministic=True)
    return decision.phenotype, descriptors, utilities, novelty


def _new_genome_optimizer(
    genome: HeritableGenome, training: GeneticTrainingConfig
) -> torch.optim.Optimizer | None:
    parameters = list(genome.parameters())
    if not training.genome_trainable or not parameters:
        return None
    return torch.optim.AdamW(
        parameters,
        lr=training.genome_learning_rate,
        weight_decay=training.genome_weight_decay,
    )


def _consolidation_penalty(
    genome: HeritableGenome, state: ConsolidationState | None
) -> Tensor:
    reference = next(genome.parameters(), None)
    if reference is None:
        return torch.zeros(())
    penalty = reference.new_zeros(())
    if state is None:
        return penalty
    for name, parameter in genome.named_parameters():
        if name in state.anchors:
            penalty = penalty + (
                state.importance[name] * (parameter - state.anchors[name]).square()
            ).mean()
    return penalty


def _update_consolidation(
    genome: HeritableGenome,
    observations: Tensor,
    targets: Tensor,
    previous: ConsolidationState | None,
    decay: float,
) -> ConsolidationState | None:
    if genome.parameter_count == 0:
        return None
    genome.train()
    genome.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(genome(observations).logits.float(), targets)
    loss.backward()  # type: ignore[no-untyped-call]
    anchors: dict[str, Tensor] = {}
    importance: dict[str, Tensor] = {}
    for name, parameter in genome.named_parameters():
        anchors[name] = parameter.detach().clone()
        estimate = (
            parameter.grad.detach().square()
            if parameter.grad is not None
            else torch.zeros_like(parameter)
        )
        if previous is not None and name in previous.importance:
            estimate = decay * previous.importance[name] + (1.0 - decay) * estimate
        importance[name] = estimate.clamp_max(10.0)
    genome.zero_grad(set_to_none=True)
    return ConsolidationState(anchors, importance)


def _training_loss(
    *,
    body: JointModularOrganism,
    genome: HeritableGenome,
    observations: Tensor,
    targets: Tensor,
    expert_index: int,
    training: GeneticTrainingConfig,
    consolidation: ConsolidationState | None,
) -> tuple[Tensor, GenomeOutput]:
    logits, genome_output = _forward(body, genome, observations, expert_index)
    loss = torch.nn.functional.cross_entropy(logits.float(), targets)
    if training.mode in {
        GeneticTrainingMode.DUAL,
        GeneticTrainingMode.CONSOLIDATED,
    } and genome.parameter_count:
        loss = loss + training.genome_loss_weight * torch.nn.functional.cross_entropy(
            genome_output.logits.float(), targets
        )
    if training.mode is GeneticTrainingMode.CONSOLIDATED:
        loss = loss + training.consolidation_weight * _consolidation_penalty(
            genome, consolidation
        )
    return loss, genome_output


def _mean_frozen_accuracy(
    *,
    body: JointModularOrganism,
    genome: HeritableGenome,
    suite: LearnedStructuralNeedSuite,
    curriculum: tuple[TaskSpecification, ...],
    routes: list[int],
    evaluation_partition: SuitePartition,
    evaluation_size: int,
    step: int,
    device: torch.device,
) -> tuple[float, list[float], float]:
    accuracies: list[float] = []
    genome_accuracies: list[float] = []
    for index, task in enumerate(curriculum):
        evaluation = suite.sample(
            task.as_variant(),
            evaluation_size,
            partition=evaluation_partition,
            step=step + index,
            device=device,
        )
        accuracies.append(
            _accuracy(
                body,
                genome,
                evaluation.observations,
                evaluation.targets,
                routes[index],
            )
        )
        genome_accuracies.append(
            _genome_only_accuracy(genome, evaluation.observations, evaluation.targets)
        )
    return (
        sum(accuracies) / len(accuracies),
        accuracies,
        sum(genome_accuracies) / len(genome_accuracies),
    )


def _new_body(
    *,
    kinds: tuple[ExpertKind, ...],
    config: LifetimeConfig,
    seed: int,
    device: torch.device,
) -> JointModularOrganism:
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return JointModularOrganism(
            input_dimension=config.input_dimension,
            model_dimension=config.model_dimension,
            kinds=kinds,
            maximum_branches=config.maximum_branches,
        ).to(device)


def _checkpoint_payload(
    *,
    body: JointModularOrganism,
    genome: HeritableGenome,
    condition: ConditionSpec,
    config: LifetimeConfig,
    seed: int,
    history: str,
    counts: tuple[int, ...],
    routes: list[int],
) -> dict[str, Any]:
    return {
        "schema": "phase5.8-checkpoint-v1",
        "body_state_dict": body.state_dict(),
        "body_kinds": tuple(kind.value for kind in body.kinds),
        "genome_state_dict": genome.state_dict(),
        "genome_spec": {**asdict(genome.spec), "kind": genome.spec.kind.value},
        "condition": {
            "name": condition.name,
            "training": {
                **asdict(condition.training),
                "mode": condition.training.mode.value,
            },
        },
        "config": asdict(config),
        "seed": seed,
        "history": history,
        "counts": counts,
        "routes": routes,
    }


def _condition_from_payload(payload: dict[str, Any]) -> ConditionSpec:
    raw_spec = dict(payload["genome_spec"])
    raw_spec["kind"] = GenomeKind(raw_spec["kind"])
    raw_training = dict(payload["condition"]["training"])
    raw_training["mode"] = GeneticTrainingMode(raw_training["mode"])
    return ConditionSpec(
        str(payload["condition"]["name"]),
        GenomeSpec(**raw_spec),
        GeneticTrainingConfig(**raw_training),
    )


def run_lifetime(
    *,
    condition: ConditionSpec,
    seed: int,
    history: str,
    controller_path: Path,
    reference_records: list[TrialRecord],
    config: LifetimeConfig,
    device: torch.device,
    output_path: Path,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    loaded_controller = load_controller(controller_path, device)
    if not isinstance(loaded_controller, FrozenController):
        raise TypeError("Phase 5.8 requires the frozen phenotype v1 controller")
    controller = loaded_controller
    suite = LearnedStructuralNeedSuite(seed, config.sequence_length, config.input_dimension)
    curriculum = make_curriculum(history, seed, config.tasks)
    training_partition = _partition(config.training_partition)
    evaluation_partition = _partition(config.evaluation_partition)
    body = JointModularOrganism(
        input_dimension=config.input_dimension,
        model_dimension=config.model_dimension,
        maximum_branches=config.maximum_branches,
    ).to(device)
    genome = HeritableGenome(condition.genome).to(device)
    body_optimizer = torch.optim.AdamW(
        body.parameters(),
        lr=config.body_learning_rate,
        weight_decay=config.body_weight_decay,
    )
    genome_optimizer = _new_genome_optimizer(genome, condition.training)
    consolidation: ConsolidationState | None = None
    counts = (1,) + (0,) * (len(EXPERT_KINDS) - 1)
    previous_reward = 0.0
    running_reward = 0.0
    previous_descriptors: tuple[float, ...] | None = None
    routes: list[int] = []
    task_events: list[dict[str, Any]] = []
    accuracy_matrix: list[list[float]] = []
    started_at = time.perf_counter()
    for task_index, task in enumerate(curriculum):
        if condition.training.reset_each_task and task_index:
            genome = inherited_copy(
                genome,
                InheritanceComponent.RESET,
                seed=seed + 90_000 + task_index,
                device=device,
            )
            genome_optimizer = _new_genome_optimizer(genome, condition.training)
            consolidation = None
        probe = suite.sample(
            task.as_variant(),
            config.evaluation_size,
            partition=training_partition,
            step=700_000 + task_index,
            device=device,
        )
        desired, descriptors, utilities, novelty = _select_kind(
            observations=probe.observations,
            body=body,
            controller=controller,
            reference_records=reference_records,
            counts=counts,
            task_fraction=task_index / max(1, config.tasks - 1),
            previous_reward=previous_reward,
            running_reward=running_reward,
            previous_descriptors=previous_descriptors,
        )
        added = False
        if desired not in body.kinds and len(body.experts) < config.maximum_branches:
            expert_index = body.add_expert(desired)
            body_optimizer.add_param_group(
                {"params": list(body.experts[expert_index].parameters())}
            )
            body.expose(expert_index)
            added = True
        else:
            expert_index = _fallback_index(body, desired, utilities)
        selected_kind = body.kinds[expert_index]
        updated_counts = list(counts)
        updated_counts[EXPERT_KINDS.index(selected_kind)] += 1
        counts = tuple(updated_counts)
        initial_accuracy = _accuracy(
            body, genome, probe.observations, probe.targets, expert_index
        )
        final_audit = GenomeOutput(
            probe.observations.new_zeros((1, 2)),
            probe.observations.new_zeros(()),
            probe.observations.new_zeros(()),
        )
        for step in range(config.steps_per_task):
            body.train()
            genome.train()
            batch = suite.sample(
                task.as_variant(),
                config.batch_size,
                partition=training_partition,
                step=task_index * 1000 + step,
                device=device,
            )
            body_optimizer.zero_grad(set_to_none=True)
            if genome_optimizer is not None:
                genome_optimizer.zero_grad(set_to_none=True)
            loss, final_audit = _training_loss(
                body=body,
                genome=genome,
                observations=batch.observations,
                targets=batch.targets,
                expert_index=expert_index,
                training=condition.training,
                consolidation=consolidation,
            )
            if task_index and config.replay_batch_size:
                replay_index = (step + seed) % task_index
                replay_task = curriculum[replay_index]
                replay = suite.sample(
                    replay_task.as_variant(),
                    config.replay_batch_size,
                    partition=training_partition,
                    step=500_000 + task_index * 1000 + step,
                    device=device,
                )
                replay_loss, _ = _training_loss(
                    body=body,
                    genome=genome,
                    observations=replay.observations,
                    targets=replay.targets,
                    expert_index=routes[replay_index],
                    training=condition.training,
                    consolidation=consolidation,
                )
                loss = loss + condition.training.replay_weight * replay_loss
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(body.parameters(), 3.0)
            if genome_optimizer is not None:
                torch.nn.utils.clip_grad_norm_(genome.parameters(), 3.0)
            body_optimizer.step()
            if genome_optimizer is not None:
                genome_optimizer.step()
        routes.append(expert_index)
        final_accuracy = _accuracy(
            body, genome, probe.observations, probe.targets, expert_index
        )
        evaluation_row: list[float] = []
        for previous_index, previous_task in enumerate(curriculum[: task_index + 1]):
            evaluation = suite.sample(
                previous_task.as_variant(),
                config.evaluation_size,
                partition=evaluation_partition,
                step=800_000 + task_index,
                device=device,
            )
            evaluation_row.append(
                _accuracy(
                    body,
                    genome,
                    evaluation.observations,
                    evaluation.targets,
                    routes[previous_index],
                )
            )
        accuracy_matrix.append(evaluation_row)
        forgetting = 0.0
        if task_index:
            forgetting = sum(
                max(row[index] for row in accuracy_matrix if index < len(row))
                - evaluation_row[index]
                for index in range(task_index)
            ) / task_index
        previous_reward = (
            final_accuracy
            - initial_accuracy
            - 0.35 * forgetting
            - 0.01
            * (body.parameter_count + genome.parameter_count)
            / config.parameter_cap
        )
        running_reward = 0.85 * running_reward + 0.15 * previous_reward
        previous_descriptors = descriptors
        if condition.training.mode is GeneticTrainingMode.CONSOLIDATED:
            consolidation = _update_consolidation(
                genome,
                probe.observations,
                probe.targets,
                consolidation,
                condition.training.importance_decay,
            )
        task_events.append(
            {
                "task_index": task_index,
                "analysis_need": task.analysis_need,
                "variant": task.variant,
                "selected_kind": selected_kind.value,
                "requested_kind": desired.value,
                "added": added,
                "initial_accuracy": initial_accuracy,
                "final_accuracy": final_accuracy,
                "mean_retained_accuracy": sum(evaluation_row) / len(evaluation_row),
                "forgetting": forgetting,
                "body_parameters": body.parameter_count,
                "genome_parameters": genome.parameter_count,
                "genome_l2_rms": genome.l2_rms(),
                "attention_entropy": float(final_audit.attention_entropy.detach().cpu()),
                "residual_gate": float(final_audit.residual_gate.detach().cpu()),
                "novelty": novelty,
                "task_id_given": False,
                "official_test_loaded": False,
            }
        )
    before_hash = _hash_modules(body, genome)
    frozen_retention, frozen_accuracies, genome_only = _mean_frozen_accuracy(
        body=body,
        genome=genome,
        suite=suite,
        curriculum=curriculum,
        routes=routes,
        evaluation_partition=evaluation_partition,
        evaluation_size=config.recovery_evaluation_size,
        step=990_000,
        device=device,
    )
    reset_genome = inherited_copy(
        genome, InheritanceComponent.RESET, seed=seed + 91_000, device=device
    )
    body_reset_retention, _, _ = _mean_frozen_accuracy(
        body=body,
        genome=reset_genome,
        suite=suite,
        curriculum=curriculum,
        routes=routes,
        evaluation_partition=evaluation_partition,
        evaluation_size=config.recovery_evaluation_size,
        step=990_000,
        device=device,
    )
    new_body = _new_body(
        kinds=tuple(body.kinds), config=config, seed=seed + 92_000, device=device
    )
    genome_with_new_body, _, _ = _mean_frozen_accuracy(
        body=new_body,
        genome=genome,
        suite=suite,
        curriculum=curriculum,
        routes=routes,
        evaluation_partition=evaluation_partition,
        evaluation_size=config.recovery_evaluation_size,
        step=991_000,
        device=device,
    )
    new_body_reset, _, _ = _mean_frozen_accuracy(
        body=new_body,
        genome=reset_genome,
        suite=suite,
        curriculum=curriculum,
        routes=routes,
        evaluation_partition=evaluation_partition,
        evaluation_size=config.recovery_evaluation_size,
        step=991_000,
        device=device,
    )
    after_hash = _hash_modules(body, genome)
    checkpoint_path = output_path.with_suffix(".pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        _checkpoint_payload(
            body=body,
            genome=genome,
            condition=condition,
            config=config,
            seed=seed,
            history=history,
            counts=counts,
            routes=routes,
        ),
        checkpoint_path,
    )
    acquisition = sum(event["final_accuracy"] for event in task_events) / len(task_events)
    final_forgetting = sum(event["forgetting"] for event in task_events) / len(task_events)
    result: dict[str, Any] = {
        "schema": "phase5.8-lifetime-v1",
        "condition": condition.name,
        "seed": seed,
        "history": history,
        "genome_spec": {**asdict(genome.spec), "kind": genome.spec.kind.value},
        "genetic_training": {
            **asdict(condition.training),
            "mode": condition.training.mode.value,
        },
        "curriculum": [asdict(task) for task in curriculum],
        "pass_1_acquisition": task_events,
        "accuracy_matrix": accuracy_matrix,
        "pass_2_frozen_inference": {
            "mean_accuracy": frozen_retention,
            "accuracies": frozen_accuracies,
            "genome_only_mean_accuracy": genome_only,
        },
        "causal_audit": {
            "body_fixed_inherited_genome": frozen_retention,
            "body_fixed_reset_genome": body_reset_retention,
            "body_fixed_genome_gap": frozen_retention - body_reset_retention,
            "reinitialized_body_inherited_genome": genome_with_new_body,
            "reinitialized_body_reset_genome": new_body_reset,
            "genome_only_recovery_gap": genome_with_new_body - new_body_reset,
        },
        "summary": {
            "mean_acquisition": acquisition,
            "frozen_retention": frozen_retention,
            "mean_forgetting": final_forgetting,
        },
        "inference_weights_unchanged": before_hash == after_hash,
        "final_anatomy": tuple(kind.value for kind in body.kinds),
        "body_parameters": body.parameter_count,
        "genome_parameters": genome.parameter_count,
        "genome_parameter_groups": parameter_groups(genome),
        "total_parameters": body.parameter_count + genome.parameter_count,
        "wall_seconds": time.perf_counter() - started_at,
        "controller_updates": 0,
        "official_test_loaded": False,
        "checkpoint": str(checkpoint_path),
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _load_body(payload: dict[str, Any], device: torch.device) -> JointModularOrganism:
    config = LifetimeConfig(**payload["config"])
    body = JointModularOrganism(
        input_dimension=config.input_dimension,
        model_dimension=config.model_dimension,
        kinds=tuple(ExpertKind(kind) for kind in payload["body_kinds"]),
        maximum_branches=config.maximum_branches,
    ).to(device)
    body.load_state_dict(payload["body_state_dict"])
    return body


def _load_genome(payload: dict[str, Any], device: torch.device) -> HeritableGenome:
    condition = _condition_from_payload(payload)
    genome = HeritableGenome(condition.genome).to(device)
    genome.load_state_dict(payload["genome_state_dict"])
    return genome


def _recovery_objects(
    *,
    payload: dict[str, Any],
    recovery: RecoveryCondition,
    swapped_payload: dict[str, Any] | None,
    need_index: int,
    device: torch.device,
) -> tuple[JointModularOrganism, HeritableGenome]:
    config = LifetimeConfig(**payload["config"])
    condition = _condition_from_payload(payload)
    source_genome = _load_genome(payload, device)
    capacity_body = condition.training.capacity_matched_body
    reinitialize_body = recovery in {
        RecoveryCondition.BODY_REINITIALIZED_GENOME,
        RecoveryCondition.REINITIALIZED_ALL,
    }
    if reinitialize_body:
        body = _new_body(
            kinds=tuple(ExpertKind(kind) for kind in payload["body_kinds"]),
            config=config,
            seed=int(payload["seed"]) + 93_000 + need_index,
            device=device,
        )
    else:
        body = _load_body(copy.deepcopy(payload), device)
    component = InheritanceComponent.FULL
    if recovery in {RecoveryCondition.BODY_GENOME_RESET, RecoveryCondition.REINITIALIZED_ALL}:
        component = InheritanceComponent.RESET
    elif recovery is RecoveryCondition.ATTENTION_ONLY:
        component = InheritanceComponent.ATTENTION_ONLY
    elif recovery is RecoveryCondition.RESIDUAL_ONLY:
        component = InheritanceComponent.RESIDUAL_ONLY
    elif recovery is RecoveryCondition.HEAD_ONLY:
        component = InheritanceComponent.HEAD_ONLY
    if capacity_body:
        component = (
            InheritanceComponent.RESET if reinitialize_body else InheritanceComponent.FULL
        )
    if recovery is RecoveryCondition.SWAPPED_GENOME:
        if swapped_payload is None:
            raise ValueError("swapped recovery requires a paired checkpoint")
        source_genome = _load_genome(swapped_payload, device)
        component = InheritanceComponent.FULL
    genome = inherited_copy(
        source_genome,
        component,
        seed=int(payload["seed"]) + 94_000 + need_index,
        device=device,
    )
    return body, genome


def run_recovery(
    *,
    checkpoint_path: Path,
    recovery_condition: RecoveryCondition,
    controller_path: Path,
    reference_records: list[TrialRecord],
    device: torch.device,
    output_path: Path,
    swapped_checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    swapped_payload = (
        torch.load(swapped_checkpoint_path, map_location="cpu", weights_only=True)
        if swapped_checkpoint_path is not None
        else None
    )
    config = LifetimeConfig(**payload["config"])
    condition = _condition_from_payload(payload)
    loaded_controller = load_controller(controller_path, device)
    if not isinstance(loaded_controller, FrozenController):
        raise TypeError("Phase 5.8 requires the frozen phenotype v1 controller")
    controller = loaded_controller
    records: list[dict[str, Any]] = []
    needs = (
        StructuralNeed.LOCAL_MOTIF,
        StructuralNeed.DELAYED_CUE,
        StructuralNeed.DISTANT_MATCH,
        StructuralNeed.GLOBAL_COMBINATION,
    )
    for need_index, need in enumerate(needs):
        seed = int(payload["seed"]) + 30_000 + need_index
        torch.manual_seed(seed)
        body, genome = _recovery_objects(
            payload=payload,
            recovery=recovery_condition,
            swapped_payload=swapped_payload,
            need_index=need_index,
            device=device,
        )
        suite = LearnedStructuralNeedSuite(seed, config.sequence_length, config.input_dimension)
        variant = NeedVariant(need, 400 + need_index, 1.05)
        training_probe = suite.sample(
            variant,
            config.recovery_evaluation_size,
            partition=_partition(config.training_partition),
            step=770_000,
            device=device,
        )
        desired, _, utilities, _ = _select_kind(
            observations=training_probe.observations,
            body=body,
            controller=controller,
            reference_records=reference_records,
            counts=tuple(int(value) for value in payload["counts"]),
            task_fraction=1.0,
            previous_reward=0.0,
            running_reward=0.0,
            previous_descriptors=None,
        )
        expert_index = _fallback_index(body, desired, utilities)
        evaluation = suite.sample(
            variant,
            config.recovery_evaluation_size,
            partition=_partition(config.evaluation_partition),
            step=880_000,
            device=device,
        )
        checkpoints = {0, 4, 8, 16, 24, 32, config.recovery_steps}
        curve = [
            _accuracy(body, genome, evaluation.observations, evaluation.targets, expert_index)
        ]
        genome_only_curve = [
            _genome_only_accuracy(genome, evaluation.observations, evaluation.targets)
        ]
        body_optimizer = torch.optim.AdamW(
            body.parameters(),
            lr=config.body_learning_rate,
            weight_decay=config.body_weight_decay,
        )
        genome_optimizer = _new_genome_optimizer(genome, condition.training)
        started_at = time.perf_counter()
        for step in range(1, config.recovery_steps + 1):
            batch = suite.sample(
                variant,
                config.batch_size,
                partition=_partition(config.training_partition),
                step=900_000 + step,
                device=device,
            )
            body.train()
            genome.train()
            body_optimizer.zero_grad(set_to_none=True)
            if genome_optimizer is not None:
                genome_optimizer.zero_grad(set_to_none=True)
            loss, _ = _training_loss(
                body=body,
                genome=genome,
                observations=batch.observations,
                targets=batch.targets,
                expert_index=expert_index,
                training=condition.training,
                consolidation=None,
            )
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(body.parameters(), 3.0)
            if genome_optimizer is not None:
                torch.nn.utils.clip_grad_norm_(genome.parameters(), 3.0)
            body_optimizer.step()
            if genome_optimizer is not None:
                genome_optimizer.step()
            if step in checkpoints:
                curve.append(
                    _accuracy(
                        body,
                        genome,
                        evaluation.observations,
                        evaluation.targets,
                        expert_index,
                    )
                )
                genome_only_curve.append(
                    _genome_only_accuracy(
                        genome, evaluation.observations, evaluation.targets
                    )
                )
        records.append(
            {
                "schema": "phase5.8-recovery-v1",
                "source_condition": condition.name,
                "recovery_condition": recovery_condition.value,
                "seed": int(payload["seed"]),
                "history": str(payload["history"]),
                "analysis_need": need.value,
                "curve_steps": tuple(sorted(checkpoints)),
                "accuracy_curve": curve,
                "accuracy_auc": sum(curve) / len(curve),
                "genome_only_curve": genome_only_curve,
                "genome_only_auc": sum(genome_only_curve) / len(genome_only_curve),
                "selected_kind": body.kinds[expert_index].value,
                "requested_kind": desired.value,
                "body_parameters": body.parameter_count,
                "genome_parameters": genome.parameter_count,
                "wall_seconds": time.perf_counter() - started_at,
                "controller_updates": 0,
                "official_test_loaded": False,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def discovery_score(result: dict[str, Any]) -> float:
    summary = result["summary"]
    causal = result["causal_audit"]
    cost = math.log1p(float(result["genome_parameters"]) / 1000.0)
    return float(
        summary["frozen_retention"]
        + 0.50 * causal["body_fixed_genome_gap"]
        + 0.35 * causal["genome_only_recovery_gap"]
        - 0.25 * summary["mean_forgetting"]
        - 0.015 * cost
    )
