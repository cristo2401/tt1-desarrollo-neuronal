"""Continuación interferente pareada de los organismos Phase 5.8."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from neurodev_phase5.experiments.learned_suite import (
    LearnedStructuralNeedSuite,
    SuitePartition,
)
from neurodev_phase55.controller import FrozenController, load_controller
from neurodev_phase55.curriculum import make_curriculum
from neurodev_phase55.modules import EXPERT_KINDS
from neurodev_phase55.trial_bank import TrialRecord
from neurodev_phase58.campaign import (
    ConditionSpec,
    GeneticTrainingConfig,
    GeneticTrainingMode,
    LifetimeConfig,
    RecoveryCondition,
    _accuracy,
    _checkpoint_payload,
    _fallback_index,
    _forward,
    _hash_modules,
    _load_body,
    _load_genome,
    _mean_frozen_accuracy,
    _select_kind,
    run_recovery,
)
from neurodev_phase58.genome import InheritanceComponent, inherited_copy

from neurodev_phase585.consolidation import ConsolidationKind, GeneticConsolidator

SEEDS: tuple[int, ...] = tuple(range(8601, 8613))
CONDITIONS: tuple[ConsolidationKind, ...] = tuple(ConsolidationKind)


def _fisher(
    genome: torch.nn.Module, observations: torch.Tensor, targets: torch.Tensor
) -> dict[str, torch.Tensor]:
    genome.zero_grad(set_to_none=True)
    output = genome(observations)
    loss = torch.nn.functional.cross_entropy(output.logits.float(), targets)
    loss.backward()  # type: ignore[no-untyped-call]
    result = {
        name: (
            parameter.grad.detach().square().clone()
            if parameter.grad is not None
            else torch.zeros_like(parameter)
        )
        for name, parameter in genome.named_parameters()
    }
    genome.zero_grad(set_to_none=True)
    return result


def run_stress_lifetime(
    *,
    source_checkpoint: Path,
    condition: ConsolidationKind,
    seed: int,
    controller_path: Path,
    reference_records: list[TrialRecord],
    output_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    payload = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    body = _load_body(payload, device)
    genome = _load_genome(payload, device)
    loaded = load_controller(controller_path, device)
    if not isinstance(loaded, FrozenController):
        raise TypeError("Phase 5.85 requires phenotype v1")
    controller = loaded
    config = LifetimeConfig(
        tasks=18,
        steps_per_task=32,
        batch_size=128,
        replay_batch_size=16,
        evaluation_size=512,
        recovery_evaluation_size=768,
    )
    history = ("local", "temporal", "relational")[(seed - 8601) % 3]
    curriculum = make_curriculum(history, seed + 10_000, config.tasks)
    suite = LearnedStructuralNeedSuite(seed, config.sequence_length, config.input_dimension)
    body_optimizer = torch.optim.AdamW(
        body.parameters(), lr=config.body_learning_rate, weight_decay=config.body_weight_decay
    )
    genome_optimizer = torch.optim.AdamW(
        genome.parameters(), lr=6.0e-4, weight_decay=5.0e-5
    )
    consolidator = GeneticConsolidator(condition, genome)
    counts = tuple(int(value) for value in payload["counts"])
    previous_reward = 0.0
    running_reward = 0.0
    previous_descriptors: tuple[float, ...] | None = None
    routes: list[int] = []
    matrix: list[list[float]] = []
    events: list[dict[str, Any]] = []
    started = time.perf_counter()
    for task_index, task in enumerate(curriculum):
        probe = suite.sample(
            task.as_variant(),
            config.evaluation_size,
            partition=SuitePartition.META,
            step=710_000 + task_index,
            device=device,
        )
        desired, descriptors, utilities, novelty = _select_kind(
            observations=probe.observations,
            body=body,
            controller=controller,
            reference_records=reference_records,
            counts=counts,
            task_fraction=task_index / (config.tasks - 1),
            previous_reward=previous_reward,
            running_reward=running_reward,
            previous_descriptors=previous_descriptors,
        )
        if desired not in body.kinds and len(body.experts) < config.maximum_branches:
            expert_index = body.add_expert(desired)
            body_optimizer.add_param_group(
                {"params": list(body.experts[expert_index].parameters())}
            )
            body.expose(expert_index)
        else:
            expert_index = _fallback_index(body, desired, utilities)
        selected = body.kinds[expert_index]
        updated = list(counts)
        updated[EXPERT_KINDS.index(selected)] += 1
        counts = tuple(updated)
        initial = _accuracy(body, genome, probe.observations, probe.targets, expert_index)
        for step in range(config.steps_per_task):
            body.train()
            genome.train()
            batch = suite.sample(
                task.as_variant(),
                config.batch_size,
                partition=SuitePartition.META,
                step=task_index * 1000 + step,
                device=device,
            )
            body_optimizer.zero_grad(set_to_none=True)
            genome_optimizer.zero_grad(set_to_none=True)
            consolidator.prepare_step(genome)
            logits, gene = _forward(body, genome, batch.observations, expert_index)
            loss = torch.nn.functional.cross_entropy(logits.float(), batch.targets)
            loss = loss + 0.40 * torch.nn.functional.cross_entropy(
                gene.logits.float(), batch.targets
            )
            if task_index:
                replay_index = (step + seed) % task_index
                replay = suite.sample(
                    curriculum[replay_index].as_variant(),
                    config.replay_batch_size,
                    partition=SuitePartition.META,
                    step=510_000 + task_index * 1000 + step,
                    device=device,
                )
                replay_logits, replay_gene = _forward(
                    body, genome, replay.observations, routes[replay_index]
                )
                replay_loss = torch.nn.functional.cross_entropy(
                    replay_logits.float(), replay.targets
                ) + 0.40 * torch.nn.functional.cross_entropy(
                    replay_gene.logits.float(), replay.targets
                )
                loss = loss + 0.45 * replay_loss
            loss = loss + consolidator.penalty(genome)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(body.parameters(), 3.0)
            torch.nn.utils.clip_grad_norm_(genome.parameters(), 3.0)
            consolidator.transform_gradients(genome)
            body_optimizer.step()
            genome_optimizer.step()
            consolidator.after_step(genome)
        routes.append(expert_index)
        final = _accuracy(body, genome, probe.observations, probe.targets, expert_index)
        row: list[float] = []
        for previous_index, previous_task in enumerate(curriculum[: task_index + 1]):
            evaluation = suite.sample(
                previous_task.as_variant(),
                config.evaluation_size,
                partition=SuitePartition.TEST,
                step=810_000 + task_index,
                device=device,
            )
            row.append(
                _accuracy(
                    body,
                    genome,
                    evaluation.observations,
                    evaluation.targets,
                    routes[previous_index],
                )
            )
        matrix.append(row)
        forgetting = 0.0
        if task_index:
            forgetting = statistics.mean(
                max(previous[index] for previous in matrix if index < len(previous))
                - row[index]
                for index in range(task_index)
            )
        consolidator.end_task(
            genome,
            _fisher(genome, probe.observations, probe.targets),
            novelty=novelty,
            forgetting=forgetting,
        )
        previous_reward = final - initial - 0.35 * forgetting
        running_reward = 0.85 * running_reward + 0.15 * previous_reward
        previous_descriptors = descriptors
        events.append(
            {
                "task": task_index,
                "need": task.analysis_need,
                "initial": initial,
                "final": final,
                "retention": statistics.mean(row),
                "forgetting": forgetting,
                "novelty": novelty,
                "mean_plasticity": consolidator.mean_plasticity,
            }
        )
    before = _hash_modules(body, genome)
    retention, accuracies, genome_only = _mean_frozen_accuracy(
        body=body,
        genome=genome,
        suite=suite,
        curriculum=curriculum,
        routes=routes,
        evaluation_partition=SuitePartition.TEST,
        evaluation_size=config.recovery_evaluation_size,
        step=995_000,
        device=device,
    )
    reset = inherited_copy(
        genome, InheritanceComponent.RESET, seed=seed + 70_000, device=device
    )
    reset_retention, _, _ = _mean_frozen_accuracy(
        body=body,
        genome=reset,
        suite=suite,
        curriculum=curriculum,
        routes=routes,
        evaluation_partition=SuitePartition.TEST,
        evaluation_size=config.recovery_evaluation_size,
        step=995_000,
        device=device,
    )
    after = _hash_modules(body, genome)
    p58_condition = ConditionSpec(
        f"P585_{condition.value}",
        genome.spec,
        GeneticTrainingConfig(mode=GeneticTrainingMode.DUAL),
    )
    checkpoint = output_path.with_suffix(".pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        _checkpoint_payload(
            body=body,
            genome=genome,
            condition=p58_condition,
            config=config,
            seed=seed,
            history=history,
            counts=counts,
            routes=routes,
        ),
        checkpoint,
    )
    result: dict[str, Any] = {
        "schema": "phase5.85-stress-v1",
        "condition": condition.value,
        "seed": seed,
        "source_checkpoint": str(source_checkpoint),
        "history": history,
        "events": events,
        "accuracy_matrix": matrix,
        "summary": {
            "acquisition": statistics.mean(event["final"] for event in events),
            "frozen_retention": retention,
            "forgetting": statistics.mean(event["forgetting"] for event in events),
            "causal_genome_gap": retention - reset_retention,
            "genome_only_accuracy": genome_only,
            "mean_plasticity": statistics.mean(
                event["mean_plasticity"] for event in events
            ),
        },
        "frozen_accuracies": accuracies,
        "inference_weights_unchanged": before == after,
        "controller_updates": 0,
        "official_test_loaded": False,
        "wall_seconds": time.perf_counter() - started,
        "checkpoint": str(checkpoint),
        "genome_spec": {**asdict(genome.spec), "kind": genome.spec.kind.value},
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_campaign(
    *,
    phase58_root: Path,
    controller_path: Path,
    reference_records: list[TrialRecord],
    output_root: Path,
    device: torch.device,
) -> dict[str, Any]:
    for index, seed in enumerate(SEEDS):
        source_seed = 8501 + index
        source = phase58_root / f"{source_seed}_SELECTED_CONSOLIDATED.pt"
        for condition in CONDITIONS:
            output = output_root / "lifetimes" / f"{seed}_{condition.value}.json"
            if not (output.exists() and output.with_suffix(".pt").exists()):
                run_stress_lifetime(
                    source_checkpoint=source,
                    condition=condition,
                    seed=seed,
                    controller_path=controller_path,
                    reference_records=reference_records,
                    output_path=output,
                    device=device,
                )
    for seed in SEEDS:
        for condition in CONDITIONS:
            checkpoint = output_root / "lifetimes" / f"{seed}_{condition.value}.pt"
            for recovery in (
                RecoveryCondition.INHERITED_ALL,
                RecoveryCondition.BODY_GENOME_RESET,
                RecoveryCondition.BODY_REINITIALIZED_GENOME,
                RecoveryCondition.REINITIALIZED_ALL,
            ):
                output = output_root / "recovery" / f"{seed}_{condition.value}_{recovery.value}.json"
                if not output.exists():
                    run_recovery(
                        checkpoint_path=checkpoint,
                        recovery_condition=recovery,
                        controller_path=controller_path,
                        reference_records=reference_records,
                        device=device,
                        output_path=output,
                    )
    manifest = {
        "schema": "phase5.85-manifest-v1",
        "status": "COMPLETE_NOT_ANALYSED",
        "lifetimes": len(SEEDS) * len(CONDITIONS),
        "recovery_files": len(SEEDS) * len(CONDITIONS) * 4,
        "recovery_curves": len(SEEDS) * len(CONDITIONS) * 16,
        "official_test_loaded": False,
        "controller_updates": 0,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
