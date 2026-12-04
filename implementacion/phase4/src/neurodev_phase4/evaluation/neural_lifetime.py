"""Vida neuronal genotipo-condicionada para la campaña canónica Phase 4."""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from typing import Any, cast

import torch
from neurodev_phase2.development.actions import OptimizerPolicy
from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock
from neurodev_phase2.morphisms.add_residual import add_zero_residual_block
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase2.morphisms.optimizer_transfer import transfer_adamw
from neurodev_phase2.morphisms.remove_residual import remove_dormant_residual_block
from neurodev_phase2.morphisms.widen_linear import widen_linear
from neurodev_phase3.regulation.controls import RegulatorObservation
from neurodev_phase3.regulation.sample_weighting import normalized_sample_weights
from torch import Tensor, nn

from neurodev_phase4.evaluation.fitness import (
    LifetimeCost,
    LifetimeResult,
    PhenotypeDescriptor,
    StabilityRecord,
)
from neurodev_phase4.evaluation.neural_data import (
    FashionEvolutionData,
    NeuralTask,
    TensorBatchStream,
    task_bundle_hash,
)
from neurodev_phase4.evaluation.scenario_bundle import Scenario
from neurodev_phase4.genome.birth import OrganismInstance
from neurodev_phase4.genome.decoder import DecodedGenome


class NeuralLifetimeRunner:
    def __init__(
        self,
        data: FashionEvolutionData,
        config: dict[str, Any],
        device: torch.device,
    ) -> None:
        self.data = data
        self.config = config
        self.device = device
        self.details: dict[str, dict[str, Any]] = {}

    def __call__(self, organism: OrganismInstance, scenario: Scenario) -> LifetimeResult:
        started = time.perf_counter()
        torch.manual_seed(scenario.streams.data)
        torch.cuda.manual_seed_all(scenario.streams.data)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
        model = organism.model.to(self.device)
        optimizer = organism.optimizer
        _move_optimizer(optimizer, self.device)
        tasks = self.data.tasks(scenario.partition, scenario.task_order_seed)
        training = cast(dict[str, Any], self.config["training"])
        structure = cast(dict[str, Any], self.config["structure"])
        hard_cap = int(structure["hard_parameter_cap"])
        steps_per_task = int(training["steps_per_task"])
        diagnostic_interval = int(training["diagnostic_interval"])
        total_steps = steps_per_task * len(tasks)
        base_lr = float(training["learning_rate"])

        acquisition_matrix: list[list[float]] = []
        adaptation_curves: list[list[float]] = []
        best_scores: list[float] = []
        growth_events: list[dict[str, Any]] = []
        prune_events: list[dict[str, Any]] = []
        control_trace: list[dict[str, float | int | str]] = []
        parameter_trajectory = [parameter_count(model)]
        replay_ratios: list[float] = []
        lr_multipliers: list[float] = []
        weight_entropies: list[float] = []
        loss_history: list[float] = []
        global_step = 0
        persistence = 0
        last_structure = -10**9
        block_birth_steps: list[int] = []
        rollbacks = 0
        invalid_proposals = 0
        destructive_prunes = 0
        nonfinite_events = 0
        max_function_delta = 0.0
        training_macs = 0
        parameter_steps = 0

        for task_index, task in enumerate(tasks):
            stream = TensorBatchStream(
                task.train_x,
                task.train_y,
                int(training["batch_size"]),
                scenario.streams.data + 1009 * (task_index + 1),
            )
            task_curve: list[float] = []
            for task_step in range(1, steps_per_task + 1):
                global_step += 1
                current_x, current_y = stream.next()
                if global_step % int(training["replay_add_interval"]) == 0:
                    count = min(int(training["replay_add_count"]), len(current_y))
                    organism.lifetime.replay.add_batch(
                        current_x[:count], current_y[:count], task_id=task.task_id
                    )
                controls = organism.lifetime.regulator.controls
                observations, targets = _compose_batch(
                    current_x,
                    current_y,
                    organism,
                    controls.replay_ratio,
                    self.device,
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(observations)
                losses = nn.functional.cross_entropy(logits, targets, reduction="none")
                weights = normalized_sample_weights(targets, controls.group_weights)
                loss = (losses * weights).mean()
                if not torch.isfinite(loss):
                    nonfinite_events += 1
                    raise FloatingPointError("non-finite Phase 4 lifetime loss")
                loss.backward()  # type: ignore[no-untyped-call]
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(training["gradient_clip_norm"])
                )
                if not torch.isfinite(norm):
                    nonfinite_events += 1
                    raise FloatingPointError("non-finite Phase 4 gradient")
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * controls.lr_multiplier
                optimizer.step()
                batch_macs = 3 * _forward_macs(model) * len(targets)
                training_macs += batch_macs
                parameter_steps += parameter_count(model)
                replay_ratios.append(controls.replay_ratio)
                lr_multipliers.append(controls.lr_multiplier)
                weight_entropies.append(_weight_entropy(weights))

                if task_step % diagnostic_interval == 0:
                    evaluation = evaluate_model(
                        model,
                        task.evaluate_x,
                        task.evaluate_y,
                        self.device,
                        int(training["probe_size"]),
                    )
                    task_curve.append(evaluation["accuracy"])
                    seen = _evaluate_tasks(
                        model,
                        tasks[: task_index + 1],
                        self.device,
                        int(training["probe_size"]),
                    )
                    forgetting = _maximum_forgetting(seen, best_scores)
                    interference = _mean_forgetting(seen, best_scores)
                    plateau = _plateau(loss_history, evaluation["loss"])
                    novelty = max(0.0, 1.0 - task_step / steps_per_task)
                    batch_accuracy = float((logits.argmax(1) == targets).float().mean().item())
                    overfit = max(0.0, batch_accuracy - evaluation["accuracy"])
                    underfit = max(0.0, (0.85 - evaluation["accuracy"]) / 0.85)
                    gradient_instability = min(1.0, float(norm.item()) / 10.0)
                    groups = _group_observations(targets, losses.detach())
                    profile = organism.decoded.learning
                    observation = RegulatorObservation(
                        train_loss=float(loss.item()),
                        validation_loss=evaluation["loss"],
                        plateau=plateau,
                        gradient_instability=gradient_instability,
                        forgetting=min(1.0, forgetting * profile.forgetting_gate),
                        interference=min(1.0, interference * profile.identity_pull),
                        novelty=min(1.0, novelty * profile.novelty_gate),
                        recent_mutation=float(global_step - last_structure < diagnostic_interval),
                        group_loss_gaps=tuple(
                            (label, gap * (1.0 + profile.uncertainty_response))
                            for label, gap, _ in groups
                        ),
                        group_underrepresentation=tuple(
                            (
                                label,
                                max(0.0, under * (1.0 + profile.frequency_response)),
                            )
                            for label, _, under in groups
                        ),
                    )
                    controls = organism.lifetime.regulator.update(observation)
                    control_trace.append(
                        {
                            "step": global_step,
                            "task": task.task_id,
                            "lr": controls.lr_multiplier,
                            "replay": controls.replay_ratio,
                            "forgetting": forgetting,
                            "current_accuracy": evaluation["accuracy"],
                        }
                    )
                    score = _growth_score(
                        organism.decoded,
                        plateau,
                        novelty,
                        interference,
                        underfit,
                        overfit,
                        parameter_count(model) / hard_cap,
                    )
                    threshold = organism.decoded.development.controller.growth_threshold
                    persistence = persistence + 1 if score >= threshold else 0
                    required = _scaled_int(
                        organism.decoded.development.homeostasis.persistence_windows,
                        float(training["time_scale"]),
                        minimum=1,
                    )
                    cooldown = _scaled_int(
                        organism.decoded.development.homeostasis.structural_cooldown,
                        float(training["time_scale"]),
                        minimum=diagnostic_interval,
                    )
                    if (
                        persistence >= required
                        and global_step - last_structure >= cooldown
                        and len(growth_events) < int(structure["maximum_actions_per_life"])
                    ):
                        outcome = _grow(
                            model,
                            optimizer,
                            organism.decoded,
                            task,
                            global_step,
                            hard_cap,
                            float(structure["function_tolerance"]),
                            growth_events,
                            self.device,
                        )
                        if outcome is None:
                            invalid_proposals += 1
                        else:
                            model, optimizer, event = outcome
                            organism.model = model
                            organism.optimizer = optimizer
                            growth_events.append(event)
                            parameter_trajectory.append(parameter_count(model))
                            if event["action"] == "ADD_BLOCK":
                                block_birth_steps.append(global_step)
                            max_function_delta = max(
                                max_function_delta, float(event["function_delta"])
                            )
                            last_structure = global_step
                        persistence = 0
                    loss_history.append(evaluation["loss"])

            full_scores = _evaluate_tasks(model, tasks[: task_index + 1], self.device, None)
            acquisition_matrix.append(full_scores)
            best_scores = [
                max(best_scores[index] if index < len(best_scores) else 0.0, score)
                for index, score in enumerate(full_scores)
            ]
            adaptation_curves.append(task_curve)
            model, optimizer, events, births, rejected = _prune_blocks(
                model,
                optimizer,
                organism.decoded,
                tasks[: task_index + 1],
                block_birth_steps,
                global_step,
                float(training["time_scale"]),
                float(structure["maximum_prune_damage"]),
                self.device,
            )
            organism.model = model
            organism.optimizer = optimizer
            prune_events.extend(events)
            block_birth_steps = births
            destructive_prunes += rejected
            if any(bool(event["accepted"]) for event in events):
                parameter_trajectory.append(parameter_count(model))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_seconds = time.perf_counter() - started
        final_scores = acquisition_matrix[-1]
        diagonal = [acquisition_matrix[index][index] for index in range(len(tasks))]
        forgetting_values = [
            max(0.0, diagonal[index] - final_scores[index])
            for index in range(len(tasks) - 1)
        ]
        forgetting = sum(forgetting_values) / max(1, len(forgetting_values))
        retention = max(0.0, 1.0 - forgetting / 0.9)
        performance = sum(final_scores) / len(final_scores)
        adaptation = sum(
            sum(curve) / len(curve) if curve else 0.0 for curve in adaptation_curves
        ) / len(adaptation_curves)
        peak_vram = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda"
            else 0
        )
        budget = cast(dict[str, Any], self.config["fitness_budget"])
        cost = LifetimeCost(
            parameter_count(model) / hard_cap,
            peak_vram / int(budget["vram_bytes"]),
            training_macs / int(budget["flops_reference"]),
            wall_seconds / float(budget["gpu_seconds_per_life"]),
        )
        first_growth = (
            float(growth_events[0]["step"]) / total_steps if growth_events else 1.0
        )
        phenotype = PhenotypeDescriptor(
            final_parameter_ratio=parameter_count(model) / hard_cap,
            growth_count=float(len(growth_events)),
            prune_count=float(sum(bool(event["accepted"]) for event in prune_events)),
            dormant_count=0.0,
            first_growth_step=first_growth,
            mean_replay_ratio=_mean(replay_ratios),
            mean_lr_multiplier=_mean(lr_multipliers),
            sample_weight_entropy=_mean(weight_entropies),
            forgetting=forgetting,
            adaptation_auc=adaptation,
            rollback_rate=rollbacks / max(1, len(growth_events) + len(prune_events)),
        )
        stability = StabilityRecord(
            non_finite_events=nonfinite_events,
            budget_violations=int(max(parameter_trajectory) > hard_cap),
            rollbacks=rollbacks,
            invalid_proposals=invalid_proposals,
            destructive_prunes=destructive_prunes,
        )
        result = LifetimeResult(
            organism.genome.genome_id,
            organism.organism_id,
            scenario.scenario_id,
            scenario.partition,
            performance,
            adaptation,
            retention,
            cost,
            stability,
            phenotype,
        )
        detail_key = f"{organism.genome.genome_id}:{scenario.scenario_id}"
        self.details[detail_key] = {
            "genome_id": organism.genome.genome_id,
            "genome_hash": organism.genome.genome_hash,
            "scenario_id": scenario.scenario_id,
            "partition": scenario.partition.value,
            "task_order": [task.task_id for task in tasks],
            "task_conditions": [task.condition for task in tasks],
            "task_bundle_hash": task_bundle_hash(tasks),
            "acquisition_matrix": acquisition_matrix,
            "adaptation_curves": adaptation_curves,
            "growth_events": growth_events,
            "prune_events": prune_events,
            "control_trace": control_trace,
            "parameter_trajectory": parameter_trajectory,
            "parameters_final": parameter_count(model),
            "parameters_peak": max(parameter_trajectory),
            "training_macs": training_macs,
            "parameter_steps": parameter_steps,
            "peak_vram_bytes": peak_vram,
            "wall_seconds": wall_seconds,
            "maximum_function_delta": max_function_delta,
            "result": {
                "performance": performance,
                "adaptation": adaptation,
                "retention": retention,
                "cost": asdict(cost),
                "stability": asdict(stability),
                "phenotype": asdict(phenotype),
            },
        }
        return result


def evaluate_model(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    device: torch.device,
    limit: int | None,
) -> dict[str, float]:
    if limit is not None:
        x, y = x[:limit], y[:limit]
    was_training = model.training
    model.eval()
    loss = 0.0
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(y), 2048):
            targets = y[start : start + 2048].to(device)
            logits = model(x[start : start + 2048].to(device))
            loss += float(nn.functional.cross_entropy(logits, targets, reduction="sum").item())
            correct += int((logits.argmax(1) == targets).sum().item())
    model.train(was_training)
    return {"loss": loss / max(1, len(y)), "accuracy": correct / max(1, len(y))}


def _compose_batch(
    x: Tensor,
    y: Tensor,
    organism: OrganismInstance,
    replay_ratio: float,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    replay = organism.lifetime.replay
    requested = min(
        len(replay.items),
        round(len(y) * replay_ratio / max(1e-6, 1.0 - replay_ratio)),
    )
    if requested:
        replay_x, replay_y = replay.sample(requested)
        x = torch.cat((x, replay_x))
        y = torch.cat((y, replay_y))
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def _group_observations(targets: Tensor, losses: Tensor) -> list[tuple[int, float, float]]:
    overall = float(losses.mean().item())
    counts = torch.bincount(targets, minlength=10).to(torch.float32)
    maximum = max(1.0, float(counts.max().item()))
    result: list[tuple[int, float, float]] = []
    for label in torch.unique(targets, sorted=True).tolist():
        mask = targets == int(label)
        gap = float(losses[mask].mean().item()) - overall
        under = 1.0 - float(counts[int(label)].item()) / maximum
        result.append((int(label), gap, under))
    return result


def _growth_score(
    genome: DecodedGenome,
    plateau: float,
    novelty: float,
    interference: float,
    underfit: float,
    overfit: float,
    budget: float,
) -> float:
    weights = genome.development.growth_weights
    value = (
        weights.plateau * plateau
        + weights.novelty * novelty
        + weights.interference * interference
        + weights.saturation * underfit
        - weights.overfit * overfit
        - weights.budget * budget
    )
    return max(0.0, min(1.0, value))


def _grow(
    model: DynamicMLP,
    optimizer: torch.optim.AdamW,
    genome: DecodedGenome,
    task: NeuralTask,
    step: int,
    hard_cap: int,
    tolerance: float,
    prior_growths: list[dict[str, Any]],
    device: torch.device,
) -> tuple[DynamicMLP, torch.optim.AdamW, dict[str, Any]] | None:
    probe = task.evaluate_x[:128].to(device)
    with torch.inference_mode():
        before = model(probe).detach().clone()
    widen_limit = genome.development.controller.widen_before_add_block
    previous_widens = sum(event["action"] == "WIDEN" for event in prior_growths)
    if len(model.blocks) == 0 and previous_widens < widen_limit:
        magnitude = genome.development.controller.default_widen_units
        candidate_params = parameter_count(model) + magnitude * (
            model.input_features + 1 + model.classes
        )
        if candidate_params > hard_cap:
            return None
        morphism = widen_linear(model, model.hidden_width + magnitude, f"p4-widen-{step}")
        action = "WIDEN"
    else:
        candidate_params = parameter_count(model) + 2 * (
            model.hidden_width * model.hidden_width + model.hidden_width
        )
        if candidate_params > hard_cap:
            return None
        morphism = add_zero_residual_block(model, f"p4-block-{step}")
        action = "ADD_BLOCK"
    candidate = cast(DynamicMLP, morphism.model)
    new_optimizer = transfer_adamw(
        optimizer,
        model,
        candidate,
        morphism.mapping,
        OptimizerPolicy.ZERO_NEW_MOMENTS,
        current_step=step,
    )
    with torch.inference_mode():
        after = candidate(probe)
    delta = float((before - after).abs().max().item())
    if delta > tolerance:
        raise RuntimeError(f"genetic growth changed function by {delta}")
    return candidate, new_optimizer, {
        "step": step,
        "action": action,
        "parameters_before": parameter_count(model),
        "parameters_after": parameter_count(candidate),
        "function_delta": delta,
    }


def _prune_blocks(
    model: DynamicMLP,
    optimizer: torch.optim.AdamW,
    genome: DecodedGenome,
    tasks: tuple[NeuralTask, ...],
    births: list[int],
    global_step: int,
    time_scale: float,
    maximum_damage: float,
    device: torch.device,
) -> tuple[
    DynamicMLP,
    torch.optim.AdamW,
    list[dict[str, Any]],
    list[int],
    int,
]:
    events: list[dict[str, Any]] = []
    rejected = 0
    minimum_age = _scaled_int(
        genome.development.homeostasis.minimum_maturity_age, time_scale, minimum=1
    )
    index = 0
    while index < len(model.blocks):
        if global_step - births[index] < minimum_age:
            index += 1
            continue
        baseline = _evaluate_tasks(model, tasks, device, 384)
        block = cast(ResidualMLPBlock, model.blocks[index])
        block.set_active(False)
        ablated = _evaluate_tasks(model, tasks, device, 384)
        damage = max(
            (left - right for left, right in zip(baseline, ablated, strict=True)),
            default=0.0,
        )
        low_importance = 1.0 - min(1.0, max(0.0, damage) / maximum_damage)
        weights = genome.development.prune_weights
        score = max(
            0.0,
            min(
                1.0,
                weights.unused * low_importance
                + weights.redundancy * low_importance
                + weights.budget * (parameter_count(model) / 1_500_000)
                - weights.importance * (1.0 - low_importance),
            ),
        )
        accepted = (
            score >= genome.development.controller.prune_threshold
            and damage <= maximum_damage
        )
        event = {
            "step": global_step,
            "block_index": index,
            "score": score,
            "maximum_damage": damage,
            "accepted": accepted,
        }
        if accepted:
            morphism = remove_dormant_residual_block(
                model, index, f"p4-prune-{global_step}-{index}"
            )
            candidate = cast(DynamicMLP, morphism.model)
            optimizer = transfer_adamw(
                optimizer,
                model,
                candidate,
                morphism.mapping,
                OptimizerPolicy.ZERO_NEW_MOMENTS,
                current_step=global_step,
            )
            model = candidate
            births.pop(index)
            event["parameters_after"] = parameter_count(model)
        else:
            block.set_active(True)
            rejected += int(score >= genome.development.controller.prune_threshold)
            index += 1
        events.append(event)
    return model, optimizer, events, births, rejected


def _evaluate_tasks(
    model: DynamicMLP,
    tasks: tuple[NeuralTask, ...],
    device: torch.device,
    limit: int | None,
) -> list[float]:
    return [
        evaluate_model(model, task.evaluate_x, task.evaluate_y, device, limit)["accuracy"]
        for task in tasks
    ]


def _maximum_forgetting(current: list[float], best: list[float]) -> float:
    return max(
        (max(0.0, best[index] - value) for index, value in enumerate(current) if index < len(best)),
        default=0.0,
    )


def _mean_forgetting(current: list[float], best: list[float]) -> float:
    values = [
        max(0.0, best[index] - value)
        for index, value in enumerate(current)
        if index < len(best)
    ]
    return _mean(values)


def _plateau(history: list[float], current: float) -> float:
    values = [*history[-2:], current]
    if len(values) < 3:
        return 0.0
    improvement = (values[0] - min(values)) / max(abs(values[0]), 1e-6)
    return 1.0 if improvement < 0.01 else 0.0


def _weight_entropy(weights: Tensor) -> float:
    if len(weights) <= 1:
        return 0.0
    probabilities = weights / weights.sum()
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
    return float(entropy.item() / math.log(len(weights)))


def _forward_macs(model: DynamicMLP) -> int:
    value = model.input_features * model.hidden_width + model.hidden_width * model.classes
    value += len(model.blocks) * 2 * model.hidden_width * model.hidden_width
    return value


def _move_optimizer(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, Tensor):
                state[key] = value.to(device)


def _scaled_int(value: int, scale: float, *, minimum: int) -> int:
    return max(minimum, round(value * scale))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
