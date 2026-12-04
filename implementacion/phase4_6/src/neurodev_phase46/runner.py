"""Vida supervisada gobernada por una política estructural aprendible y segura."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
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
from neurodev_phase4.evaluation.fitness import (
    LifetimeCost,
    LifetimeResult,
    PhenotypeDescriptor,
    StabilityRecord,
)
from neurodev_phase4.evaluation.neural_data import NeuralTask, TensorBatchStream, task_bundle_hash
from neurodev_phase4.evaluation.neural_lifetime import (
    _compose_batch,
    _evaluate_tasks,
    _forward_macs,
    _group_observations,
    _maximum_forgetting,
    _mean_forgetting,
    _move_optimizer,
    _plateau,
    _weight_entropy,
    evaluate_model,
)
from neurodev_phase4.evaluation.scenario_bundle import Scenario
from neurodev_phase4.genome.birth import OrganismInstance
from torch import nn

from neurodev_phase46.controller import (
    FEATURE_NAMES,
    RewardRecord,
    StructuralAction,
    StructuralPolicy,
)
from neurodev_phase46.data import TaskData


@dataclass(frozen=True, slots=True)
class MetricState:
    current_accuracy: float
    current_opportunity: float
    seen_mean: float
    retention: float
    parameters: int


@dataclass(frozen=True, slots=True)
class ActionOutcome:
    action: StructuralAction
    committed: bool
    invalid: bool
    parameter_delta: int
    damage: float
    function_delta: float
    reason: str


@dataclass(slots=True)
class PendingDecision:
    context: tuple[float, ...]
    action: StructuralAction
    before: MetricState
    outcome: ActionOutcome
    propensity: float


class PolicyLifetimeRunner:
    def __init__(
        self,
        data: TaskData,
        config: dict[str, Any],
        device: torch.device,
        policy: StructuralPolicy,
        *,
        family: str,
        classes: int,
        initial_block_birth_steps: tuple[int, ...] = (),
    ) -> None:
        self.data = data
        self.config = config
        self.device = device
        self.policy = policy
        self.family = family
        self.classes = classes
        self.initial_block_birth_steps = initial_block_birth_steps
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
        reward_config = cast(dict[str, Any], self.config["reward"])
        hard_cap = int(structure["hard_parameter_cap"])
        steps_per_task = int(training["steps_per_task"])
        diagnostic_interval = int(training["diagnostic_interval"])
        total_steps = steps_per_task * len(tasks)
        base_lr = float(training["learning_rate"])

        matrix: list[list[float]] = []
        adaptation_curves: list[list[float]] = []
        best_scores: list[float] = []
        action_events: list[dict[str, Any]] = []
        reward_events: list[dict[str, Any]] = []
        parameter_trajectory = [parameter_count(model)]
        block_birth_steps = list(self.initial_block_birth_steps)
        if len(block_birth_steps) != len(model.blocks):
            raise ValueError("initial block ages do not match the injected architecture")
        replay_ratios: list[float] = []
        lr_multipliers: list[float] = []
        weight_entropies: list[float] = []
        loss_history: list[float] = []
        global_step = 0
        last_structure = -10**9
        pending: PendingDecision | None = None
        previous_state: MetricState | None = None
        invalid_proposals = 0
        rollbacks = 0
        destructive_prunes = 0
        maximum_function_delta = 0.0
        parameter_steps = 0
        training_macs = 0

        for task_index, task in enumerate(tasks):
            stream = TensorBatchStream(
                task.train_x,
                task.train_y,
                int(training["batch_size"]),
                scenario.streams.data + 1009 * (task_index + 1),
            )
            task_curve: list[float] = []
            pending = None
            previous_state = None
            task_loss_history: list[float] = []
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
                    current_x, current_y, organism, controls.replay_ratio, self.device
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(observations)
                losses = nn.functional.cross_entropy(logits, targets, reduction="none")
                weights = normalized_sample_weights(targets, controls.group_weights)
                loss = (losses * weights).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite Phase 4.6 loss")
                loss.backward()  # type: ignore[no-untyped-call]
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(training["gradient_clip_norm"])
                )
                if not torch.isfinite(norm):
                    raise FloatingPointError("non-finite Phase 4.6 gradient")
                for group in optimizer.param_groups:
                    group["lr"] = base_lr * controls.lr_multiplier
                optimizer.step()
                training_macs += 3 * _forward_macs(model) * len(targets)
                parameter_steps += parameter_count(model)
                replay_ratios.append(controls.replay_ratio)
                lr_multipliers.append(controls.lr_multiplier)
                weight_entropies.append(_weight_entropy(weights))

                if task_step % diagnostic_interval != 0:
                    continue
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
                retention = max(0.0, 1.0 - interference / 0.9)
                chance = 1.0 / self.classes
                state = MetricState(
                    evaluation["accuracy"],
                    _opportunity(evaluation["accuracy"], chance),
                    _mean(seen),
                    retention,
                    parameter_count(model),
                )
                if pending is not None:
                    reward = _delayed_reward(pending, state, hard_cap, reward_config)
                    self.policy.observe(pending.context, pending.action, reward)
                    reward_events.append(
                        {
                            "step": global_step,
                            "action": pending.action.value,
                            "reward": reward.total,
                            "reward_terms": reward.to_dict(),
                            "propensity": pending.propensity,
                            "context": list(pending.context),
                            "outcome": _outcome_dict(pending.outcome),
                        }
                    )
                plateau = _plateau(task_loss_history, evaluation["loss"])
                novelty = max(0.0, 1.0 - task_step / steps_per_task)
                instability = min(1.0, float(norm.item()) / 10.0)
                groups = _group_observations(targets, losses.detach())
                profile = organism.decoded.learning
                regulator_observation = RegulatorObservation(
                    train_loss=float(loss.item()),
                    validation_loss=evaluation["loss"],
                    plateau=plateau,
                    gradient_instability=instability,
                    forgetting=min(1.0, forgetting * profile.forgetting_gate),
                    interference=min(1.0, interference * profile.identity_pull),
                    novelty=min(1.0, novelty * profile.novelty_gate),
                    recent_mutation=float(global_step - last_structure < diagnostic_interval),
                    group_loss_gaps=tuple(
                        (label, gap * (1.0 + profile.uncertainty_response))
                        for label, gap, _ in groups
                    ),
                    group_underrepresentation=tuple(
                        (label, under * (1.0 + profile.frequency_response))
                        for label, _, under in groups
                    ),
                )
                organism.lifetime.regulator.update(regulator_observation)
                task_loss_history.append(evaluation["loss"])
                loss_history.append(evaluation["loss"])

                # A decision at the terminal checkpoint would receive a reward with
                # zero training horizon.  Observe the previous decision, but do not
                # create a new one that cannot be evaluated fairly.
                if task_step == steps_per_task:
                    pending = None
                    previous_state = state
                    continue

                redundancy = _redundancy_proxy(
                    model,
                    tasks[: task_index + 1],
                    block_birth_steps,
                    global_step,
                    int(structure["minimum_prune_age"]),
                    self.device,
                    int(training["probe_size"]),
                    float(structure["maximum_prune_damage"]),
                )
                acquisition_slope = (
                    state.current_accuracy - previous_state.current_accuracy
                    if previous_state is not None
                    else 0.0
                )
                retention_slope = (
                    state.retention - previous_state.retention
                    if previous_state is not None
                    else 0.0
                )
                features = _features(
                    plateau=plateau,
                    forgetting=forgetting,
                    interference=interference,
                    novelty=novelty,
                    age_fraction=global_step / total_steps,
                    parameter_pressure=parameter_count(model) / hard_cap,
                    compute_pressure=(parameter_steps / max(1, global_step)) / hard_cap,
                    redundancy=redundancy,
                    recent_growth=float(global_step - last_structure <= diagnostic_interval),
                    acquisition_slope=acquisition_slope,
                    retention_slope=retention_slope,
                )
                structural_events = [
                    event
                    for event in action_events
                    if event["action"] != StructuralAction.NOOP.value
                    and bool(event["outcome"]["committed"])
                ]
                valid = _valid_actions(
                    model,
                    block_birth_steps,
                    global_step,
                    last_structure,
                    len(structural_events),
                    sum(
                        event["action"] == StructuralAction.WIDEN.value
                        for event in structural_events
                    ),
                    structure,
                )
                action = self.policy.select(features, valid)
                propensity = _policy_propensity(self.policy)
                model, optimizer, block_birth_steps, outcome = _execute_action(
                    action,
                    model,
                    optimizer,
                    task,
                    tasks[: task_index + 1],
                    block_birth_steps,
                    global_step,
                    structure,
                    self.device,
                    int(training["probe_size"]),
                )
                organism.model = model
                organism.optimizer = optimizer
                if outcome.committed and action is not StructuralAction.NOOP:
                    last_structure = global_step
                    parameter_trajectory.append(parameter_count(model))
                invalid_proposals += int(outcome.invalid)
                rollbacks += int(outcome.invalid)
                destructive_prunes += int(
                    action is StructuralAction.PRUNE
                    and not outcome.committed
                    and outcome.damage > float(structure["maximum_prune_damage"])
                )
                maximum_function_delta = max(maximum_function_delta, outcome.function_delta)
                action_events.append(
                    {
                        "step": global_step,
                        "task": task.task_id,
                        "action": action.value,
                        "valid_actions": [item.value for item in valid],
                        "context": dict(zip(FEATURE_NAMES, features, strict=True)),
                        "outcome": _outcome_dict(outcome),
                        "propensity": propensity,
                        "parameters_after": parameter_count(model),
                    }
                )
                pending = PendingDecision(features, action, state, outcome, propensity)
                previous_state = state

            full_scores = _evaluate_tasks(model, tasks[: task_index + 1], self.device, None)
            final_state = MetricState(
                full_scores[-1],
                _opportunity(full_scores[-1], 1.0 / self.classes),
                _mean(full_scores),
                max(0.0, 1.0 - _mean_forgetting(full_scores, best_scores) / 0.9),
                parameter_count(model),
            )
            if pending is not None:
                reward = _delayed_reward(pending, final_state, hard_cap, reward_config)
                self.policy.observe(pending.context, pending.action, reward)
                reward_events.append(
                    {
                        "step": global_step,
                        "action": pending.action.value,
                        "reward": reward.total,
                        "reward_terms": reward.to_dict(),
                        "propensity": pending.propensity,
                        "context": list(pending.context),
                        "terminal_task": True,
                        "outcome": _outcome_dict(pending.outcome),
                    }
                )
            matrix.append(full_scores)
            best_scores = [
                max(best_scores[index] if index < len(best_scores) else 0.0, score)
                for index, score in enumerate(full_scores)
            ]
            adaptation_curves.append(task_curve)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        wall_seconds = time.perf_counter() - started
        final_scores = matrix[-1]
        diagonal = [matrix[index][index] for index in range(len(tasks))]
        forgetting_values = [
            max(0.0, diagonal[index] - final_scores[index])
            for index in range(len(tasks) - 1)
        ]
        forgetting = _mean(forgetting_values)
        retention = max(0.0, 1.0 - forgetting / 0.9)
        performance = _mean(final_scores)
        adaptation = _mean([_mean(curve) for curve in adaptation_curves])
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
        structural_events = [
            event
            for event in action_events
            if event["action"] != StructuralAction.NOOP.value
            and bool(event["outcome"]["committed"])
        ]
        prune_count = sum(
            event["action"] == StructuralAction.PRUNE.value for event in structural_events
        )
        first_growth = (
            float(structural_events[0]["step"]) / total_steps if structural_events else 1.0
        )
        phenotype = PhenotypeDescriptor(
            parameter_count(model) / hard_cap,
            float(
                sum(
                    event["action"] != StructuralAction.PRUNE.value
                    for event in structural_events
                )
            ),
            float(prune_count),
            0.0,
            first_growth,
            _mean(replay_ratios),
            _mean(lr_multipliers),
            _mean(weight_entropies),
            forgetting,
            adaptation,
            rollbacks / max(1, len(action_events)),
        )
        stability = StabilityRecord(
            non_finite_events=0,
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
        key = f"{organism.genome.genome_id}:{scenario.scenario_id}"
        self.details[key] = {
            "family": self.family,
            "task_order": [task.task_id for task in tasks],
            "task_bundle_hash": task_bundle_hash(tasks),
            "acquisition_matrix": matrix,
            "adaptation_curves": adaptation_curves,
            "action_events": action_events,
            "reward_events": reward_events,
            "parameters_initial": parameter_trajectory[0],
            "parameters_final": parameter_count(model),
            "parameters_peak": max(parameter_trajectory),
            "parameter_trajectory": parameter_trajectory,
            "parameter_steps": parameter_steps,
            "training_macs": training_macs,
            "peak_vram_bytes": peak_vram,
            "wall_seconds": wall_seconds,
            "maximum_committed_function_delta": maximum_function_delta,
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


def _features(**values: float) -> tuple[float, ...]:
    if set(values) != set(FEATURE_NAMES):
        raise ValueError("controller feature contract changed")
    return tuple(float(values[name]) for name in FEATURE_NAMES)


def _valid_actions(
    model: DynamicMLP,
    births: list[int],
    step: int,
    last_structure: int,
    structural_decisions: int,
    widen_count: int,
    structure: dict[str, Any],
) -> tuple[StructuralAction, ...]:
    actions = [StructuralAction.NOOP]
    if structural_decisions >= int(structure["maximum_actions_per_life"]):
        return tuple(actions)
    if step - last_structure < int(structure["structural_cooldown"]):
        return tuple(actions)
    hard_cap = int(structure["hard_parameter_cap"])
    widen = int(structure["widen_units"])
    if not model.blocks:
        added = widen * (model.input_features + 1 + model.classes)
        if parameter_count(model) + added <= hard_cap:
            actions.append(StructuralAction.WIDEN)
    block_added = 2 * (model.hidden_width * model.hidden_width + model.hidden_width)
    if (
        widen_count >= int(structure["widen_before_add_block"])
        and parameter_count(model) + block_added <= hard_cap
    ):
        actions.append(StructuralAction.ADD_BLOCK)
    maturity = int(structure["minimum_prune_age"])
    if any(step - birth >= maturity for birth in births):
        actions.append(StructuralAction.PRUNE)
    return tuple(actions)


def _execute_action(
    action: StructuralAction,
    model: DynamicMLP,
    optimizer: torch.optim.AdamW,
    task: NeuralTask,
    seen_tasks: tuple[NeuralTask, ...],
    births: list[int],
    step: int,
    structure: dict[str, Any],
    device: torch.device,
    probe_size: int,
) -> tuple[DynamicMLP, torch.optim.AdamW, list[int], ActionOutcome]:
    before_parameters = parameter_count(model)
    if action is StructuralAction.NOOP:
        return model, optimizer, births, ActionOutcome(action, True, False, 0, 0.0, 0.0, "NOOP")
    if action is StructuralAction.PRUNE:
        return _execute_prune(
            model, optimizer, seen_tasks, births, step, structure, device, probe_size
        )
    probe = task.evaluate_x[:128].to(device)
    with torch.inference_mode():
        before = model(probe).detach().clone()
    try:
        if action is StructuralAction.WIDEN:
            morphism = widen_linear(
                model,
                model.hidden_width + int(structure["widen_units"]),
                f"p46-widen-{step}",
            )
        else:
            morphism = add_zero_residual_block(model, f"p46-block-{step}")
        candidate = cast(DynamicMLP, morphism.model)
        if parameter_count(candidate) > int(structure["hard_parameter_cap"]):
            return model, optimizer, births, ActionOutcome(
                action, False, True, 0, 0.0, 0.0, "HARD_PARAMETER_CAP"
            )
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
        if delta > float(structure["function_tolerance"]):
            return model, optimizer, births, ActionOutcome(
                action,
                False,
                True,
                0,
                0.0,
                delta,
                "FUNCTION_TOLERANCE_EXCEEDED",
            )
        updated_births = [*births, step] if action is StructuralAction.ADD_BLOCK else births
        return candidate, new_optimizer, updated_births, ActionOutcome(
            action,
            True,
            False,
            parameter_count(candidate) - before_parameters,
            0.0,
            delta,
            "COMMITTED",
        )
    except (RuntimeError, ValueError) as error:
        return model, optimizer, births, ActionOutcome(
            action, False, True, 0, 0.0, 0.0, f"INVALID:{type(error).__name__}:{error}"
        )


def _execute_prune(
    model: DynamicMLP,
    optimizer: torch.optim.AdamW,
    tasks: tuple[NeuralTask, ...],
    births: list[int],
    step: int,
    structure: dict[str, Any],
    device: torch.device,
    probe_size: int,
) -> tuple[DynamicMLP, torch.optim.AdamW, list[int], ActionOutcome]:
    maturity = int(structure["minimum_prune_age"])
    candidates = [index for index, birth in enumerate(births) if step - birth >= maturity]
    if not candidates:
        return model, optimizer, births, ActionOutcome(
            StructuralAction.PRUNE, False, True, 0, 0.0, 0.0, "NO_MATURE_BLOCK"
        )
    baseline = _evaluate_tasks(model, tasks, device, probe_size)
    damages: list[tuple[float, int]] = []
    for index in candidates:
        block = cast(ResidualMLPBlock, model.blocks[index])
        was_active = block.active
        block.set_active(False)
        ablated = _evaluate_tasks(model, tasks, device, probe_size)
        block.set_active(was_active)
        damage = max(
            (left - right for left, right in zip(baseline, ablated, strict=True)),
            default=0.0,
        )
        damages.append((max(0.0, damage), index))
    damage, index = min(damages)
    if damage > float(structure["maximum_prune_damage"]):
        return model, optimizer, births, ActionOutcome(
            StructuralAction.PRUNE, False, False, 0, damage, 0.0, "DAMAGE_VETO"
        )
    before_parameters = parameter_count(model)
    block = cast(ResidualMLPBlock, model.blocks[index])
    block.set_active(False)
    morphism = remove_dormant_residual_block(model, index, f"p46-prune-{step}-{index}")
    candidate = cast(DynamicMLP, morphism.model)
    new_optimizer = transfer_adamw(
        optimizer,
        model,
        candidate,
        morphism.mapping,
        OptimizerPolicy.ZERO_NEW_MOMENTS,
        current_step=step,
    )
    new_births = [birth for position, birth in enumerate(births) if position != index]
    return candidate, new_optimizer, new_births, ActionOutcome(
        StructuralAction.PRUNE,
        True,
        False,
        parameter_count(candidate) - before_parameters,
        damage,
        0.0,
        "COMMITTED",
    )


def _redundancy_proxy(
    model: DynamicMLP,
    tasks: tuple[NeuralTask, ...],
    births: list[int],
    step: int,
    maturity: int,
    device: torch.device,
    probe_size: int,
    maximum_damage: float,
) -> float:
    candidates = [index for index, birth in enumerate(births) if step - birth >= maturity]
    if not candidates:
        return 0.0
    baseline = _evaluate_tasks(model, tasks, device, probe_size)
    minimum_damage = math.inf
    for index in candidates:
        block = cast(ResidualMLPBlock, model.blocks[index])
        was_active = block.active
        block.set_active(False)
        ablated = _evaluate_tasks(model, tasks, device, probe_size)
        block.set_active(was_active)
        damage = max(
            (left - right for left, right in zip(baseline, ablated, strict=True)),
            default=0.0,
        )
        minimum_damage = min(minimum_damage, max(0.0, damage))
    return max(0.0, 1.0 - minimum_damage / max(1e-12, maximum_damage))


def _delayed_reward(
    pending: PendingDecision,
    after: MetricState,
    hard_cap: int,
    config: dict[str, Any],
) -> RewardRecord:
    opportunity = after.current_opportunity - pending.before.current_opportunity
    adaptation = after.seen_mean - pending.before.seen_mean
    retention = after.retention - pending.before.retention
    positive_parameters = max(0, pending.outcome.parameter_delta) / hard_cap
    retention_damage = max(
        0.0,
        pending.before.retention
        - after.retention
        - float(config["retention_damage_margin"]),
    )
    damage = (
        max(0.0, pending.outcome.damage)
        + retention_damage
        + float(config["invalid_penalty"]) * int(pending.outcome.invalid)
    )
    return RewardRecord(
        opportunity_delta=float(config["opportunity_weight"]) * opportunity,
        retention_delta=retention,
        adaptation_delta=adaptation,
        cost_penalty=positive_parameters,
        damage_penalty=damage,
        retention_weight=float(config["retention_weight"]),
        adaptation_weight=float(config["adaptation_weight"]),
        cost_weight=float(config["cost_weight"]),
        damage_weight=float(config["damage_weight"]),
    )


def _opportunity(score: float, chance: float) -> float:
    return (score - chance) / max(1e-12, 1.0 - chance)


def _policy_propensity(policy: StructuralPolicy) -> float:
    raw = getattr(policy, "last_propensity", 1.0)
    if raw is None:
        return 1.0
    result = float(raw)
    if not 0.0 < result <= 1.0:
        raise ValueError("policy propensity must be in (0, 1]")
    return result


def _outcome_dict(outcome: ActionOutcome) -> dict[str, Any]:
    payload = asdict(outcome)
    payload["action"] = outcome.action.value
    return payload


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
