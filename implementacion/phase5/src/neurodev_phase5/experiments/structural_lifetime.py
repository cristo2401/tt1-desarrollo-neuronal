"""Lifetime aprendido para la evidencia central historia→anatomía de Phase 5."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn

from neurodev_phase5.experiments.learned_suite import (
    LearnedStructuralNeedSuite,
    NeedVariant,
    SuitePartition,
)
from neurodev_phase5.experiments.modular_model import (
    EXPERIMENTAL_KINDS,
    CandidateProbe,
    HeterogeneousSequenceOrganism,
)
from neurodev_phase5.genome.decoder import ModulePredisposition, decode_genome_v2
from neurodev_phase5.genome.representation import GenomeV2
from neurodev_phase5.graph.typed_dag import TypedDAG
from neurodev_phase5.metrics.morphology import AnatomySnapshot, snapshot_from_graph
from neurodev_phase5.modules.primitives import ModuleKind
from neurodev_phase5.modules.registry import sequence_module_spec
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed


@dataclass(frozen=True, slots=True)
class StructuralTrainingConfig:
    sequence_length: int = 24
    input_dimension: int = 16
    model_dimension: int = 32
    classes: int = 2
    maximum_branches: int = 4
    trial_steps: int = 48
    task_steps: int = 96
    batch_size: int = 192
    evaluation_size: int = 1536
    learning_rate: float = 8e-4
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 5.0
    balance_weight: float = 0.08
    entropy_weight: float = 0.015
    cost_weight: float = 0.025
    minimum_trial_accuracy: float = 0.53
    parameter_cap: int = 1_500_000
    autocast_bfloat16: bool = True


@dataclass(frozen=True, slots=True)
class TrialResult:
    kind: str
    final_accuracy: float
    adaptation_auc: float
    utility: float
    selection_score: float
    parameters: int
    finite: bool
    state: dict[str, Tensor]

    def summary(self) -> dict[str, float | int | str | bool]:
        return {
            "kind": self.kind,
            "final_accuracy": self.final_accuracy,
            "adaptation_auc": self.adaptation_auc,
            "utility": self.utility,
            "selection_score": self.selection_score,
            "parameters": self.parameters,
            "finite": self.finite,
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _autocast(device: torch.device, enabled: bool) -> torch.autocast:
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=enabled and device.type == "cuda",
    )


def _accuracy(logits: Tensor, targets: Tensor) -> float:
    return float((logits.argmax(dim=-1) == targets).float().mean().item())


def _module_bias(kind: ModuleKind, profile: ModulePredisposition) -> float:
    raw = {
        ModuleKind.CONV1D: profile.local_processing,
        ModuleKind.GRU_LITE: profile.temporal_memory,
        ModuleKind.ATTENTION_LITE: profile.long_range_relation,
        ModuleKind.RESIDUAL: profile.residual_reuse,
    }[kind]
    return 0.018 * raw


def evaluate_probe(
    probe: CandidateProbe,
    suite: LearnedStructuralNeedSuite,
    variant: NeedVariant,
    partition: SuitePartition,
    config: StructuralTrainingConfig,
    device: torch.device,
    *,
    step: int,
) -> float:
    probe.eval()
    batch = suite.sample(
        variant,
        config.evaluation_size,
        partition=partition,
        step=step,
        device=device,
    )
    with torch.inference_mode(), _autocast(device, config.autocast_bfloat16):
        logits = probe(batch.observations)
    return _accuracy(logits.float(), batch.targets)


def run_candidate_trial(
    organism: HeterogeneousSequenceOrganism,
    kind: ModuleKind,
    suite: LearnedStructuralNeedSuite,
    variant: NeedVariant,
    genome: GenomeV2,
    config: StructuralTrainingConfig,
    device: torch.device,
    *,
    seed: int,
    partition: SuitePartition,
) -> TrialResult:
    seed_everything(seed)
    frozen_stem = copy.deepcopy(organism.stem).to(device)
    probe = CandidateProbe(
        frozen_stem,
        kind,
        config.model_dimension,
        config.classes,
    ).to(device)
    trainable = [parameter for parameter in probe.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    checkpoints = {0, config.trial_steps // 3, 2 * config.trial_steps // 3, config.trial_steps - 1}
    curve: list[float] = []
    finite = True
    for step in range(config.trial_steps):
        probe.train()
        batch = suite.sample(
            variant,
            config.batch_size,
            partition=partition,
            step=step,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, config.autocast_bfloat16):
            logits = probe(batch.observations)
            loss = nn.functional.cross_entropy(logits, batch.targets)
        if not bool(torch.isfinite(loss)):
            finite = False
            break
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(trainable, config.gradient_clip_norm)
        optimizer.step()
        if step in checkpoints:
            curve.append(
                evaluate_probe(
                    probe,
                    suite,
                    variant,
                    partition,
                    config,
                    device,
                    step=100_000 + step,
                )
            )
    final_accuracy = curve[-1] if curve else 0.0
    adaptation_auc = sum(curve) / len(curve) if curve else 0.0
    parameters = sum(parameter.numel() for parameter in probe.expert.parameters())
    cost = parameters / max(1, config.parameter_cap)
    utility = 0.55 * final_accuracy + 0.45 * adaptation_auc - config.cost_weight * cost
    profile = decode_genome_v2(genome).module
    selection_score = utility + _module_bias(kind, profile) - profile.cost_aversion * cost * 0.01
    state = {key: value.detach().cpu().clone() for key, value in probe.expert.state_dict().items()}
    return TrialResult(
        kind.value,
        final_accuracy,
        adaptation_auc,
        utility,
        selection_score,
        parameters,
        finite,
        state,
    )


def evaluate_organism(
    organism: HeterogeneousSequenceOrganism,
    suite: LearnedStructuralNeedSuite,
    variant: NeedVariant,
    partition: SuitePartition,
    config: StructuralTrainingConfig,
    device: torch.device,
    *,
    mode: str,
    step: int,
    forced_index: int | None = None,
    disabled_indices: tuple[int, ...] = (),
    random_index: int | None = None,
) -> tuple[float, dict[str, Any]]:
    organism.eval()
    batch = suite.sample(
        variant,
        config.evaluation_size,
        partition=partition,
        step=step,
        device=device,
    )
    with torch.inference_mode(), _autocast(device, config.autocast_bfloat16):
        logits, decision = organism(
            batch.observations,
            mode=mode,
            forced_index=forced_index,
            disabled_indices=disabled_indices,
            random_index=random_index,
        )
    detail: dict[str, Any] = {
        "selected_indices": decision.selected_indices,
        "probabilities": [float(value) for value in decision.probabilities.float().cpu()],
        "active_parameters": decision.active_parameters,
        "total_expert_parameters": decision.total_parameters,
        "active_flops": decision.active_flops,
        "all_flops": decision.all_flops,
    }
    return _accuracy(logits.float(), batch.targets), detail


def train_organism_task(
    organism: HeterogeneousSequenceOrganism,
    suite: LearnedStructuralNeedSuite,
    seen: tuple[NeedVariant, ...],
    partition: SuitePartition,
    config: StructuralTrainingConfig,
    device: torch.device,
    *,
    seed_offset: int,
    new_expert_index: int | None,
) -> tuple[float, ...]:
    optimizer = torch.optim.AdamW(
        organism.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    checkpoints = {0, config.task_steps // 3, 2 * config.task_steps // 3, config.task_steps - 1}
    adaptation_curve: list[float] = []
    current = seen[-1]
    for step in range(config.task_steps):
        if new_expert_index is not None and step == 4:
            organism.expose_new_expert(new_expert_index)
        organism.train()
        optimizer.zero_grad(set_to_none=True)
        task_losses: list[Tensor] = []
        probabilities: list[Tensor] = []
        micro_batch = max(16, config.batch_size // len(seen))
        for task_index, variant in enumerate(seen):
            batch = suite.sample(
                variant,
                micro_batch,
                partition=partition,
                step=seed_offset + step * 17 + task_index,
                device=device,
            )
            with _autocast(device, config.autocast_bfloat16):
                logits, decision = organism(batch.observations, mode="soft")
                task_losses.append(nn.functional.cross_entropy(logits, batch.targets))
                probabilities.append(decision.probabilities)
        with _autocast(device, config.autocast_bfloat16):
            task_loss = torch.stack(task_losses).mean()
            probability_matrix = torch.stack(probabilities)
            mean_probability = probability_matrix.mean(dim=0)
            target = torch.full_like(mean_probability, 1.0 / len(mean_probability))
            balance = (mean_probability - target).square().sum()
            entropy = -(
                probability_matrix * probability_matrix.clamp_min(1e-8).log()
            ).sum(dim=1).mean()
            loss = task_loss + config.balance_weight * balance + config.entropy_weight * entropy
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite structural lifetime loss")
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(organism.parameters(), config.gradient_clip_norm)
        optimizer.step()
        if step in checkpoints:
            accuracy, _ = evaluate_organism(
                organism,
                suite,
                current,
                partition,
                config,
                device,
                mode="soft",
                step=300_000 + seed_offset + step,
            )
            adaptation_curve.append(accuracy)
    return tuple(adaptation_curve)


def anatomy_snapshot(
    organism: HeterogeneousSequenceOrganism,
    anatomy_id: str,
    active_indices: tuple[int, ...],
) -> AnatomySnapshot:
    graph = TypedDAG()
    module_ids: list[str] = []
    for index, kind in enumerate(organism.kinds):
        module_id = f"branch-{index:02d}-{kind.value.lower()}"
        graph.add_node(sequence_module_spec(module_id, kind, dimension=organism.model_dimension))
        module_ids.append(module_id)
    active_ids = tuple(module_ids[index] for index in active_indices)
    return snapshot_from_graph(
        graph,
        anatomy_id,
        route_groups=(("route-group-00", tuple(module_ids)),),
        active_module_ids=active_ids,
    )


def run_structural_lifetime(
    history_name: str,
    genome: GenomeV2,
    config: StructuralTrainingConfig,
    device: torch.device,
    *,
    seed: int,
    development_partition: SuitePartition = SuitePartition.META,
    evaluation_partition: SuitePartition = SuitePartition.TEST,
    variant_offset: int = 100,
) -> dict[str, Any]:
    seed_everything(seed)
    suite = LearnedStructuralNeedSuite(
        seed=seed + 71,
        sequence_length=config.sequence_length,
        dimension=config.input_dimension,
    )
    history = suite.history(history_name, variant_offset=variant_offset)
    route_temperature = decode_genome_v2(genome).routing.temperature
    organism = HeterogeneousSequenceOrganism(
        config.input_dimension,
        config.model_dimension,
        config.classes,
        route_temperature=route_temperature,
        maximum_branches=config.maximum_branches,
    ).to(device)
    trials: list[dict[str, Any]] = []
    selected_kinds: list[str] = [ModuleKind.MLP.value]
    insertion_shocks: list[float] = []
    accuracy_matrix: list[list[float]] = []
    adaptation_curves: list[tuple[float, ...]] = []

    for task_index, variant in enumerate(history):
        new_index: int | None = None
        if len(organism.experts) < config.maximum_branches:
            candidate_results = [
                run_candidate_trial(
                    organism,
                    kind,
                    suite,
                    variant,
                    genome,
                    config,
                    device,
                    seed=seed * 1000 + task_index * 31 + kind_index,
                    partition=development_partition,
                )
                for kind_index, kind in enumerate(EXPERIMENTAL_KINDS)
            ]
            best = max(candidate_results, key=lambda item: item.selection_score)
            accepted = best.finite and best.final_accuracy >= config.minimum_trial_accuracy
            trial_event: dict[str, Any] = {
                "task_index": task_index,
                "task": variant.task_id_for_analysis_only,
                "candidates": [item.summary() for item in candidate_results],
                "accepted": accepted,
                "selected": best.kind if accepted else None,
            }
            trials.append(trial_event)
            if accepted:
                probe = suite.sample(
                    variant,
                    32,
                    partition=development_partition,
                    step=900_000 + task_index,
                    device=device,
                )
                organism.eval()
                with torch.inference_mode():
                    before, _ = organism(probe.observations, mode="hard")
                best_kind = ModuleKind(best.kind)
                new_index = organism.add_expert(best_kind, best.state)
                with torch.inference_mode():
                    after, _ = organism(probe.observations, mode="hard")
                insertion_shocks.append(float((before - after).abs().max().item()))
                selected_kinds.append(best.kind)
        curve = train_organism_task(
            organism,
            suite,
            history[: task_index + 1],
            development_partition,
            config,
            device,
            seed_offset=seed * 10_000 + task_index * 1_000,
            new_expert_index=new_index,
        )
        adaptation_curves.append(curve)
        row: list[float] = []
        for evaluate_index, evaluate_variant in enumerate(history):
            accuracy, _ = evaluate_organism(
                organism,
                suite,
                evaluate_variant,
                evaluation_partition,
                config,
                device,
                mode="hard",
                step=700_000 + task_index * 100 + evaluate_index,
            )
            row.append(accuracy)
        accuracy_matrix.append(row)

    routing: dict[str, dict[str, Any]] = {}
    causal: dict[str, dict[str, float]] = {
        f"branch-{index:02d}-{kind.value.lower()}": {}
        for index, kind in enumerate(organism.kinds)
    }
    active_indices: set[int] = set()
    for task_index, variant in enumerate(history):
        modes: dict[str, float] = {}
        details: dict[str, Any] = {}
        for mode in ("all_active", "soft", "hard"):
            quality, detail = evaluate_organism(
                organism,
                suite,
                variant,
                evaluation_partition,
                config,
                device,
                mode=mode,
                step=800_000 + task_index,
            )
            modes[mode] = quality
            details[mode] = detail
        forced = []
        for branch_index in range(len(organism.experts)):
            quality, _ = evaluate_organism(
                organism,
                suite,
                variant,
                evaluation_partition,
                config,
                device,
                mode="hard",
                forced_index=branch_index,
                step=810_000 + task_index,
            )
            forced.append(quality)
            disabled, _ = evaluate_organism(
                organism,
                suite,
                variant,
                evaluation_partition,
                config,
                device,
                mode="hard",
                disabled_indices=(branch_index,),
                step=810_000 + task_index,
            )
            module_id = f"branch-{branch_index:02d}-{organism.kinds[branch_index].value.lower()}"
            causal[module_id][variant.task_id_for_analysis_only] = modes["hard"] - disabled
        selected = cast(tuple[int, ...], details["hard"]["selected_indices"])
        active_indices.update(selected)
        modes["random_route"] = sum(forced) / len(forced)
        modes["task_oracle"] = max(forced)
        routing[variant.task_id_for_analysis_only] = {
            "accuracy": modes,
            "hard_detail": details["hard"],
            "forced_branch_accuracy": forced,
        }

    snapshot = anatomy_snapshot(
        organism,
        f"{history_name}-seed-{seed}",
        tuple(sorted(active_indices)),
    )
    final_row = accuracy_matrix[-1]
    forgetting = sum(
        max(accuracy_matrix[stage][task] for stage in range(task, len(history)))
        - final_row[task]
        for task in range(len(history) - 1)
    ) / (len(history) - 1)
    backward = sum(
        final_row[task] - accuracy_matrix[task][task]
        for task in range(len(history) - 1)
    ) / (len(history) - 1)
    payload: dict[str, Any] = {
        "schema_version": "5.0.0",
        "record_key": f"P5-STRUCT:{history_name}:{genome.genome_id}:{seed}",
        "history": history_name,
        "seed": seed,
        "genome_id": genome.genome_id,
        "genome_hash": genome.genome_hash,
        "development_partition": development_partition.value,
        "evaluation_partition": evaluation_partition.value,
        "task_id_given_to_router": False,
        "selected_kinds": selected_kinds,
        "trials": trials,
        "insertion_max_abs_shocks": insertion_shocks,
        "accuracy_matrix": accuracy_matrix,
        "adaptation_curves": adaptation_curves,
        "final_accuracy": sum(final_row) / len(final_row),
        "forgetting": forgetting,
        "backward_transfer": backward,
        "routing": routing,
        "causal_contributions": causal,
        "anatomy": snapshot.to_dict(),
        "parameters_total": organism.parameter_count,
        "hard_parameter_cap": config.parameter_cap,
        "hard_budget_violation": organism.parameter_count > config.parameter_cap,
        "finite": all(math.isfinite(value) for row in accuracy_matrix for value in row),
        "config": asdict(config),
    }
    return payload


def trial_score_table(
    genome: GenomeV2,
    config: StructuralTrainingConfig,
    device: torch.device,
    *,
    seed: int,
) -> list[dict[str, float | int | str | bool]]:
    """Trials EVO una sola vez; la evolución posterior no toca META/TEST."""
    seed_everything(seed)
    suite = LearnedStructuralNeedSuite(seed + 17, config.sequence_length, config.input_dimension)
    organism = HeterogeneousSequenceOrganism(
        config.input_dimension, config.model_dimension, config.classes
    ).to(device)
    rows: list[dict[str, float | int | str | bool]] = []
    variants = tuple(
        NeedVariant(need, variant)
        for need in (
            StructuralNeed.LOCAL_MOTIF,
            StructuralNeed.DELAYED_CUE,
            StructuralNeed.DISTANT_MATCH,
            StructuralNeed.GLOBAL_COMBINATION,
        )
        for variant in (0, 1)
    )
    for variant_index, variant in enumerate(variants):
        for kind_index, kind in enumerate(EXPERIMENTAL_KINDS):
            result = run_candidate_trial(
                organism,
                kind,
                suite,
                variant,
                genome,
                config,
                device,
                seed=seed * 1000 + variant_index * 31 + kind_index,
                partition=SuitePartition.EVO,
            )
            row = result.summary()
            row["need"] = variant.need.value
            row["variant"] = variant.variant
            rows.append(row)
    return rows


def run_reinitialized_anatomy(
    origin_history: str,
    target_history: str,
    kinds: tuple[ModuleKind, ...],
    config: StructuralTrainingConfig,
    device: torch.device,
    *,
    seed: int,
    training_steps: int,
) -> dict[str, Any]:
    """Reinicializa pesos y mide transferencia de la anatomía sin heredar aprendizaje."""
    if target_history not in {"local", "temporal", "relational"}:
        raise ValueError("unknown transfer target")
    seed_everything(seed)
    suite = LearnedStructuralNeedSuite(
        seed + 409,
        sequence_length=config.sequence_length,
        dimension=config.input_dimension,
    )
    need = {
        "local": StructuralNeed.LOCAL_MOTIF,
        "temporal": StructuralNeed.DELAYED_CUE,
        "relational": StructuralNeed.DISTANT_MATCH,
    }[target_history]
    variant = NeedVariant(need, 900 + seed % 17, 1.05)
    organism = HeterogeneousSequenceOrganism(
        config.input_dimension,
        config.model_dimension,
        config.classes,
        kinds,
        route_temperature=1.25,
        maximum_branches=config.maximum_branches,
    ).to(device)
    transfer_config = StructuralTrainingConfig(
        **{
            **asdict(config),
            "task_steps": training_steps,
            "trial_steps": min(config.trial_steps, training_steps),
        }
    )
    curve = train_organism_task(
        organism,
        suite,
        (variant,),
        SuitePartition.META,
        transfer_config,
        device,
        seed_offset=seed * 10_000,
        new_expert_index=None,
    )
    hard_accuracy, hard_detail = evaluate_organism(
        organism,
        suite,
        variant,
        SuitePartition.TEST,
        transfer_config,
        device,
        mode="hard",
        step=950_000 + seed,
    )
    return {
        "schema_version": "5.0.0",
        "record_key": f"P5-REINIT:{origin_history}:{target_history}:{seed}",
        "origin_history": origin_history,
        "target_history": target_history,
        "seed": seed,
        "kinds": [kind.value for kind in kinds],
        "weights_inherited": False,
        "task_id_given_to_router": False,
        "adaptation_curve": curve,
        "adaptation_auc": sum(curve) / len(curve),
        "final_accuracy": hard_accuracy,
        "hard_detail": hard_detail,
        "finite": all(math.isfinite(value) for value in (*curve, hard_accuracy)),
        "hard_budget_violation": organism.parameter_count > config.parameter_cap,
        "parameters_total": organism.parameter_count,
    }
