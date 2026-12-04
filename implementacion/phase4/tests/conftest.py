from __future__ import annotations

from neurodev_phase4.evaluation.fitness import (
    GenomeEvaluation,
    LifetimeCost,
    LifetimeResult,
    PhenotypeDescriptor,
    StabilityRecord,
    aggregate_lifetimes,
)
from neurodev_phase4.evaluation.task_families import TaskPartition


def make_descriptor(value: float = 0.5) -> PhenotypeDescriptor:
    return PhenotypeDescriptor(
        final_parameter_ratio=value,
        growth_count=value,
        prune_count=value,
        dormant_count=value,
        first_growth_step=value,
        mean_replay_ratio=min(0.5, value),
        mean_lr_multiplier=1.0 + 0.1 * value,
        sample_weight_entropy=value,
        forgetting=max(0.0, 1.0 - value),
        adaptation_auc=value,
        rollback_rate=max(0.0, 0.1 - 0.1 * value),
    )


def make_evaluation(
    genome_id: str,
    generation: int,
    score: float,
    *,
    descriptor_value: float | None = None,
    feasible: bool = True,
) -> GenomeEvaluation:
    descriptor = make_descriptor(
        score if descriptor_value is None else descriptor_value
    )
    result = LifetimeResult(
        genome_id,
        f"organism-{genome_id}",
        f"scenario-{generation}",
        TaskPartition.EVO,
        score,
        score,
        score,
        LifetimeCost(0.2, 0.0, 0.2, 0.0),
        StabilityRecord(budget_violations=int(not feasible)),
        descriptor,
    )
    return aggregate_lifetimes(genome_id, generation, (result,))
