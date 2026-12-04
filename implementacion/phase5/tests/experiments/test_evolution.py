from __future__ import annotations

from neurodev_phase5.experiments.evolution import (
    EvolutionConfig,
    empirical_genome_fitness,
    evolve_genome,
)
from neurodev_phase5.genome.representation import GenomeV2, neutral_genome_v2


def _rows() -> list[dict[str, float | int | str | bool]]:
    rows: list[dict[str, float | int | str | bool]] = []
    for need, winner in (("LOCAL_MOTIF", "CONV1D"), ("DELAYED_CUE", "GRU_LITE")):
        for kind in ("CONV1D", "GRU_LITE", "ATTENTION_LITE", "RESIDUAL"):
            rows.append(
                {
                    "need": need,
                    "kind": kind,
                    "parameters": 100,
                    "final_accuracy": 0.9 if kind == winner else 0.6,
                    "adaptation_auc": 0.8 if kind == winner else 0.55,
                    "finite": True,
                }
            )
    return rows


def test_empirical_fitness_selects_evidence_supported_modules() -> None:
    _, selected = empirical_genome_fitness(neutral_genome_v2(), _rows())
    assert selected == {"DELAYED_CUE": "GRU_LITE", "LOCAL_MOTIF": "CONV1D"}


def test_two_stage_evolution_is_reproducible_and_uses_no_crossover() -> None:
    config = EvolutionConfig(
        screening_organisms=4,
        screening_islands=2,
        screening_generations=2,
        gate_organisms=4,
        gate_islands=2,
        gate_generations=2,
    )
    first = evolve_genome(_rows(), config, seed=71)
    second = evolve_genome(_rows(), config, seed=71)
    assert first["winner"]["genome_hash"] == second["winner"]["genome_hash"]
    assert first["crossover_used"] is False
    assert first["meta_or_test_used"] is False
    assert len(GenomeV2.from_dict(first["winner"]).values) == 80
