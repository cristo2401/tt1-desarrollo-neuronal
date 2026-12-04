"""Evolución reproducible de predisposiciones v2 sobre evidencia EVO congelable."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from neurodev_phase5.experiments.structural_lifetime import _module_bias
from neurodev_phase5.genome.decoder import decode_genome_v2
from neurodev_phase5.genome.operators import mutate_genome_v2
from neurodev_phase5.genome.representation import GenomeV2, neutral_genome_v2
from neurodev_phase5.modules.primitives import ModuleKind


@dataclass(frozen=True, slots=True)
class EvolutionConfig:
    screening_organisms: int = 8
    screening_islands: int = 2
    screening_generations: int = 8
    gate_organisms: int = 16
    gate_islands: int = 4
    gate_generations: int = 10
    migrants_per_generation: int = 1
    sigma_old: float = 0.03
    sigma_new: float = 0.12


def empirical_genome_fitness(
    genome: GenomeV2,
    trial_rows: list[dict[str, float | int | str | bool]],
) -> tuple[float, dict[str, str]]:
    profile = decode_genome_v2(genome).module
    selected: dict[str, str] = {}
    qualities: list[float] = []
    costs: list[float] = []
    needs = sorted({str(row["need"]) for row in trial_rows})
    for need in needs:
        kind_scores: dict[ModuleKind, tuple[float, float]] = {}
        for kind in (
            ModuleKind.CONV1D,
            ModuleKind.GRU_LITE,
            ModuleKind.ATTENTION_LITE,
            ModuleKind.RESIDUAL,
        ):
            replicates = [
                row
                for row in trial_rows
                if str(row["need"]) == need and str(row["kind"]) == kind.value
            ]
            if not replicates:
                raise ValueError(f"trial table lacks {need}/{kind.value}")
            parameters = sum(int(row["parameters"]) for row in replicates) / len(replicates)
            quality = sum(
                0.55 * float(row["final_accuracy"])
                + 0.45 * float(row["adaptation_auc"])
                for row in replicates
            ) / len(replicates)
            cost = parameters / 1_500_000
            kind_scores[kind] = (
                quality
                + _module_bias(kind, profile)
                - profile.cost_aversion * cost * 0.01,
                cost,
            )
        best_kind = max(kind_scores, key=lambda kind: kind_scores[kind][0])
        best_score, best_cost = kind_scores[best_kind]
        selected[need] = best_kind.value
        qualities.append(best_score)
        costs.append(best_cost)
    diversity = len(set(selected.values())) / max(1, len(needs))
    fitness = sum(qualities) / len(qualities) + 0.01 * diversity - 0.005 * sum(costs)
    return fitness, selected


def evolve_genome(
    trial_rows: list[dict[str, float | int | str | bool]],
    config: EvolutionConfig,
    *,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    founder = neutral_genome_v2("p5-evo-founder", "p5-evo-lineage")
    history: list[dict[str, Any]] = []
    population = _initial_population(
        founder, config.screening_organisms, 1, rng, config, "screen"
    )
    population, generation = _stage(
        population,
        trial_rows,
        config.screening_islands,
        config.screening_generations,
        1,
        rng,
        config,
        history,
        "screening",
    )
    best_screen = max(
        population,
        key=lambda genome: empirical_genome_fitness(genome, trial_rows)[0],
    )
    population = _initial_population(
        best_screen, config.gate_organisms, generation + 1, rng, config, "gate"
    )
    population, generation = _stage(
        population,
        trial_rows,
        config.gate_islands,
        config.gate_generations,
        generation + 1,
        rng,
        config,
        history,
        "gate",
    )
    winner = max(population, key=lambda genome: empirical_genome_fitness(genome, trial_rows)[0])
    winner_fitness, winner_selection = empirical_genome_fitness(winner, trial_rows)
    founder_fitness, founder_selection = empirical_genome_fitness(founder, trial_rows)
    return {
        "schema_version": "5.0.0",
        "status": "EVOLUTION_COMPLETED_EVO_ONLY",
        "seed": seed,
        "evaluations": len(history),
        "history": history,
        "winner": winner.to_dict(),
        "winner_fitness": winner_fitness,
        "winner_selection": winner_selection,
        "founder": founder.to_dict(),
        "founder_fitness": founder_fitness,
        "founder_selection": founder_selection,
        "meta_or_test_used": False,
        "crossover_used": False,
    }


def _initial_population(
    founder: GenomeV2,
    size: int,
    generation: int,
    rng: random.Random,
    config: EvolutionConfig,
    prefix: str,
) -> list[GenomeV2]:
    population = [founder]
    for index in range(1, size):
        child, _ = mutate_genome_v2(
            founder,
            f"p5-{prefix}-g{generation:02d}-{index:03d}",
            generation,
            rng,
            sigma_old=config.sigma_old,
            sigma_new=config.sigma_new,
        )
        population.append(child)
    return population


def _stage(
    population: list[GenomeV2],
    rows: list[dict[str, float | int | str | bool]],
    islands: int,
    generations: int,
    first_generation: int,
    rng: random.Random,
    config: EvolutionConfig,
    history: list[dict[str, Any]],
    stage_name: str,
) -> tuple[list[GenomeV2], int]:
    if len(population) % islands:
        raise ValueError("population must divide evenly among islands")
    per_island = len(population) // islands
    current = list(population)
    final_generation = first_generation
    for offset in range(generations):
        generation = first_generation + offset
        final_generation = generation
        ranked = sorted(
            current,
            key=lambda genome: empirical_genome_fitness(genome, rows)[0],
            reverse=True,
        )
        for genome in ranked:
            fitness, selected = empirical_genome_fitness(genome, rows)
            history.append(
                {
                    "stage": stage_name,
                    "generation": generation,
                    "genome_id": genome.genome_id,
                    "genome_hash": genome.genome_hash,
                    "fitness": fitness,
                    "selected": selected,
                }
            )
        if offset == generations - 1:
            current = ranked
            break
        next_population: list[GenomeV2] = []
        island_elites: list[GenomeV2] = []
        for island in range(islands):
            members = ranked[island::islands][:per_island]
            elite = max(members, key=lambda genome: empirical_genome_fitness(genome, rows)[0])
            island_elites.append(elite)
            next_population.append(elite)
            while len(next_population) % per_island:
                child_index = len(next_population)
                child, _ = mutate_genome_v2(
                    elite,
                    f"p5-{stage_name}-g{generation + 1:02d}-{child_index:03d}",
                    generation + 1,
                    rng,
                    sigma_old=config.sigma_old,
                    sigma_new=config.sigma_new,
                )
                next_population.append(child)
        if config.migrants_per_generation and len(island_elites) > 1:
            # Migración por copia; no hay recombinación genética.
            for island, elite in enumerate(island_elites):
                target = ((island + 1) % islands) * per_island
                next_population[target] = elite
        current = next_population
    return current, final_generation
