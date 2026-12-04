from __future__ import annotations

from conftest import make_evaluation

from neurodev_phase4.benchmarks.toy_landscape import toy_evaluations
from neurodev_phase4.evolution.engine import EvolutionEngine


def test_initial_population_is_four_islands_around_neutral() -> None:
    engine = EvolutionEngine(40)
    assert len(engine.population.genomes) == 16
    assert len(engine.population.islands) == 4
    for island in engine.population.islands:
        assert island.genomes[0].birth_operation == "FOUNDER"
        assert all(
            genome.parent_ids == (island.genomes[0].genome_id,)
            for genome in island.genomes[1:]
        )


def test_elite_is_copied_exactly() -> None:
    engine = EvolutionEngine(41)
    old_island = engine.population.islands[0]
    best = old_island.genomes[2]
    evaluations = tuple(
        make_eval
        for island in engine.population.islands
        for make_eval in (
            make_evaluation(
                island.genomes[0].genome_id,
                0,
                1.0 if island.island_id != "island-0" else 0.1,
            ),
            make_evaluation(island.genomes[1].genome_id, 0, 0.2),
            make_evaluation(
                island.genomes[2].genome_id,
                0,
                1.0 if island.island_id == "island-0" else 0.3,
            ),
            make_evaluation(island.genomes[3].genome_id, 0, 0.4),
        )
    )
    next_population = engine.commit_generation(evaluations)
    elite = next_population.islands[0].genomes[0]
    assert elite.values == best.values
    assert elite.genome_hash == best.genome_hash
    assert elite.birth_operation == "ELITE_COPY"


def test_no_crossover_occurs() -> None:
    engine = EvolutionEngine(42)
    for _ in range(3):
        engine.commit_generation(toy_evaluations(engine.population))
    assert not engine.config.crossover_enabled
    assert all(
        "CROSSOVER" not in record.birth_operation
        for record in engine.genealogy.records.values()
    )


def test_toy_landscape_elitism_never_loses_best_quality() -> None:
    engine = EvolutionEngine(43)
    best: list[float] = []
    for _ in range(10):
        evaluations = toy_evaluations(engine.population)
        best.append(max(item.fitness.scalar_control for item in evaluations))
        engine.commit_generation(evaluations)
    assert best == sorted(best)
    assert engine.population.generation == 10


def test_generation_history_reconstructs() -> None:
    engine = EvolutionEngine(44)
    for _ in range(3):
        engine.commit_generation(toy_evaluations(engine.population))
    assert [record.generation for record in engine.generation_history] == [0, 1, 2]
    assert all(len(record.genome_ids) == 16 for record in engine.generation_history)
