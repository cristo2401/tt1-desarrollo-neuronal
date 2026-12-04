from __future__ import annotations

from pathlib import Path

from neurodev_phase4.benchmarks.toy_landscape import toy_evaluations
from neurodev_phase4.evaluation.task_families import TaskFamilyRegistry
from neurodev_phase4.evolution.checkpoint import (
    load_population_checkpoint,
    save_population_checkpoint,
)
from neurodev_phase4.evolution.engine import EvolutionEngine


def test_population_checkpoint_roundtrip(tmp_path: Path) -> None:
    engine = EvolutionEngine(90)
    genome_id = engine.population.genomes[0].genome_id
    engine.mark_evaluation_started(genome_id)
    path = tmp_path / "population.pt"
    save_population_checkpoint(path, engine)
    restored = load_population_checkpoint(path)
    assert restored.state_dict() == engine.state_dict()
    assert restored.pending_evaluations == [genome_id]


def test_resume_preserves_next_mutation(tmp_path: Path) -> None:
    engine = EvolutionEngine(91)
    engine.commit_generation(toy_evaluations(engine.population))
    path = tmp_path / "resume-mutation.pt"
    save_population_checkpoint(path, engine)
    restored = load_population_checkpoint(path)
    engine.commit_generation(toy_evaluations(engine.population))
    restored.commit_generation(toy_evaluations(restored.population))
    assert restored.population.to_dict() == engine.population.to_dict()
    assert restored.mutation_records == engine.mutation_records


def test_resume_preserves_next_scenario(tmp_path: Path) -> None:
    engine = EvolutionEngine(92)
    family = TaskFamilyRegistry().get("FMNIST_EVO_5X2")
    engine.scenarios.create(0, family, 1)
    path = tmp_path / "resume-scenario.pt"
    save_population_checkpoint(path, engine)
    restored = load_population_checkpoint(path)
    assert restored.scenarios.create(1, family, 1) == engine.scenarios.create(
        1, family, 1
    )
