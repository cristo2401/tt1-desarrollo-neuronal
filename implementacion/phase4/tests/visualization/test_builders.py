from __future__ import annotations

from neurodev_phase4.benchmarks.toy_landscape import toy_evaluations
from neurodev_phase4.evolution.engine import EvolutionEngine
from neurodev_phase4.visualization.builders import (
    genealogy_graph,
    generation_curves,
    qd_grid,
)


def test_visualization_builders_need_no_manual_reconstruction() -> None:
    engine = EvolutionEngine(91)
    engine.commit_generation(toy_evaluations(engine.population))
    graph = genealogy_graph(engine.genealogy)
    grid = qd_grid(engine.archive)
    curves = generation_curves(tuple(engine.generation_history))
    assert len(graph["nodes"]) == 32
    assert len(graph["edges"]) >= 16
    assert grid["shape"] == [3, 3]
    assert curves["generation"] == [0]
