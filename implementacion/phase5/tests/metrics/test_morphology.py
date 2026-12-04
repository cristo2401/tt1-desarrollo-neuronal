from __future__ import annotations

import torch
from torch import nn

from neurodev_phase5.development.history_planner import HistoryMorphogenesisPlanner
from neurodev_phase5.genome.representation import neutral_genome_v2
from neurodev_phase5.metrics.morphology import (
    AnatomySnapshot,
    snapshot_from_graph,
    typed_graph_edit_distance,
)
from neurodev_phase5.metrics.specialization import state_preserving_intervention


def test_same_genome_same_history_same_anatomy() -> None:
    genome = neutral_genome_v2()
    history = ("LOCAL", "LOCAL", "GLOBAL", "LOCAL")
    first = HistoryMorphogenesisPlanner(genome, 81).develop(history)
    second = HistoryMorphogenesisPlanner(genome, 81).develop(history)
    assert first.state_dict() == second.state_dict()


def test_anatomy_snapshot_roundtrip() -> None:
    graph = HistoryMorphogenesisPlanner(neutral_genome_v2(), 82).develop(
        ("DELAYED", "TEMPORAL")
    )
    snapshot = snapshot_from_graph(graph, "temporal")
    assert AnatomySnapshot.from_dict(snapshot.to_dict()) == snapshot


def test_typed_graph_edit_distance() -> None:
    genome = neutral_genome_v2()
    local = snapshot_from_graph(
        HistoryMorphogenesisPlanner(genome, 83).develop(("LOCAL", "LOCAL")), "local"
    )
    temporal = snapshot_from_graph(
        HistoryMorphogenesisPlanner(genome, 83).develop(("DELAYED", "TEMPORAL")),
        "temporal",
    )
    assert typed_graph_edit_distance(local, local) == 0.0
    assert typed_graph_edit_distance(local, temporal) > 0.0


def test_module_task_intervention_restores_state() -> None:
    model = nn.Linear(4, 2)
    inputs = torch.randn(3, 4)
    before = {key: value.clone() for key, value in model.state_dict().items()}

    def disable() -> None:
        with torch.no_grad():
            model.weight.zero_()

    def measure() -> float:
        with torch.inference_mode():
            return float(model(inputs).square().mean())

    active, disabled = state_preserving_intervention(model, disable, measure)
    assert active != disabled
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
