from __future__ import annotations

from pathlib import Path

from torch import nn

from neurodev_phase5.checkpoint.runtime import (
    Phase5Runtime,
    load_phase5_checkpoint,
    save_phase5_checkpoint,
)
from neurodev_phase5.development.history_planner import HistoryMorphogenesisPlanner
from neurodev_phase5.genome.representation import neutral_genome_v2
from neurodev_phase5.graph.typed_dag import TypedDAG
from neurodev_phase5.modules.primitives import ModuleKind
from neurodev_phase5.modules.registry import sequence_module_spec
from neurodev_phase5.routing.router import ContextRouter, RouterConfig
from neurodev_phase5.routing.scheduler import RouteScheduler


def _runtime() -> Phase5Runtime:
    graph = TypedDAG()
    first = sequence_module_spec("base", ModuleKind.MLP, dimension=8)
    second = sequence_module_spec("memory", ModuleKind.GRU_LITE, dimension=8)
    graph.add_node(first)
    graph.add_node(second)
    graph.commit_edge(graph.propose_edge("base", "memory"))
    modules = nn.ModuleDict(
        {module_id: graph.registry.build(module_id) for module_id in graph.nodes}
    )
    return Phase5Runtime(
        graph,
        modules,
        ContextRouter(RouterConfig(2, 8)),
        RouteScheduler(90),
        HistoryMorphogenesisPlanner(neutral_genome_v2(), 91, 8),
        None,
    )


def test_resume_reproduces_next_route(tmp_path: Path) -> None:
    runtime = _runtime()
    runtime.route_scheduler.next_random_route(2)
    path = tmp_path / "route.pt"
    save_phase5_checkpoint(path, runtime)
    restored = load_phase5_checkpoint(path)
    observed = restored.route_scheduler.next_random_route(2)
    expected = runtime.route_scheduler.next_random_route(2)
    assert observed == expected


def test_resume_reproduces_next_development_action(tmp_path: Path) -> None:
    runtime = _runtime()
    runtime.development_planner.next_action("LOCAL", 100)
    path = tmp_path / "development.pt"
    save_phase5_checkpoint(path, runtime)
    restored = load_phase5_checkpoint(path)
    expected = runtime.development_planner.next_action("DELAYED", 200)
    observed = restored.development_planner.next_action("DELAYED", 200)
    assert observed == expected
