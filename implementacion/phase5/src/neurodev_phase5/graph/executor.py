"""Ejecutor determinista para cadenas DAG tipadas; ramas usan RouteGroupExecutor."""

from __future__ import annotations

from typing import cast

from torch import Tensor, nn

from neurodev_phase5.graph.typed_dag import TypedDAG


class TypedDAGExecutor(nn.Module):
    def __init__(self, graph: TypedDAG) -> None:
        super().__init__()
        self.graph = graph
        self.modules_by_id = nn.ModuleDict(
            {module_id: graph.registry.build(module_id) for module_id in graph.nodes}
        )
        incoming = {module_id: 0 for module_id in graph.nodes}
        for edge in graph.edges:
            incoming[edge.target_id] += 1
        if any(count > 1 for count in incoming.values()):
            raise ValueError("multi-input graph nodes require an explicit fusion executor")
        roots = [module_id for module_id, count in incoming.items() if count == 0]
        if len(roots) != 1:
            raise ValueError("chain executor requires exactly one input root")

    def forward(self, inputs: Tensor) -> Tensor:
        values: dict[str, Tensor] = {}
        incoming = {edge.target_id: edge.source_id for edge in self.graph.edges}
        for module_id in self.graph.topological_order():
            module_input = inputs if module_id not in incoming else values[incoming[module_id]]
            values[module_id] = cast(Tensor, self.modules_by_id[module_id](module_input))
        leaves = set(self.graph.nodes) - {edge.source_id for edge in self.graph.edges}
        if len(leaves) != 1:
            raise ValueError("chain executor requires exactly one output leaf")
        return values[next(iter(leaves))]
