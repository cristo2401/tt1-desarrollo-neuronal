"""Snapshots anatómicos y distancias tipadas reproducibles."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from neurodev_phase5.graph.typed_dag import TypedDAG


@dataclass(frozen=True, slots=True)
class MorphologyDescriptor:
    mlp: int
    convolution: int
    gru_or_state: int
    attention: int
    residual: int
    branches: int
    depth: int
    parameters_total: int
    parameters_active: int
    route_sparsity: float


@dataclass(frozen=True, slots=True)
class AnatomySnapshot:
    anatomy_id: str
    node_types: tuple[tuple[str, str], ...]
    edges: tuple[tuple[str, str], ...]
    route_groups: tuple[tuple[str, tuple[str, ...]], ...]
    descriptor: MorphologyDescriptor
    schema_version: str = "1.0.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "anatomy_id": self.anatomy_id,
            "node_types": self.node_types,
            "edges": self.edges,
            "route_groups": self.route_groups,
            "descriptor": {
                field: getattr(self.descriptor, field)
                for field in self.descriptor.__dataclass_fields__
            },
            "schema_version": self.schema_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AnatomySnapshot:
        return cls(
            str(payload["anatomy_id"]),
            tuple((str(left), str(right)) for left, right in payload["node_types"]),
            tuple((str(left), str(right)) for left, right in payload["edges"]),
            tuple(
                (str(group_id), tuple(str(value) for value in modules))
                for group_id, modules in payload["route_groups"]
            ),
            MorphologyDescriptor(**payload["descriptor"]),
            str(payload["schema_version"]),
        )


def snapshot_from_graph(
    graph: TypedDAG,
    anatomy_id: str,
    *,
    route_groups: tuple[tuple[str, tuple[str, ...]], ...] = (),
    active_module_ids: tuple[str, ...] | None = None,
) -> AnatomySnapshot:
    node_types = tuple(
        sorted((module_id, spec.kind.value) for module_id, spec in graph.nodes.items())
    )
    edges = tuple(sorted((edge.source_id, edge.target_id) for edge in graph.edges))
    kinds = Counter(kind for _, kind in node_types)
    active = set(active_module_ids or graph.nodes)
    total_parameters = graph.total_parameters
    active_parameters = sum(
        spec.signature.cost.parameters
        for module_id, spec in graph.nodes.items()
        if module_id in active
    )
    descriptor = MorphologyDescriptor(
        kinds["MLP"],
        kinds["CONV1D"] + kinds["TEMPORAL_CONV"] + kinds["CONV2D"],
        kinds["GRU_LITE"] + kinds["STATE_CELL"],
        kinds["ATTENTION_LITE"],
        kinds["RESIDUAL"],
        sum(max(0, len(modules) - 1) for _, modules in route_groups),
        _depth(graph),
        total_parameters,
        active_parameters,
        1.0 - len(active) / max(1, len(graph.nodes)),
    )
    return AnatomySnapshot(anatomy_id, node_types, edges, route_groups, descriptor)


def typed_graph_edit_distance(first: AnatomySnapshot, second: AnatomySnapshot) -> float:
    first_nodes = set(first.node_types)
    second_nodes = set(second.node_types)
    first_edges = set(first.edges)
    second_edges = set(second.edges)
    changes = len(first_nodes ^ second_nodes) + len(first_edges ^ second_edges)
    scale = max(1, len(first_nodes | second_nodes) + len(first_edges | second_edges))
    return changes / scale


def type_distribution_distance(first: AnatomySnapshot, second: AnatomySnapshot) -> float:
    left = Counter(kind for _, kind in first.node_types)
    right = Counter(kind for _, kind in second.node_types)
    keys = sorted(set(left) | set(right))
    left_total = max(1, sum(left.values()))
    right_total = max(1, sum(right.values()))
    p = [left[key] / left_total for key in keys]
    q = [right[key] / right_total for key in keys]
    midpoint = [(a + b) / 2 for a, b in zip(p, q, strict=True)]
    return 0.5 * _kl(p, midpoint) + 0.5 * _kl(q, midpoint)


def morphology_distance(first: AnatomySnapshot, second: AnatomySnapshot) -> float:
    return 0.7 * typed_graph_edit_distance(first, second) + 0.3 * type_distribution_distance(
        first, second
    )


def _kl(values: list[float], reference: list[float]) -> float:
    return sum(
        value * math.log(value / target)
        for value, target in zip(values, reference, strict=True)
        if value > 0 and target > 0
    )


def _depth(graph: TypedDAG) -> int:
    order = graph.topological_order()
    depth = {node_id: 1 for node_id in order}
    for node_id in order:
        for edge in graph.edges:
            if edge.source_id == node_id:
                depth[edge.target_id] = max(depth[edge.target_id], depth[node_id] + 1)
    return max(depth.values(), default=0)
