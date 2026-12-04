"""DAG serializable con validación de firmas antes de cualquier commit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from neurodev_phase5.modules.registry import ModuleRegistry, TypedModuleSpec


@dataclass(frozen=True, slots=True)
class TypedEdge:
    source_id: str
    target_id: str


class InvalidTypedGraph(ValueError):
    pass


class TypedDAG:
    schema_version = "1.0.0"

    def __init__(self, registry: ModuleRegistry | None = None) -> None:
        self.registry = registry or ModuleRegistry()
        self.edges: list[TypedEdge] = []

    @property
    def nodes(self) -> dict[str, TypedModuleSpec]:
        return self.registry.specs

    def add_node(self, spec: TypedModuleSpec) -> None:
        self.registry.register(spec)

    def propose_edge(self, source_id: str, target_id: str) -> TypedEdge:
        edge = TypedEdge(source_id, target_id)
        self._validate_edge(edge)
        if self._would_cycle(edge):
            raise InvalidTypedGraph("edge would introduce a graph cycle")
        return edge

    def commit_edge(self, edge: TypedEdge) -> None:
        self._validate_edge(edge)
        if edge in self.edges:
            raise InvalidTypedGraph("duplicate edge")
        if self._would_cycle(edge):
            raise InvalidTypedGraph("edge would introduce a graph cycle")
        self.edges.append(edge)

    def topological_order(self) -> tuple[str, ...]:
        incoming = {node_id: 0 for node_id in self.nodes}
        outgoing: dict[str, list[str]] = {node_id: [] for node_id in self.nodes}
        for edge in self.edges:
            incoming[edge.target_id] += 1
            outgoing[edge.source_id].append(edge.target_id)
        ready = sorted(node_id for node_id, count in incoming.items() if count == 0)
        order: list[str] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for target in sorted(outgoing[current]):
                incoming[target] -= 1
                if incoming[target] == 0:
                    ready.append(target)
                    ready.sort()
        if len(order) != len(self.nodes):
            raise InvalidTypedGraph("graph is not acyclic")
        return tuple(order)

    @property
    def total_parameters(self) -> int:
        return sum(spec.signature.cost.parameters for spec in self.nodes.values())

    @property
    def adapter_parameters(self) -> int:
        return sum(
            spec.signature.cost.parameters for spec in self.nodes.values() if spec.adapter
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "registry": self.registry.state_dict(),
            "edges": [
                {"source_id": edge.source_id, "target_id": edge.target_id}
                for edge in self.edges
            ],
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> TypedDAG:
        if payload["schema_version"] != cls.schema_version:
            raise InvalidTypedGraph("graph schema version mismatch")
        graph = cls(ModuleRegistry.from_state_dict(payload["registry"]))
        for item in payload["edges"]:
            graph.commit_edge(TypedEdge(str(item["source_id"]), str(item["target_id"])))
        graph.topological_order()
        return graph

    def _validate_edge(self, edge: TypedEdge) -> None:
        if edge.source_id not in self.nodes or edge.target_id not in self.nodes:
            raise InvalidTypedGraph("edge references unknown module")
        source = self.nodes[edge.source_id]
        target = self.nodes[edge.target_id]
        if not source.signature.output_spec.compatible_with(target.signature.input_spec):
            raise InvalidTypedGraph(
                f"incompatible signatures: {source.kind.value} -> {target.kind.value}; "
                "insert an explicit adapter"
            )

    def _would_cycle(self, candidate: TypedEdge) -> bool:
        outgoing: dict[str, set[str]] = {node_id: set() for node_id in self.nodes}
        for edge in (*self.edges, candidate):
            outgoing[edge.source_id].add(edge.target_id)
        pending = [candidate.target_id]
        seen: set[str] = set()
        while pending:
            node_id = pending.pop()
            if node_id == candidate.source_id:
                return True
            if node_id not in seen:
                seen.add(node_id)
                pending.extend(outgoing[node_id])
        return False
