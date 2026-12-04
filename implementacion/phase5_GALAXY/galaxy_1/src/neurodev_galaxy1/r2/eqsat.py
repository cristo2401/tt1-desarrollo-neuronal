"""Bounded typed e-graph evaluation for exact pure-region deduplication.

This reference engine intentionally implements a tiny, auditable subset of egg-like
equality saturation.  It does not perform floating-point reassociation and it treats
stateful nodes as opaque barriers.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Final, cast

from .ir import JsonValue, Op, canonical_json
from .verify import VerifiedProgram

EQ_SCHEMA: Final = "phase5-galaxy1-r2-bounded-egraph-v1"


@dataclass(frozen=True, slots=True)
class EqualitySaturationBudget:
    maximum_iterations: int = 10
    maximum_eclasses: int = 5_000
    maximum_enodes: int = 20_000

    def __post_init__(self) -> None:
        if min(self.maximum_iterations, self.maximum_eclasses, self.maximum_enodes) < 1:
            raise ValueError("equality saturation budgets must be positive")


@dataclass(frozen=True, slots=True)
class UnionEvidence:
    rule: str
    node: str
    witness: tuple[int, ...]

    def to_dict(self) -> dict[str, JsonValue]:
        return {"rule": self.rule, "node": self.node, "witness": list(self.witness)}


@dataclass(frozen=True, slots=True)
class EqualitySaturationAudit:
    schema: str
    program_sha256: str
    semantic_sha256: str
    ruleset_sha256: str
    eclasses: int
    enodes: int
    iterations: int
    saturated: bool
    pure_nodes: int
    effect_barriers: int
    evidence: tuple[UnionEvidence, ...]
    extracted_expression: str

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "program_sha256": self.program_sha256,
            "semantic_sha256": self.semantic_sha256,
            "ruleset_sha256": self.ruleset_sha256,
            "eclasses": self.eclasses,
            "enodes": self.enodes,
            "iterations": self.iterations,
            "saturated": self.saturated,
            "pure_nodes": self.pure_nodes,
            "effect_barriers": self.effect_barriers,
            "evidence": [item.to_dict() for item in self.evidence],
            "extracted_expression": self.extracted_expression,
        }

    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _ENode:
    op: str
    attrs: str
    children: tuple[int, ...]
    tensor_type: str
    barrier: str


class _UnionFind:
    def __init__(self) -> None:
        self.parent: list[int] = []

    def add(self) -> int:
        index = len(self.parent)
        self.parent.append(index)
        return index

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: int, right: int) -> bool:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return False
        smaller, larger = sorted((left_root, right_root))
        self.parent[larger] = smaller
        return True


class _EGraph:
    def __init__(self, budget: EqualitySaturationBudget) -> None:
        self.budget = budget
        self.uf = _UnionFind()
        self.classes: dict[int, set[_ENode]] = {}

    def add(self, node: _ENode) -> int:
        canonical_node = _ENode(
            node.op,
            node.attrs,
            tuple(self.uf.find(child) for child in node.children),
            node.tensor_type,
            node.barrier,
        )
        for class_id, nodes in self.classes.items():
            if canonical_node in nodes:
                return self.uf.find(class_id)
        if len(self.classes) >= self.budget.maximum_eclasses:
            raise RuntimeError("equality saturation exceeded e-class budget")
        if self.enode_count >= self.budget.maximum_enodes:
            raise RuntimeError("equality saturation exceeded e-node budget")
        class_id = self.uf.add()
        self.classes[class_id] = {canonical_node}
        return class_id

    @property
    def enode_count(self) -> int:
        return sum(len(nodes) for nodes in self.classes.values())

    def union(self, left: int, right: int) -> bool:
        changed = self.uf.union(left, right)
        if changed:
            self.rebuild()
        return changed

    def rebuild(self) -> bool:
        merged: dict[int, set[_ENode]] = {}
        for class_id, nodes in self.classes.items():
            root = self.uf.find(class_id)
            target = merged.setdefault(root, set())
            for node in nodes:
                target.add(
                    _ENode(
                        node.op,
                        node.attrs,
                        tuple(self.uf.find(child) for child in node.children),
                        node.tensor_type,
                        node.barrier,
                    )
                )
        self.classes = merged
        signatures: dict[_ENode, int] = {}
        congruence_changed = False
        for class_id, nodes in list(self.classes.items()):
            for node in nodes:
                if node in signatures and self.uf.find(signatures[node]) != self.uf.find(class_id):
                    self.uf.union(signatures[node], class_id)
                    congruence_changed = True
                else:
                    signatures[node] = class_id
        if congruence_changed:
            self.rebuild()
        return congruence_changed


def evaluate_equality_saturation(
    verified: VerifiedProgram,
    *,
    budget: EqualitySaturationBudget | None = None,
) -> EqualitySaturationAudit:
    resolved_budget = EqualitySaturationBudget() if budget is None else budget
    graph = _EGraph(resolved_budget)
    class_for_node: dict[str, int] = {}
    evidence: list[UnionEvidence] = []
    effects = dict(verified.node_effects)
    types = dict(verified.node_types)
    pure_count = 0
    barrier_count = 0
    for node in verified.physical_program.nodes:
        effect = effects[node.name]
        pure = effect.pure
        pure_count += int(pure)
        barrier_count += int(not pure)
        children = tuple(class_for_node[name] for name in node.inputs) if pure else ()
        barrier = "" if pure else f"{node.op.value}:{node.name}"
        e_node = _ENode(
            node.op.value,
            canonical_json(cast(dict[str, JsonValue], {"attrs": node.to_dict()["attrs"]})),
            children,
            canonical_json(types[node.name].to_dict()),
            barrier,
        )
        class_id = graph.add(e_node)
        class_for_node[node.name] = class_id
        if pure and node.op is Op.IDENTITY and graph.union(class_id, children[0]):
            evidence.append(UnionEvidence("IDENTITY_ELIMINATION", node.name, ()))

    iterations = 0
    saturated = False
    for iteration in range(resolved_budget.maximum_iterations):
        iterations = iteration + 1
        changed = graph.rebuild()
        for node in verified.physical_program.nodes:
            if not effects[node.name].pure or node.op not in {Op.RESHAPE, Op.PERMUTE}:
                continue
            parent = next(
                (item for item in verified.physical_program.nodes if item.name == node.inputs[0]),
                None,
            )
            if parent is None or parent.op is not node.op or not effects[parent.name].pure:
                continue
            if node.op is Op.RESHAPE:
                replacement = _ENode(
                    Op.RESHAPE.value,
                    canonical_json(cast(dict[str, JsonValue], {"attrs": node.to_dict()["attrs"]})),
                    (graph.uf.find(class_for_node[parent.inputs[0]]),),
                    canonical_json(types[node.name].to_dict()),
                    "",
                )
                replacement_class = graph.add(replacement)
                if graph.union(class_for_node[node.name], replacement_class):
                    evidence.append(UnionEvidence("RESHAPE_COMPOSITION", node.name, ()))
                    changed = True
            else:
                first = parent.attr("order")
                second = node.attr("order")
                if isinstance(first, tuple) and isinstance(second, tuple):
                    composed = tuple(
                        cast(tuple[int, ...], first)[index]
                        for index in cast(tuple[int, ...], second)
                    )
                    if composed == tuple(range(len(composed))) and graph.union(
                        class_for_node[node.name], class_for_node[parent.inputs[0]]
                    ):
                        evidence.append(UnionEvidence("PERMUTE_COMPOSITION", node.name, composed))
                        changed = True
        if not changed:
            saturated = True
            break
    root = graph.uf.find(class_for_node[verified.physical_program.output])
    extracted = _extract_expression(graph, root)
    state_roots = sorted(
        graph.uf.find(class_for_node[node.name])
        for node in verified.physical_program.nodes
        if node.op is Op.STATE_WRITE
    )
    semantic_payload: dict[str, JsonValue] = {
        "output": extracted,
        "state_write_roots": cast(list[JsonValue], state_roots),
        "parameter_manifest": [item.to_dict() for item in verified.physical_program.parameters],
        "state_manifest": [item.to_dict() for item in verified.physical_program.states],
        "semantics": "OPERATIONAL_EXACT_PURE_REGIONS",
    }
    semantic_hash = hashlib.sha256(canonical_json(semantic_payload).encode("utf-8")).hexdigest()
    ruleset_hash = hashlib.sha256(
        canonical_json(
            {
                "schema": EQ_SCHEMA,
                "rules": [
                    "IDENTITY_ELIMINATION",
                    "RESHAPE_COMPOSITION",
                    "PERMUTE_COMPOSITION",
                    "CONGRUENCE",
                ],
            }
        ).encode("utf-8")
    ).hexdigest()
    return EqualitySaturationAudit(
        schema=EQ_SCHEMA,
        program_sha256=verified.program_sha256,
        semantic_sha256=semantic_hash,
        ruleset_sha256=ruleset_hash,
        eclasses=len(graph.classes),
        enodes=graph.enode_count,
        iterations=iterations,
        saturated=saturated,
        pure_nodes=pure_count,
        effect_barriers=barrier_count,
        evidence=tuple(evidence),
        extracted_expression=extracted,
    )


def verify_equality_audit(
    verified: VerifiedProgram,
    audit: EqualitySaturationAudit,
    *,
    budget: EqualitySaturationBudget | None = None,
) -> bool:
    return evaluate_equality_saturation(verified, budget=budget) == audit


def _extract_expression(graph: _EGraph, root: int) -> str:
    best: dict[int, tuple[int, int, str]] = {}
    for _ in range(max(4, 2 * len(graph.classes))):
        changed = False
        for class_id, nodes in graph.classes.items():
            canonical_class = graph.uf.find(class_id)
            for node in nodes:
                child_roots = tuple(graph.uf.find(child) for child in node.children)
                if canonical_class in child_roots or any(
                    child not in best for child in child_roots
                ):
                    continue
                child_entries = [best[child] for child in child_roots]
                expression_payload: dict[str, JsonValue] = {
                    "op": node.op,
                    "attrs": node.attrs,
                    "children": cast(list[JsonValue], [entry[2] for entry in child_entries]),
                    "type": node.tensor_type,
                    "barrier": node.barrier,
                }
                expression = canonical_json(expression_payload)
                candidate = (
                    1 + sum(entry[0] for entry in child_entries),
                    1 + max((entry[1] for entry in child_entries), default=0),
                    expression,
                )
                if canonical_class not in best or candidate < best[canonical_class]:
                    best[canonical_class] = candidate
                    changed = True
        if not changed:
            break
    canonical_root = graph.uf.find(root)
    if canonical_root not in best:
        raise RuntimeError("equality extraction could not find an acyclic representative")
    return best[canonical_root][2]
