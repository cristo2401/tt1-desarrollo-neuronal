"""Deterministic alpha/topology canonicalization and exact bounded rewrites."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast

from .ir import (
    AttrValue,
    JsonValue,
    Node,
    Op,
    ParameterSpec,
    Program,
    StateSlotSpec,
    canonical_json,
)

CANONICALIZER_SCHEMA: Final = "phase5-galaxy1-r2-canonicalizer-v1"
RULESET_SCHEMA: Final = "phase5-galaxy1-r2-exact-rules-v1"
_EXACT_RULES: Final = ("IDENTITY_ELIMINATION", "RESHAPE_COMPOSITION", "PERMUTE_COMPOSITION")


@dataclass(frozen=True, slots=True)
class RewriteStep:
    index: int
    rule: str
    node_before: str
    source_input: str
    witness: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "index": self.index,
            "rule": self.rule,
            "node_before": self.node_before,
            "source_input": self.source_input,
            "witness": list(self.witness),
        }


@dataclass(frozen=True, slots=True)
class NormalizationCertificate:
    source_structural_sha256: str
    normalized_structural_sha256: str
    ruleset_sha256: str
    semantics: str
    steps: tuple[RewriteStep, ...]
    saturated: bool
    schema: str = RULESET_SCHEMA

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "source_structural_sha256": self.source_structural_sha256,
            "normalized_structural_sha256": self.normalized_structural_sha256,
            "ruleset_sha256": self.ruleset_sha256,
            "semantics": self.semantics,
            "steps": [step.to_dict() for step in self.steps],
            "saturated": self.saturated,
        }

    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CanonicalProgram:
    program: Program
    structural_sha256: str
    canonical_json: str
    normalization: NormalizationCertificate
    schema: str = CANONICALIZER_SCHEMA


def canonicalize_program(program: Program, *, maximum_rewrite_passes: int = 16) -> CanonicalProgram:
    if maximum_rewrite_passes < 1:
        raise ValueError("maximum_rewrite_passes must be positive")
    structural_source = _canonical_alpha_program(program)
    source_hash = _program_hash(structural_source)
    rewritten = structural_source
    steps: list[RewriteStep] = []
    saturated = False
    for pass_index in range(maximum_rewrite_passes):
        rewritten, pass_steps = _rewrite_once(rewritten, len(steps))
        steps.extend(pass_steps)
        if not pass_steps:
            saturated = True
            break
        rewritten = _canonical_alpha_program(rewritten)
        if pass_index + 1 == maximum_rewrite_passes:
            saturated = False
    final_program = _canonical_alpha_program(rewritten)
    final_json = canonical_json(final_program.to_dict(include_name=False))
    final_hash = hashlib.sha256(final_json.encode("utf-8")).hexdigest()
    ruleset_hash = hashlib.sha256(
        canonical_json({"schema": RULESET_SCHEMA, "rules": list(_EXACT_RULES)}).encode("utf-8")
    ).hexdigest()
    certificate = NormalizationCertificate(
        source_structural_sha256=source_hash,
        normalized_structural_sha256=final_hash,
        ruleset_sha256=ruleset_hash,
        semantics="OPERATIONAL_EXACT_PURE_ONLY",
        steps=tuple(steps),
        saturated=saturated,
    )
    return CanonicalProgram(final_program, final_hash, final_json, certificate)


def verify_normalization_certificate(
    source: Program,
    certificate: NormalizationCertificate,
    *,
    maximum_rewrite_passes: int = 16,
) -> bool:
    """Replay with a small deterministic checker and require byte-identical evidence."""

    observed = canonicalize_program(source, maximum_rewrite_passes=maximum_rewrite_passes)
    return observed.normalization == certificate


def _canonical_alpha_program(program: Program) -> Program:
    nodes_by_name = {node.name: node for node in program.nodes}
    if len(nodes_by_name) != len(program.nodes):
        raise ValueError("program node names must be unique")
    if program.output not in nodes_by_name:
        raise ValueError("program output does not exist")
    for node in program.nodes:
        missing = [name for name in node.inputs if name not in nodes_by_name]
        if missing:
            raise ValueError(f"node {node.name} has missing inputs: {missing}")
    live = _live_nodes(program, nodes_by_name)
    filtered = {name: node for name, node in nodes_by_name.items() if name in live}
    preliminary = _topological_order(filtered)
    parameter_by_name = {item.name: item for item in program.parameters}
    state_by_name = {item.name: item for item in program.states}
    upstream: dict[str, str] = {}
    depth: dict[str, int] = {}
    for name in preliminary:
        node = filtered[name]
        input_hashes = [upstream[item] for item in node.inputs]
        payload: dict[str, JsonValue] = {
            "op": node.op.value,
            "attrs": _semantic_attrs(node, parameter_by_name, state_by_name),
            "inputs": cast(list[JsonValue], input_hashes),
        }
        upstream[name] = _digest(payload)
        depth[name] = 1 + max((depth[item] for item in node.inputs), default=0)
    consumers: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for name, node in filtered.items():
        for position, source in enumerate(node.inputs):
            consumers[source].append((name, position))
    downstream: dict[str, str] = {}
    for name in reversed(preliminary):
        downstream_payload: dict[str, JsonValue] = {
            "is_output": name == program.output,
            "consumers": cast(
                list[JsonValue],
                sorted(
                    [filtered[child].op.value, position, downstream[child], upstream[child]]
                    for child, position in consumers[name]
                ),
            ),
        }
        downstream[name] = _digest(downstream_payload)

    indegree = {name: len(node.inputs) for name, node in filtered.items()}
    ready = [name for name, count in indegree.items() if count == 0]
    canonical_order: list[str] = []

    def key(name: str) -> tuple[object, ...]:
        node = filtered[name]
        return (
            depth[name],
            upstream[name],
            downstream[name],
            node.op.value,
            canonical_json(cast(dict[str, JsonValue], {"attrs": node.to_dict()["attrs"]})),
            name,
        )

    while ready:
        ready.sort(key=key)
        name = ready.pop(0)
        canonical_order.append(name)
        for child, _ in consumers[name]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(canonical_order) != len(filtered):
        raise ValueError("program contains a combinational cycle")

    node_map = {name: f"n{index}" for index, name in enumerate(canonical_order)}
    parameter_map: dict[str, str] = {}
    state_map: dict[str, str] = {}
    canonical_nodes: list[Node] = []
    for name in canonical_order:
        node = filtered[name]
        attr_values = dict(node.attrs)
        if node.op is Op.PARAMETER:
            raw = attr_values.get("parameter")
            if isinstance(raw, str):
                parameter_map.setdefault(raw, f"p{len(parameter_map)}")
                attr_values["parameter"] = parameter_map[raw]
        if node.op in {Op.STATE_READ, Op.STATE_WRITE}:
            raw = attr_values.get("slot")
            if isinstance(raw, str):
                state_map.setdefault(raw, f"s{len(state_map)}")
                attr_values["slot"] = state_map[raw]
        canonical_nodes.append(
            Node(
                node_map[name],
                node.op,
                tuple(node_map[item] for item in node.inputs),
                tuple(sorted(attr_values.items())),
            )
        )
    canonical_parameters = tuple(
        ParameterSpec(
            parameter_map[name],
            parameter_by_name[name].tensor_type,
            parameter_by_name[name].init,
            parameter_by_name[name].trainable,
        )
        for name in sorted(parameter_map, key=lambda item: parameter_map[item])
    )
    canonical_states = tuple(
        StateSlotSpec(state_map[name], state_by_name[name].tensor_type, state_by_name[name].init)
        for name in sorted(state_map, key=lambda item: state_map[item])
    )
    return Program(
        name="canonical",
        layout=program.layout,
        input_type=program.input_type,
        nodes=tuple(canonical_nodes),
        output=node_map[program.output],
        parameters=canonical_parameters,
        states=canonical_states,
    )


def _rewrite_once(program: Program, step_offset: int) -> tuple[Program, list[RewriteStep]]:
    nodes = list(program.nodes)
    by_name = {node.name: node for node in nodes}
    aliases: dict[str, str] = {}
    replacement: dict[str, Node | None] = {}
    steps: list[RewriteStep] = []
    stateful = {Op.STATE_READ, Op.STATE_WRITE}
    for node in nodes:
        resolved_inputs = tuple(_resolve_alias(item, aliases) for item in node.inputs)
        current = Node(node.name, node.op, resolved_inputs, node.attrs)
        if current.op is Op.IDENTITY and len(current.inputs) == 1:
            aliases[current.name] = current.inputs[0]
            replacement[current.name] = None
            steps.append(
                RewriteStep(
                    step_offset + len(steps),
                    "IDENTITY_ELIMINATION",
                    current.name,
                    current.inputs[0],
                )
            )
            continue
        if current.op in {Op.RESHAPE, Op.PERMUTE} and len(current.inputs) == 1:
            parent = by_name.get(current.inputs[0])
            if parent is not None and parent.op is current.op and parent.op not in stateful:
                if current.op is Op.RESHAPE:
                    current = Node(current.name, current.op, (parent.inputs[0],), current.attrs)
                    steps.append(
                        RewriteStep(
                            step_offset + len(steps),
                            "RESHAPE_COMPOSITION",
                            node.name,
                            parent.inputs[0],
                        )
                    )
                else:
                    first = parent.attr("order")
                    second = current.attr("order")
                    if isinstance(first, tuple) and isinstance(second, tuple):
                        composed = tuple(
                            cast(tuple[int, ...], first)[index]
                            for index in cast(tuple[int, ...], second)
                        )
                        if composed == tuple(range(len(composed))):
                            aliases[current.name] = parent.inputs[0]
                            replacement[current.name] = None
                            steps.append(
                                RewriteStep(
                                    step_offset + len(steps),
                                    "PERMUTE_COMPOSITION",
                                    node.name,
                                    parent.inputs[0],
                                    composed,
                                )
                            )
                            continue
                        current = Node(
                            current.name,
                            current.op,
                            (parent.inputs[0],),
                            (("order", composed),),
                        )
                        steps.append(
                            RewriteStep(
                                step_offset + len(steps),
                                "PERMUTE_COMPOSITION",
                                node.name,
                                parent.inputs[0],
                                composed,
                            )
                        )
        replacement[current.name] = current
    rewritten_nodes: list[Node] = []
    for node in nodes:
        item = replacement.get(node.name)
        if item is None:
            continue
        rewritten_nodes.append(
            Node(
                item.name,
                item.op,
                tuple(_resolve_alias(value, aliases) for value in item.inputs),
                item.attrs,
            )
        )
    output = _resolve_alias(program.output, aliases)
    return Program(
        name=program.name,
        layout=program.layout,
        input_type=program.input_type,
        nodes=tuple(rewritten_nodes),
        output=output,
        parameters=program.parameters,
        states=program.states,
    ), steps


def _live_nodes(program: Program, nodes: Mapping[str, Node]) -> set[str]:
    roots = {program.output}
    roots.update(node.name for node in nodes.values() if node.op is Op.STATE_WRITE)
    live: set[str] = set()
    stack = list(roots)
    while stack:
        name = stack.pop()
        if name in live:
            continue
        live.add(name)
        stack.extend(nodes[name].inputs)
    return live


def _topological_order(nodes: Mapping[str, Node]) -> list[str]:
    indegree = {name: len(node.inputs) for name, node in nodes.items()}
    consumers: dict[str, list[str]] = defaultdict(list)
    for name, node in nodes.items():
        for source in node.inputs:
            consumers[source].append(name)
    ready = sorted(name for name, count in indegree.items() if count == 0)
    result: list[str] = []
    while ready:
        name = ready.pop(0)
        result.append(name)
        for child in consumers[name]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
        ready.sort()
    if len(result) != len(nodes):
        raise ValueError("program contains a combinational cycle")
    return result


def _semantic_attrs(
    node: Node,
    parameters: Mapping[str, ParameterSpec],
    states: Mapping[str, StateSlotSpec],
) -> dict[str, JsonValue]:
    values = dict(node.attrs)
    if node.op is Op.PARAMETER:
        raw = values.get("parameter")
        if not isinstance(raw, str) or raw not in parameters:
            raise ValueError("PARAMETER node references an unknown parameter")
        values["parameter"] = canonical_json(parameters[raw].tensor_type.to_dict())
        values["parameter_init"] = parameters[raw].init.value
        values["parameter_trainable"] = parameters[raw].trainable
    if node.op in {Op.STATE_READ, Op.STATE_WRITE}:
        raw = values.get("slot")
        if not isinstance(raw, str) or raw not in states:
            raise ValueError("state node references an unknown state slot")
        values["slot"] = canonical_json(states[raw].tensor_type.to_dict())
        values["state_init"] = states[raw].init.value
    return {key: _json_attr(value) for key, value in sorted(values.items())}


def _json_attr(value: AttrValue) -> JsonValue:
    return list(value) if isinstance(value, tuple) else value


def _resolve_alias(name: str, aliases: Mapping[str, str]) -> str:
    observed: set[str] = set()
    current = name
    while current in aliases:
        if current in observed:
            raise ValueError("rewrite alias cycle")
        observed.add(current)
        current = aliases[current]
    return current


def _digest(value: Mapping[str, JsonValue]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _program_hash(program: Program) -> str:
    return hashlib.sha256(
        canonical_json(program.to_dict(include_name=False)).encode("utf-8")
    ).hexdigest()
