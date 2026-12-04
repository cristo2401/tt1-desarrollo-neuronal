"""Hygienic macro expansion into the fundamental GALAXY P0 instruction set."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from .ir import JsonValue, Node, Op, ParameterSpec, Program, StateSlotSpec, canonical_json

MACRO_SCHEMA: Final = "phase5-galaxy1-r2-macro-v1"
REGISTRY_SCHEMA: Final = "phase5-galaxy1-r2-macro-registry-v1"


@dataclass(frozen=True, slots=True)
class MacroDefinition:
    """A source abbreviation; it never owns a separate runtime implementation."""

    name: str
    input_count: int
    nodes: tuple[Node, ...]
    output: str
    parameters: tuple[ParameterSpec, ...] = ()
    states: tuple[StateSlotSpec, ...] = ()
    schema: str = MACRO_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != MACRO_SCHEMA:
            raise ValueError(f"unsupported macro schema: {self.schema}")
        if self.input_count < 1:
            raise ValueError("a macro requires at least one input")
        names = {node.name for node in self.nodes}
        if len(names) != len(self.nodes):
            raise ValueError("macro node names must be unique")
        if self.output not in names and not self.output.startswith("arg."):
            raise ValueError("macro output does not exist")
        for node in self.nodes:
            if node.op is Op.CALL:
                raise ValueError("nested macros are prohibited in GALAXY.1-R2")
            for source in node.inputs:
                if source.startswith("arg."):
                    index = _argument_index(source)
                    if index >= self.input_count:
                        raise ValueError("macro input placeholder is out of range")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "name": self.name,
            "input_count": self.input_count,
            "nodes": [node.to_dict() for node in self.nodes],
            "output": self.output,
            "parameters": [item.to_dict() for item in self.parameters],
            "states": [item.to_dict() for item in self.states],
        }


@dataclass(frozen=True, slots=True)
class MacroRegistry:
    definitions: tuple[MacroDefinition, ...] = ()
    schema: str = REGISTRY_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != REGISTRY_SCHEMA:
            raise ValueError(f"unsupported macro registry schema: {self.schema}")
        names = tuple(item.name for item in self.definitions)
        if len(names) != len(set(names)):
            raise ValueError("macro names must be unique")

    def lookup(self, name: str) -> MacroDefinition:
        for definition in self.definitions:
            if definition.name == name:
                return definition
        raise ValueError(f"unknown macro: {name}")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": self.schema,
            "definitions": [item.to_dict() for item in self.definitions],
        }

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())


@dataclass(frozen=True, slots=True)
class ExpansionAudit:
    source_program_sha256: str
    registry_sha256: str
    expanded_program_sha256: str
    calls_expanded: int
    physical_node_count: int


def expand_macros(program: Program, registry: MacroRegistry) -> tuple[Program, ExpansionAudit]:
    """Expand every CALL once with hygienic node/parameter/state namespaces."""

    import hashlib

    aliases: dict[str, str] = {}
    expanded_nodes: list[Node] = []
    expanded_parameters = list(program.parameters)
    expanded_states = list(program.states)
    parameter_names = {item.name for item in expanded_parameters}
    state_names = {item.name for item in expanded_states}
    calls = 0

    for source_node in program.nodes:
        remapped_inputs = tuple(aliases.get(name, name) for name in source_node.inputs)
        if source_node.op is not Op.CALL:
            expanded_nodes.append(
                Node(source_node.name, source_node.op, remapped_inputs, source_node.attrs)
            )
            aliases[source_node.name] = source_node.name
            continue

        macro_name = source_node.attr("macro")
        if not isinstance(macro_name, str):
            raise TypeError("CALL requires a string macro attribute")
        definition = registry.lookup(macro_name)
        if len(remapped_inputs) != definition.input_count:
            raise ValueError(
                f"macro {macro_name} requires {definition.input_count} inputs, "
                f"observed {len(remapped_inputs)}"
            )
        calls += 1
        prefix = f"mx{calls}.{source_node.name}"
        argument_map = {f"arg.{index}": value for index, value in enumerate(remapped_inputs)}
        parameter_map: dict[str, str] = {}
        for parameter in definition.parameters:
            target_name = f"{prefix}.p.{parameter.name}"
            if target_name in parameter_names:
                raise ValueError("hygienic macro parameter collision")
            parameter_names.add(target_name)
            parameter_map[parameter.name] = target_name
            expanded_parameters.append(
                ParameterSpec(
                    target_name,
                    parameter.tensor_type,
                    parameter.init,
                    parameter.trainable,
                )
            )
        state_map: dict[str, str] = {}
        for state in definition.states:
            target_name = f"{prefix}.s.{state.name}"
            if target_name in state_names:
                raise ValueError("hygienic macro state collision")
            state_names.add(target_name)
            state_map[state.name] = target_name
            expanded_states.append(StateSlotSpec(target_name, state.tensor_type, state.init))

        local_map: dict[str, str] = {}
        for macro_node in definition.nodes:
            target_node_name = f"{prefix}.n.{macro_node.name}"
            remapped: list[str] = []
            for input_name in macro_node.inputs:
                if input_name in argument_map:
                    remapped.append(argument_map[input_name])
                elif input_name in local_map:
                    remapped.append(local_map[input_name])
                else:
                    raise ValueError(
                        f"macro {macro_name} node {macro_node.name} has a forward/missing input"
                    )
            attr_values = dict(macro_node.attrs)
            if macro_node.op is Op.PARAMETER:
                source_parameter = attr_values.get("parameter")
                if not isinstance(source_parameter, str) or source_parameter not in parameter_map:
                    raise ValueError("macro PARAMETER does not reference a declared parameter")
                attr_values["parameter"] = parameter_map[source_parameter]
            if macro_node.op in {Op.STATE_READ, Op.STATE_WRITE}:
                source_state = attr_values.get("slot")
                if not isinstance(source_state, str) or source_state not in state_map:
                    raise ValueError("macro state node does not reference a declared slot")
                attr_values["slot"] = state_map[source_state]
            expanded_nodes.append(
                Node(
                    target_node_name,
                    macro_node.op,
                    tuple(remapped),
                    tuple(sorted(attr_values.items())),
                )
            )
            local_map[macro_node.name] = target_node_name

        if definition.output in argument_map:
            aliases[source_node.name] = argument_map[definition.output]
        elif definition.output in local_map:
            aliases[source_node.name] = local_map[definition.output]
        else:  # pragma: no cover - guarded in MacroDefinition
            raise AssertionError("validated macro lost its output")

    output = aliases.get(program.output, program.output)
    expanded = Program(
        name=program.name,
        layout=program.layout,
        input_type=program.input_type,
        nodes=tuple(expanded_nodes),
        output=output,
        parameters=tuple(expanded_parameters),
        states=tuple(expanded_states),
    )
    registry_hash = hashlib.sha256(registry.canonical_json().encode("utf-8")).hexdigest()
    return expanded, ExpansionAudit(
        source_program_sha256=program.source_sha256(),
        registry_sha256=registry_hash,
        expanded_program_sha256=expanded.source_sha256(),
        calls_expanded=calls,
        physical_node_count=len(expanded.nodes),
    )


def _argument_index(value: str) -> int:
    try:
        prefix, raw_index = value.split(".", 1)
        if prefix != "arg":
            raise ValueError
        index = int(raw_index)
    except ValueError as error:
        raise ValueError(f"invalid macro argument placeholder: {value!r}") from error
    if index < 0:
        raise ValueError("macro argument index cannot be negative")
    return index
