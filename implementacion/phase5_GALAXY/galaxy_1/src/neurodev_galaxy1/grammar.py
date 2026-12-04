"""Bounded grammar sampler and valid structural mutations for GALAXY.1."""

from __future__ import annotations

import random
from dataclasses import dataclass

from neurodev_phase5sol.primitives import PrimitiveLayout

from .dsl import GraphNode, GraphOp, ProgramBudget, ProgramSpec, attrs


@dataclass(frozen=True, slots=True)
class PopulationAudit:
    requested: int
    generated: int
    unique_structures: int
    validation_failures: int
    maximum_nodes_observed: int
    maximum_parameters_observed: int

    def to_dict(self) -> dict[str, int]:
        return {
            "requested": self.requested,
            "generated": self.generated,
            "unique_structures": self.unique_structures,
            "validation_failures": self.validation_failures,
            "maximum_nodes_observed": self.maximum_nodes_observed,
            "maximum_parameters_observed": self.maximum_parameters_observed,
        }


def sample_program(layout: PrimitiveLayout, *, seed: int, budget: ProgramBudget) -> ProgramSpec:
    """Generate a valid residual DAG without semantic task labels."""

    generator = random.Random(seed)
    nodes: list[GraphNode] = [
        GraphNode("input", GraphOp.INPUT),
        GraphNode("norm", GraphOp.NORM, ("input",)),
    ]
    branches: list[str] = []
    branch_count = generator.randint(1, 3)
    for branch in range(branch_count):
        source = "norm"
        if layout is PrimitiveLayout.SEQUENCE and generator.random() < 0.75:
            shift = f"shift_{branch}"
            nodes.append(
                GraphNode(shift, GraphOp.SHIFT, (source,), attrs(dt=generator.choice((-2, -1, 0))))
            )
            source = shift
        elif layout is PrimitiveLayout.GRID and generator.random() < 0.75:
            shift = f"shift_{branch}"
            nodes.append(
                GraphNode(
                    shift,
                    GraphOp.SHIFT,
                    (source,),
                    attrs(dx=generator.randint(-1, 1), dy=generator.randint(-1, 1)),
                )
            )
            source = shift
        project = f"project_{branch}"
        nodes.append(
            GraphNode(project, GraphOp.PROJECT, (source,), attrs(bias=True, out_width=48))
        )
        activation = f"activation_{branch}"
        nodes.append(
            GraphNode(
                activation,
                generator.choice((GraphOp.GELU, GraphOp.TANH, GraphOp.SIGMOID)),
                (project,),
            )
        )
        branches.append(activation)
    output = branches[0]
    for index, branch_name in enumerate(branches[1:], start=1):
        name = f"merge_{index}"
        nodes.append(GraphNode(name, GraphOp.ADD, (output, branch_name)))
        output = name
    nodes.append(GraphNode("output", GraphOp.PROJECT, (output,), attrs(bias=True, out_width=48)))
    program = ProgramSpec(
        name=f"GRAMMAR_{layout.name}_{seed}",
        layout=layout,
        nodes=tuple(nodes),
        output="output",
    )
    program.validate(budget)
    return program


def sample_population(
    layout: PrimitiveLayout,
    *,
    count: int,
    seed: int,
    budget: ProgramBudget,
) -> tuple[tuple[ProgramSpec, ...], PopulationAudit]:
    if count < 1:
        raise ValueError("population count must be positive")
    programs: list[ProgramSpec] = []
    failures = 0
    maximum_nodes = 0
    maximum_parameters = 0
    for index in range(count):
        try:
            program = sample_program(layout, seed=seed + 104_729 * index, budget=budget)
            audit = program.validate(budget)
        except (TypeError, ValueError):
            failures += 1
            continue
        programs.append(program)
        maximum_nodes = max(maximum_nodes, audit.node_count)
        maximum_parameters = max(maximum_parameters, audit.parameter_count)
    unique = len({program.sha256() for program in programs})
    return tuple(programs), PopulationAudit(
        requested=count,
        generated=len(programs),
        unique_structures=unique,
        validation_failures=failures,
        maximum_nodes_observed=maximum_nodes,
        maximum_parameters_observed=maximum_parameters,
    )
