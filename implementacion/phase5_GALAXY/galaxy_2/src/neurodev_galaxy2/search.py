"""Non-neural search policies with auditable parent and mutation probabilities."""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass

import torch

from .contracts import CausalMetrics, JsonValue, SearchMethod, SearchStratum
from .generation import (
    MutationTrace,
    ProgramGenome,
    enumerated_genome,
    mutate_genome,
    random_genome,
    random_genome_probability,
)
from .r2_api import Layout


@dataclass(frozen=True, slots=True)
class FunctionalDescriptor:
    interaction_span: float
    behavior_axis: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.interaction_span <= 1.0:
            raise ValueError("interaction span must be normalized")
        if not 0.0 <= self.behavior_axis <= 1.0:
            raise ValueError("behavior descriptor must be normalized")


@dataclass(frozen=True, slots=True)
class DescriptorGrid:
    x_edges: tuple[float, ...]
    y_edges: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.x_edges) != 9 or len(self.y_edges) != 9:
            raise ValueError("GALAXY.2 functional grids must be 8x8")
        for edges in (self.x_edges, self.y_edges):
            if edges[0] != 0.0 or edges[-1] != 1.0:
                raise ValueError("descriptor edges must cover [0, 1]")
            if any(left >= right for left, right in itertools.pairwise(edges)):
                raise ValueError("descriptor edges must be strictly increasing")

    def cell(self, descriptor: FunctionalDescriptor) -> tuple[int, int]:
        return (
            _bin(descriptor.interaction_span, self.x_edges),
            _bin(descriptor.behavior_axis, self.y_edges),
        )

    @classmethod
    def uniform(cls) -> DescriptorGrid:
        edges = tuple(index / 8.0 for index in range(9))
        return cls(edges, edges)


@dataclass(frozen=True, slots=True)
class ProposedGenome:
    genome: ProgramGenome
    parent_sha256: str | None
    trace: MutationTrace | None
    proposal_index: int
    policy_probability: float
    exploration: bool


@dataclass(frozen=True, slots=True)
class SearchObservation:
    canonical_sha256: str
    genome: ProgramGenome
    metrics: CausalMetrics
    descriptor: FunctionalDescriptor
    birth: int


class SearchPolicy:
    def __init__(
        self,
        method: SearchMethod,
        *,
        seed: int,
        layout: Layout,
        stratum: SearchStratum,
        grid: DescriptorGrid | None = None,
        population_size: int = 64,
        tournament_size: int = 16,
    ) -> None:
        if seed < 0 or population_size < 2 or tournament_size < 2:
            raise ValueError("invalid search policy configuration")
        if tournament_size > population_size:
            raise ValueError("tournament cannot exceed population")
        self.method = method
        self.seed = seed
        self.layout = layout
        self.stratum = stratum
        self.grid = DescriptorGrid.uniform() if grid is None else grid
        self.population_size = population_size
        self.tournament_size = tournament_size
        self.generator = torch.Generator().manual_seed(seed)
        self.proposals = 0
        self.births = 0
        self.enumeration_index = 0
        self.observations: list[SearchObservation] = []
        self.cells: dict[tuple[int, int], SearchObservation] = {}

    def propose(self) -> ProposedGenome:
        index = self.proposals
        self.proposals += 1
        if self.method is SearchMethod.ENUMERATIVE_P0:
            genome = enumerated_genome(
                self.enumeration_index,
                layout=self.layout,
                stratum=self.stratum,
            )
            self.enumeration_index += 1
            return ProposedGenome(genome, None, None, index, 1.0, False)
        if self.method is SearchMethod.UNIFORM_RANDOM_P0 or not self.observations:
            genome = random_genome(self.generator, layout=self.layout, stratum=self.stratum)
            return ProposedGenome(
                genome,
                None,
                None,
                index,
                random_genome_probability(genome),
                True,
            )
        explore = self.method in {
            SearchMethod.AGING_EVOLUTION,
            SearchMethod.MAP_ELITES,
            SearchMethod.MAP_DESCRIPTOR_CONTROL,
        } and _bernoulli(self.generator, 0.20)
        if explore:
            genome = random_genome(self.generator, layout=self.layout, stratum=self.stratum)
            return ProposedGenome(
                genome,
                None,
                None,
                index,
                0.20 * random_genome_probability(genome),
                True,
            )
        parent, parent_probability = self._parent()
        genome, trace = mutate_genome(parent.genome, self.generator)
        route_probability = 1.0
        if self.method in {
            SearchMethod.AGING_EVOLUTION,
            SearchMethod.MAP_ELITES,
            SearchMethod.MAP_DESCRIPTOR_CONTROL,
        }:
            route_probability = 0.80
        trace_probability = trace.probability
        trace = MutationTrace(
            trace.family,
            trace.index,
            trace.before,
            trace.after,
            type(trace_probability)(
                parent=parent_probability,
                mutation_family=trace_probability.mutation_family,
                opcode=trace_probability.opcode,
                inputs=trace_probability.inputs,
                attributes=trace_probability.attributes,
            ),
        )
        policy_probability = route_probability * trace.probability.joint
        return ProposedGenome(
            genome,
            parent.canonical_sha256,
            trace,
            index,
            policy_probability,
            False,
        )

    def observe(
        self,
        canonical_sha256: str,
        genome: ProgramGenome,
        metrics: CausalMetrics,
        descriptor: FunctionalDescriptor,
    ) -> SearchObservation:
        self.births += 1
        observation = SearchObservation(
            canonical_sha256,
            genome,
            metrics,
            descriptor,
            self.births,
        )
        self.observations.append(observation)
        if len(self.observations) > self.population_size:
            self.observations = self.observations[-self.population_size :]
        cell = self._cell(observation)
        incumbent = self.cells.get(cell)
        if incumbent is None or _better(observation, incumbent):
            self.cells[cell] = observation
        return observation

    def state_dict(self) -> dict[str, JsonValue]:
        return {
            "schema": "phase5-galaxy2-search-policy-state-v1",
            "method": self.method.value,
            "seed": self.seed,
            "layout": self.layout.value,
            "stratum": self.stratum.value,
            "population_size": self.population_size,
            "tournament_size": self.tournament_size,
            "proposals": self.proposals,
            "births": self.births,
            "enumeration_index": self.enumeration_index,
            "generator_state": self.generator.get_state().tolist(),
            "population": [_observation_dict(item) for item in self.observations],
            "cells": [
                {"x": cell[0], "y": cell[1], "observation": _observation_dict(item)}
                for cell, item in sorted(self.cells.items())
            ],
        }

    def _parent(self) -> tuple[SearchObservation, float]:
        if self.method is SearchMethod.RANDOM_MUTATION_WALK:
            parent = self.observations[-1]
            return parent, 1.0
        if self.method is SearchMethod.AGING_EVOLUTION:
            count = min(self.tournament_size, len(self.observations))
            order = torch.randperm(len(self.observations), generator=self.generator)[:count]
            contestants = [self.observations[int(index.item())] for index in order]
            parent = max(contestants, key=_quality_key)
            ranked = sorted(self.observations, key=_quality_key, reverse=True)
            rank = ranked.index(parent)
            lower = len(ranked) - rank - 1
            probability = (
                math.comb(lower, count - 1) / math.comb(len(ranked), count)
                if lower >= count - 1
                else 0.0
            )
            return parent, probability
        if self.method in {SearchMethod.MAP_ELITES, SearchMethod.MAP_DESCRIPTOR_CONTROL}:
            cells = sorted(self.cells)
            if not cells:
                raise RuntimeError("MAP-Elites has no occupied cells")
            cell = cells[_randint(self.generator, len(cells))]
            return self.cells[cell], 1.0 / len(cells)
        parent = self.observations[_randint(self.generator, len(self.observations))]
        return parent, 1.0 / len(self.observations)

    def _cell(self, observation: SearchObservation) -> tuple[int, int]:
        if self.method is SearchMethod.MAP_DESCRIPTOR_CONTROL:
            digest = bytes.fromhex(observation.canonical_sha256)
            return digest[0] % 8, digest[1] % 8
        return self.grid.cell(observation.descriptor)


def _observation_dict(item: SearchObservation) -> dict[str, JsonValue]:
    return {
        "canonical_sha256": item.canonical_sha256,
        "genome": item.genome.to_dict(),
        "metrics": item.metrics.to_dict(),
        "descriptor": {
            "interaction_span": item.descriptor.interaction_span,
            "behavior_axis": item.descriptor.behavior_axis,
        },
        "birth": item.birth,
    }


def _quality_key(item: SearchObservation) -> tuple[float, int, str]:
    quality = item.metrics.quality if item.metrics.qualified else float("-inf")
    return quality, -item.metrics.forward_macs_per_example, item.canonical_sha256


def _better(candidate: SearchObservation, incumbent: SearchObservation) -> bool:
    return _quality_key(candidate) > _quality_key(incumbent)


def _bin(value: float, edges: tuple[float, ...]) -> int:
    if value == 1.0:
        return len(edges) - 2
    for index, (left, right) in enumerate(itertools.pairwise(edges)):
        if left <= value < right:
            return index
    raise ValueError("descriptor fell outside grid")


def _bernoulli(generator: torch.Generator, probability: float) -> bool:
    return bool(torch.rand((), generator=generator).item() < probability)


def _randint(generator: torch.Generator, upper: int) -> int:
    return int(torch.randint(upper, (), generator=generator).item())


def descriptor_control_sha256(canonical_sha256: str) -> str:
    return hashlib.sha256(("GALAXY2_DESCRIPTOR_CONTROL:" + canonical_sha256).encode()).hexdigest()
