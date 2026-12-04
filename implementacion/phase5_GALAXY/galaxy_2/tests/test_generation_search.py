from __future__ import annotations

import pytest
import torch

from neurodev_galaxy2.contracts import CausalMetrics, SearchMethod, SearchStratum
from neurodev_galaxy2.generation import (
    Gene,
    GeneKind,
    ProgramGenome,
    mutate_genome,
    random_genome,
)
from neurodev_galaxy2.r2_api import Layout, verify_program
from neurodev_galaxy2.search import FunctionalDescriptor, SearchPolicy


def test_generated_programs_verify_in_every_layout_and_stratum() -> None:
    generator = torch.Generator().manual_seed(17)
    for layout in Layout:
        for stratum in SearchStratum:
            for _ in range(12):
                genome = random_genome(generator, layout=layout, stratum=stratum, maximum_genes=5)
                verified = verify_program(genome.to_program())
                assert verified.output_type == verified.physical_program.input_type
                assert not any(node.op.value == "CALL" for node in verified.physical_program.nodes)


def test_state_is_explicit_and_stateless_rejects_state_gene() -> None:
    genome = ProgramGenome(
        Layout.SEQUENCE,
        SearchStratum.CROSS_CALL_STATE,
        (Gene(GeneKind.ADD_STATE), Gene(GeneKind.TANH)),
    )
    verified = verify_program(genome.to_program())
    assert verified.cost.persistent_state_bytes_per_example == 48 * 4
    with pytest.raises(ValueError, match="stateless"):
        ProgramGenome(Layout.SET, SearchStratum.STATELESS, (Gene(GeneKind.ADD_STATE),))


def test_mutation_is_deterministic_and_single_step() -> None:
    parent = ProgramGenome(Layout.GRID, SearchStratum.STATELESS, (Gene(GeneKind.RELU),))
    left, trace_left = mutate_genome(parent, torch.Generator().manual_seed(21))
    right, trace_right = mutate_genome(parent, torch.Generator().manual_seed(21))
    assert left == right
    assert trace_left == trace_right
    assert trace_left.probability.joint > 0.0


def test_search_policies_are_reproducible_and_map_is_bounded() -> None:
    policies = [
        SearchPolicy(method, seed=33, layout=Layout.SET, stratum=SearchStratum.STATELESS)
        for method in SearchMethod
    ]
    metrics = CausalMetrics(0.1, 0.1, None, None, None, None, 0, 0, 0)
    for policy in policies:
        first = policy.propose()
        sha = verify_program(first.genome.to_program()).program_sha256
        policy.observe(sha, first.genome, metrics, FunctionalDescriptor(0.2, 0.3))
        second = policy.propose()
        assert second.proposal_index == 1
        assert 0.0 < second.policy_probability <= 1.0
        assert all(0 <= value <= 7 for value in next(iter(policy.cells)))
