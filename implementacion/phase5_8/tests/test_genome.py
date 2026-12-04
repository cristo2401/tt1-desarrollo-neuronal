from __future__ import annotations

import torch

from neurodev_phase58.genome import (
    GenomeKind,
    GenomeSpec,
    HeritableGenome,
    InheritanceComponent,
    inherited_copy,
    parameter_groups,
)


def test_every_genome_starts_neutral_and_trains() -> None:
    observations = torch.randn(5, 24, 16)
    targets = torch.tensor([0, 1, 0, 1, 1])
    for kind in GenomeKind:
        genome = HeritableGenome(GenomeSpec(kind))
        output = genome(observations)
        assert output.logits.shape == (5, 2)
        assert torch.equal(output.logits, torch.zeros_like(output.logits))
        if genome.parameter_count:
            loss = torch.nn.functional.cross_entropy(output.logits, targets)
            loss.backward()  # type: ignore[no-untyped-call]
            assert any(parameter.grad is not None for parameter in genome.parameters())


def test_full_and_reset_inheritance_are_causally_distinct() -> None:
    torch.manual_seed(4)
    spec = GenomeSpec(GenomeKind.ATTENTION_RESIDUAL, rank=4, slots=4)
    source = HeritableGenome(spec)
    with torch.no_grad():
        assert source.head is not None
        source.head.weight.fill_(0.25)
    full = inherited_copy(
        source, InheritanceComponent.FULL, seed=9, device=torch.device("cpu")
    )
    reset = inherited_copy(
        source, InheritanceComponent.RESET, seed=9, device=torch.device("cpu")
    )
    observations = torch.randn(3, 24, 16)
    assert torch.allclose(source(observations).logits, full(observations).logits)
    assert torch.equal(reset(observations).logits, torch.zeros(3, 2))


def test_component_inheritance_and_parameter_audit() -> None:
    genome = HeritableGenome(
        GenomeSpec(GenomeKind.ATTENTION_RESIDUAL, rank=8, slots=8)
    )
    groups = parameter_groups(genome)
    assert groups["attention"] > 0
    assert groups["residual"] > 0
    assert groups["head"] > 0
    attention = inherited_copy(
        genome,
        InheritanceComponent.ATTENTION_ONLY,
        seed=12,
        device=torch.device("cpu"),
    )
    source_state = genome.state_dict()
    inherited_state = attention.state_dict()
    assert torch.equal(
        source_state["encoder.memory_slots"], inherited_state["encoder.memory_slots"]
    )
    assert not torch.equal(
        source_state["encoder.residual_up.weight"],
        inherited_state["encoder.residual_up.weight"],
    )
