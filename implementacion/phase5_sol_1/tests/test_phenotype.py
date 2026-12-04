from __future__ import annotations

import json

import torch
from neurodev_phase5sol.primitives import PrimitiveLayout

from neurodev_phase5sol1.contracts import SkillKind
from neurodev_phase5sol1.genome import LearnedGenome
from neurodev_phase5sol1.phenotype import (
    FreshPhenotype,
    GenomePhenotypeOrganism,
    ImplantationPlan,
)


def test_zero_regulation_makes_full_implantation_exactly_neutral(batch_factory) -> None:
    torch.manual_seed(37)
    genome = LearnedGenome()
    phenotype = FreshPhenotype(output_dimension=5)
    batch = batch_factory(PrimitiveLayout.SEQUENCE)
    empty = phenotype(batch, genome, ImplantationPlan())
    plan = ImplantationPlan(
        (
            SkillKind.IDENTITY,
            SkillKind.BOTTLENECK_RESIDUAL,
            SkillKind.CAUSAL_CONV1D,
            SkillKind.GLOBAL_ATTENTION,
            SkillKind.CAUSAL_ATTENTION,
            SkillKind.GATED_MEMORY,
        )
    )
    implanted = phenotype(batch, genome, plan)

    assert torch.equal(implanted.hidden, empty.hidden)
    assert torch.equal(implanted.logits, empty.logits)
    assert implanted.next_memory is None
    assert len(implanted.expressions) == len(plan.skills)


def test_active_regulation_changes_phenotype_and_exposes_memory(batch_factory) -> None:
    torch.manual_seed(41)
    genome = LearnedGenome()
    phenotype = FreshPhenotype(output_dimension=3)
    batch = batch_factory(PrimitiveLayout.SEQUENCE)
    baseline = phenotype(batch, genome)
    memory_index = tuple(SkillKind).index(SkillKind.GATED_MEMORY)
    with torch.no_grad():
        genome.regulation[memory_index] = 0.8

    active = phenotype(batch, genome, ImplantationPlan((SkillKind.GATED_MEMORY,)))
    assert not torch.allclose(active.hidden, baseline.hidden)
    assert active.next_memory is not None


def test_fresh_and_heritable_parameters_are_disjoint_and_complete() -> None:
    organism = GenomePhenotypeOrganism(LearnedGenome(), FreshPhenotype(4))
    groups = organism.parameter_groups()
    heritable_ids = {id(parameter) for parameter in groups["heritable"]}
    fresh_ids = {id(parameter) for parameter in groups["fresh"]}
    all_ids = {id(parameter) for parameter in organism.parameters()}

    assert heritable_ids
    assert fresh_ids
    assert not heritable_ids & fresh_ids
    assert all_ids == heritable_ids | fresh_ids
    assert not any(
        fragment in name
        for name in organism.phenotype.state_dict()
        for fragment in ("genome", "library", "genes", "prototypes", "regulation")
    )


def test_heritable_checkpoint_excludes_adapter_and_head() -> None:
    organism = GenomePhenotypeOrganism(LearnedGenome(), FreshPhenotype(6))
    state, manifest = organism.heritable_checkpoint()

    assert state
    assert set(state) == {record.name for record in manifest.tensors}
    assert not any("adapter" in name or "head" in name for name in state)


def test_implantation_plan_round_trip_and_hash() -> None:
    plan = ImplantationPlan((SkillKind.BOTTLENECK_RESIDUAL, SkillKind.GLOBAL_ATTENTION))
    restored = ImplantationPlan.from_dict(json.loads(json.dumps(plan.to_dict(), sort_keys=True)))

    assert restored == plan
    assert restored.sha256() == plan.sha256()


def test_gradients_reach_both_explicit_parameter_partitions(batch_factory) -> None:
    organism = GenomePhenotypeOrganism(LearnedGenome(), FreshPhenotype(2))
    index = tuple(SkillKind).index(SkillKind.BOTTLENECK_RESIDUAL)
    with torch.no_grad():
        organism.genome.regulation[index] = 0.5
    output = organism(
        batch_factory(PrimitiveLayout.SEQUENCE),
        ImplantationPlan((SkillKind.BOTTLENECK_RESIDUAL,)),
    )
    output.logits.square().mean().backward()
    groups = organism.parameter_groups()

    assert any(parameter.grad is not None for parameter in groups["heritable"])
    assert all(parameter.grad is not None for parameter in groups["fresh"])
