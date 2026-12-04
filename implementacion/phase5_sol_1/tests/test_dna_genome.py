from __future__ import annotations

import dataclasses
import json

import pytest
import torch
from neurodev_phase5sol.primitives import PrimitiveLayout

from neurodev_phase5sol1.contracts import SkillABI, SkillKind
from neurodev_phase5sol1.dna import StructuralDNA
from neurodev_phase5sol1.genome import HeritableManifest, LearnedGenome


def test_structural_dna_round_trip_hash_and_strict_schema() -> None:
    dna = StructuralDNA.reference()
    restored = StructuralDNA.from_dict(json.loads(dna.canonical_json()))

    assert restored == dna
    assert restored.sha256() == dna.sha256()
    changed = dataclasses.replace(dna, gene_dimension=dna.gene_dimension + 1)
    assert changed.sha256() != dna.sha256()

    payload = dna.to_dict()
    payload["extra"] = 1
    with pytest.raises(ValueError, match="keys mismatch"):
        StructuralDNA.from_dict(payload)


def test_structural_dna_rejects_noncausal_sequence_plan(batch_factory) -> None:
    dna = dataclasses.replace(StructuralDNA.reference(), require_causal_sequence=True)
    sequence = batch_factory(PrimitiveLayout.SEQUENCE)

    dna.assert_plan(
        (
            SkillKind.IDENTITY,
            SkillKind.BOTTLENECK_RESIDUAL,
            SkillKind.CAUSAL_CONV1D,
            SkillKind.CAUSAL_ATTENTION,
            SkillKind.GATED_MEMORY,
        ),
        sequence,
    )
    with pytest.raises(ValueError, match="causal"):
        dna.assert_plan((SkillKind.GLOBAL_ATTENTION,), sequence)


def test_initial_genome_expression_is_exactly_neutral_but_regulation_learns(
    batch_factory,
) -> None:
    torch.manual_seed(23)
    genome = LearnedGenome()
    batch = batch_factory(PrimitiveLayout.SEQUENCE)
    expression = genome.express(SkillKind.BOTTLENECK_RESIDUAL, batch)

    assert torch.equal(expression.expressed_delta, torch.zeros_like(expression.expressed_delta))
    objective = (expression.expressed_delta * expression.modulated_delta.detach()).sum()
    objective.backward()
    index = tuple(SkillKind).index(SkillKind.BOTTLENECK_RESIDUAL)
    assert genome.regulation.grad is not None
    assert genome.regulation.grad[index].abs() > 0


def test_identity_stays_neutral_even_if_its_regulator_changes(batch_factory) -> None:
    genome = LearnedGenome()
    index = tuple(SkillKind).index(SkillKind.IDENTITY)
    with torch.no_grad():
        genome.regulation[index] = 4.0
    batch = batch_factory(PrimitiveLayout.GRID)

    expression = genome.express(SkillKind.IDENTITY, batch)
    assert torch.equal(expression.expressed_delta, torch.zeros_like(expression.expressed_delta))


def test_active_memory_expression_trains_genes_modules_and_prototypes(batch_factory) -> None:
    torch.manual_seed(29)
    genome = LearnedGenome()
    index = tuple(SkillKind).index(SkillKind.GATED_MEMORY)
    with torch.no_grad():
        genome.regulation[index] = 0.5
    batch = batch_factory(PrimitiveLayout.SEQUENCE)

    expression = genome.express(SkillKind.GATED_MEMORY, batch)
    expression.expressed_delta.square().mean().backward()

    assert genome.prototypes.grad is not None
    assert torch.count_nonzero(genome.prototypes.grad) > 0
    assert genome.genes.grad is not None
    assert torch.count_nonzero(genome.genes.grad[index]) > 0
    assert (
        genome.library.modules_by_kind[SkillKind.GATED_MEMORY.value].query.weight.grad is not None
    )


def test_heritable_manifest_round_trip_and_loader_are_strict() -> None:
    torch.manual_seed(31)
    source = LearnedGenome()
    state = source.heritable_state_dict()
    manifest = source.heritable_manifest()
    restored_manifest = HeritableManifest.from_dict(manifest.to_dict())
    target = LearnedGenome()

    target.load_heritable(state, restored_manifest)
    for name, expected in state.items():
        assert torch.equal(target.state_dict()[name], expected)

    tampered = {name: tensor.clone() for name, tensor in state.items()}
    tampered["regulation"][0] = 1.0
    with pytest.raises(ValueError, match="manifest mismatch"):
        target.load_heritable(tampered, manifest)


def test_heritable_payload_has_no_fresh_or_environment_specific_state() -> None:
    genome = LearnedGenome()
    state = genome.heritable_state_dict()
    manifest = genome.heritable_manifest()
    names = tuple(state)
    encoded = json.dumps(
        {
            "dna": genome.dna.to_dict(),
            "manifest": manifest.to_dict(),
        },
        sort_keys=True,
    ).casefold()

    assert "genes" in names
    assert "prototypes" in names
    assert "regulation" in names
    assert any(name.startswith("library.") for name in names)
    assert not any("adapter" in name or "head" in name for name in names)
    for forbidden in ("dataset", "task", "family", "interface", "sample"):
        assert forbidden not in encoded


def test_checkpoint_rejects_different_structural_dna() -> None:
    source = LearnedGenome()
    manifest = source.heritable_manifest()
    altered_dna = StructuralDNA(
        abi=SkillABI.reference(),
        allowed_skills=tuple(SkillKind),
        maximum_implants=len(SkillKind),
        memory_prototypes=9,
        gene_dimension=16,
    )
    target = LearnedGenome(altered_dna)
    with pytest.raises(ValueError, match="StructuralDNA mismatch"):
        target.load_heritable(source.heritable_state_dict(), manifest)


def test_checkpoint_rejects_tensor_dtype_casts() -> None:
    source = LearnedGenome().double()
    state, manifest = source.export_heritable()
    target = LearnedGenome()

    with pytest.raises(ValueError, match="tensor schema mismatch"):
        target.load_heritable(state, manifest)
