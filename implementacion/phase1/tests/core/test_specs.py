from dataclasses import replace

import pytest
import torch

from neurodev.core.specs import OrganismSpec, StructuralAction
from neurodev.models.cnn import build_cnn_seed_architecture
from neurodev.models.factory import build_model, count_parameters
from neurodev.models.mlp import build_mlp_architecture


@pytest.mark.parametrize(
    ("variant", "expected_parameters"),
    [("small", 109_386), ("large", 535_818)],
)
def test_canonical_architectures_have_expected_parameter_counts(
    variant: str, expected_parameters: int
) -> None:
    spec = build_mlp_architecture(variant)
    model = build_model(spec)
    assert count_parameters(model) == expected_parameters
    assert {name for name, _ in model.named_parameters()} == {
        name for module in spec.modules for name in module.parameter_names
    }


def test_architecture_hash_is_deterministic_and_sensitive() -> None:
    first = build_mlp_architecture("small")
    second = build_mlp_architecture("small")
    large = build_mlp_architecture("large")
    assert first.architecture_hash == second.architecture_hash
    assert first.architecture_hash != large.architecture_hash


def test_phase1_rejects_non_noop_action() -> None:
    spec = build_mlp_architecture("small")
    with pytest.raises(ValueError, match="NOOP"):
        replace(spec, structural_action="GROW")


def test_phase1_organism_contract_rejects_non_null_genome() -> None:
    with pytest.raises(ValueError, match="NullGenome"):
        OrganismSpec(
            organism_id="org_test",
            architecture=build_mlp_architecture("small"),
            genome_kind="MutableGenome",
        )


def test_structural_action_enum_has_only_noop() -> None:
    assert tuple(StructuralAction) == (StructuralAction.NOOP,)


def test_cnn_seed_matches_roadmap_and_parameter_budget() -> None:
    spec = build_cnn_seed_architecture()
    model = build_model(spec)
    assert count_parameters(model) == 1_199_882
    output = model(torch.zeros((2, 1, 28, 28)))
    assert output.shape == (2, 10)
    assert count_parameters(model) < 1_500_000
