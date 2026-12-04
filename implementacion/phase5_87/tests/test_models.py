from __future__ import annotations

from pathlib import Path

import torch
from neurodev_phase58.genome import GenomeKind, GenomeSpec, HeritableGenome

from neurodev_phase587.models import Condition, FamilySpec, initialize_organism


def _source(path: Path) -> None:
    genome = HeritableGenome(GenomeSpec(GenomeKind.ATTENTION_RESIDUAL, rank=8, slots=8))
    torch.save({"genome_state_dict": genome.state_dict()}, path)


def test_canonical_genetic_tokens_survive_body_reinitialization(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    _source(source)
    specs = [FamilySpec("text20", 17, 5, "text")]
    first = initialize_organism(
        specs, Condition.CANONICAL_COMPARTMENTAL, source, 1, torch.device("cpu")
    )
    second = initialize_organism(
        specs, Condition.CANONICAL_COMPARTMENTAL, source, 2, torch.device("cpu")
    )
    values = torch.randn(3, 17)
    first_tokens = first.canonicalizers["text20"](values)
    second_tokens = second.canonicalizers["text20"](values)
    assert torch.equal(first_tokens, second_tokens)
    assert not torch.equal(first.adapters["text20"].weight, second.adapters["text20"].weight)


def test_domain_compartments_share_vision_and_preserve_shapes(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    _source(source)
    specs = [
        FamilySpec("k49lt", 11, 7, "vision"),
        FamilySpec("cifar100", 13, 9, "vision"),
    ]
    model = initialize_organism(
        specs, Condition.CANONICAL_COMPARTMENTAL, source, 3, torch.device("cpu")
    )
    first, gene = model("k49lt", torch.randn(4, 11))
    second, _ = model("cifar100", torch.randn(4, 13))
    assert first.shape == (4, 7)
    assert second.shape == (4, 9)
    assert gene is not None
    assert model.genome is not None and set(model.genome.compartments) == {
        "language",
        "temporal",
        "vision",
        "rl",
    }
