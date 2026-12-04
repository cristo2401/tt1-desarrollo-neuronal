from __future__ import annotations

from pathlib import Path

import torch
from neurodev_phase58.genome import GenomeKind, GenomeSpec, HeritableGenome

from neurodev_phase586.models import Condition, CrossFamilyOrganism, FamilySpec, initialize_organism


def _source(path: Path) -> None:
    genome = HeritableGenome(GenomeSpec(GenomeKind.ATTENTION_RESIDUAL, rank=8, slots=8))
    torch.save({"genome_state_dict": genome.state_dict()}, path)


def test_incompatible_interfaces_share_latent_genome(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    _source(source)
    specs = [
        FamilySpec("text", 17, 5, "text"),
        FamilySpec("game", 4, 2, "reinforcement_learning"),
    ]
    model = initialize_organism(
        specs, Condition.FULL_INHERITED_DUAL, source, 7, torch.device("cpu")
    )
    text, gene = model("text", torch.randn(3, 17))
    game, _ = model("game", torch.randn(3, 4))
    assert text.shape == (3, 5)
    assert game.shape == (3, 2)
    assert gene is not None and gene.shape == (3, 5)
    assert model.genome_parameters > 0


def test_capacity_control_has_no_genome_and_can_grow() -> None:
    specs = [FamilySpec("x", 7, 3, "toy")]
    model = CrossFamilyOrganism(specs, Condition.CAPACITY_MATCHED_BODY)
    assert model.genome is None
    assert model.active_branches == 1
    before = model.active_parameters
    model.add_branch(8)
    assert model.active_parameters > before
