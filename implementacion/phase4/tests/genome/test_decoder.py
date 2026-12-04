from __future__ import annotations

from dataclasses import replace

import pytest
from neurodev_phase3.controllers.development_heuristic import HeuristicControllerConfig
from neurodev_phase3.homeostasis.constraints import HomeostasisConstraints
from neurodev_phase3.regulation.adaptive_rules import RegulatorConfig

from neurodev_phase4.genome.decoder import decode_genome
from neurodev_phase4.genome.representation import TypedGenome, zero_founder


def test_neutral_genome_decodes_to_phase3() -> None:
    decoded = decode_genome(zero_founder("g0", "l0"))
    assert decoded.development.controller == HeuristicControllerConfig()
    assert decoded.development.homeostasis == HomeostasisConstraints()
    assert decoded.learning.regulator == RegulatorConfig()


def test_decoder_is_deterministic() -> None:
    genome = TypedGenome("g", "l", 0, (0.2,) * 44 + (0.0,) * 20)
    assert decode_genome(genome) == decode_genome(genome)


def test_decoder_respects_bounds() -> None:
    low = decode_genome(TypedGenome("low", "l", 0, (-3.0,) * 64))
    high = decode_genome(TypedGenome("high", "h", 0, (3.0,) * 64))
    assert 0.5 <= low.learning.regulator.minimum_lr_multiplier <= 0.95
    assert 1.05 <= high.learning.regulator.maximum_lr_multiplier <= 2.0
    assert high.development.homeostasis.maximum_width_fraction <= 0.25


def test_gene_blocks_are_isolated() -> None:
    neutral = zero_founder("neutral", "l")
    changed_learning = TypedGenome(
        "learn", "l", 0, (0.0,) * 24 + (1.0,) * 20 + (0.0,) * 20
    )
    base = decode_genome(neutral)
    changed = decode_genome(changed_learning)
    assert changed.learning != base.learning
    assert changed.development == base.development


def test_resource_genes_cannot_change_hard_budget() -> None:
    neutral = decode_genome(zero_founder("neutral", "l"))
    resource = decode_genome(
        TypedGenome("resource", "l", 0, (0.0,) * 52 + (3.0,) * 12)
    )
    assert neutral.resource.hard_parameter_cap == 1_500_000
    assert resource.resource.hard_parameter_cap == 1_500_000
    assert resource.development.homeostasis.hard_parameter_cap == 1_500_000


def test_genome_schema_version_is_checked() -> None:
    genome = replace(zero_founder("g0", "l0"), schema_version="2.0.0")
    with pytest.raises(ValueError, match="schema mismatch"):
        decode_genome(genome)
