from __future__ import annotations

import random

from neurodev_phase4.genome.decoder import decode_genome
from neurodev_phase4.genome.representation import zero_founder

from neurodev_phase5.genome.decoder import decode_genome_v2
from neurodev_phase5.genome.operators import mutate_genome_v2
from neurodev_phase5.genome.representation import GenomeV2, neutral_genome_v2
from neurodev_phase5.genome.schema_v2 import FROZEN_SCHEMA_V2


def test_genome_v2_is_append_only_and_neutral() -> None:
    phase4 = zero_founder("p4", "lineage")
    genome = GenomeV2.from_phase4(phase4)
    assert genome.previous_values == phase4.values
    assert genome.module_values == (0.0,) * 8
    assert genome.route_values == (0.0,) * 8
    assert decode_genome_v2(genome).phase4 == decode_genome(phase4)
    assert FROZEN_SCHEMA_V2.dimensions == 80


def test_genome_v2_roundtrip_and_hash() -> None:
    genome = neutral_genome_v2()
    assert GenomeV2.from_dict(genome.to_dict()) == genome
    assert len(genome.genome_hash) == 64


def test_genome_v2_mutation_uses_small_old_and_larger_new_sigma() -> None:
    parent = neutral_genome_v2()
    child, report = mutate_genome_v2(parent, "child", 1, random.Random(5))
    assert child.parent_ids == (parent.genome_id,)
    assert report.sigma_old == 0.03
    assert report.sigma_new == 0.12
    assert report.old_genes_changed == 64
    assert report.new_genes_changed == 16
    assert parent.values == (0.0,) * 80
