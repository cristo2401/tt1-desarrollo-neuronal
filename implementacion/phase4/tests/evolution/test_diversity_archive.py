from __future__ import annotations

from conftest import make_descriptor, make_evaluation

from neurodev_phase4.evolution.archive import QDArchive
from neurodev_phase4.evolution.diversity import (
    effective_lineage_count,
    genotype_diversity,
    phenotype_diversity,
)
from neurodev_phase4.genome.representation import TypedGenome


def test_genotype_diversity() -> None:
    genomes = (
        TypedGenome("a", "la", 0, (0.0,) * 64),
        TypedGenome("b", "lb", 0, (1.0,) * 64),
    )
    assert genotype_diversity(genomes) == 1.0


def test_phenotype_diversity() -> None:
    assert phenotype_diversity((make_descriptor(0.0), make_descriptor(1.0))) > 0


def test_effective_lineage_count() -> None:
    genomes = tuple(
        TypedGenome(f"g{i}", "a" if i < 3 else "b", 0, (0.0,) * 64)
        for i in range(4)
    )
    assert effective_lineage_count(genomes) == 1.6


def test_qd_archive_replacement() -> None:
    archive = QDArchive(3)
    weak = make_evaluation("weak", 0, 0.2, descriptor_value=0.2)
    strong = make_evaluation("strong", 0, 0.8, descriptor_value=0.2)
    assert archive.update(weak) == "QD_CELL_CREATED"
    assert archive.update(strong) == "QD_CELL_REPLACED"
    assert next(iter(archive.cells.values())).genome_id == "strong"
