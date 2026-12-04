from neurodev_phase4.genome.representation import GenomeBlock
from neurodev_phase4.genome.schema import FROZEN_SCHEMA


def test_all_64_genes_have_names_semantics_and_bounds() -> None:
    assert len(FROZEN_SCHEMA.genes) == 64
    assert all(gene.gene_name and gene.gene_id for gene in FROZEN_SCHEMA.genes)
    assert all(gene.decode_type == "centered_tanh" for gene in FROZEN_SCHEMA.genes)
    assert all(
        gene.decoded_min <= gene.decoded_default <= gene.decoded_max
        for gene in FROZEN_SCHEMA.genes
    )


def test_only_phase4a_blocks_mutate_by_default() -> None:
    enabled = {gene.block for gene in FROZEN_SCHEMA.genes if gene.mutation_enabled}
    assert enabled == {GenomeBlock.DEVELOPMENT, GenomeBlock.LEARN}
