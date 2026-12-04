"""GenomeSchema v2 append-only: conserva los 64 genes P4 y agrega 16 genes tipados."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Phase5GeneDefinition:
    gene_id: str
    gene_name: str
    block: str
    raw_index: int
    decoded_default: float
    decoded_min: float
    decoded_max: float
    scale: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_id": self.gene_id,
            "gene_name": self.gene_name,
            "block": self.block,
            "raw_index": self.raw_index,
            "decoded_default": self.decoded_default,
            "decoded_min": self.decoded_min,
            "decoded_max": self.decoded_max,
            "scale": self.scale,
        }


@dataclass(frozen=True, slots=True)
class GenomeSchemaV2:
    schema_version: str
    previous_dimensions: int
    new_genes: tuple[Phase5GeneDefinition, ...]

    def __post_init__(self) -> None:
        if self.previous_dimensions != 64 or len(self.new_genes) != 16:
            raise ValueError("GenomeSchema v2 must be a 64+16 append-only extension")
        if tuple(gene.raw_index for gene in self.new_genes) != tuple(range(64, 80)):
            raise ValueError("new gene indices must occupy 64..79")
        if len({gene.gene_name for gene in self.new_genes}) != 16:
            raise ValueError("new gene names must be unique")

    @property
    def dimensions(self) -> int:
        return self.previous_dimensions + len(self.new_genes)

    def gene(self, name: str) -> Phase5GeneDefinition:
        for gene in self.new_genes:
            if gene.gene_name == name:
                return gene
        raise KeyError(name)


def _gene(
    index: int,
    name: str,
    block: str,
    default: float,
    minimum: float,
    maximum: float,
) -> Phase5GeneDefinition:
    scale = min(default - minimum, maximum - default)
    if scale <= 0:
        scale = max(default - minimum, maximum - default)
    return Phase5GeneDefinition(
        f"gene-{index:02d}-{name}",
        name,
        block,
        index,
        default,
        minimum,
        maximum,
        scale,
    )


def frozen_schema_v2() -> GenomeSchemaV2:
    module_genes = (
        ("local_processing_bias", 0.0, -1.0, 1.0),
        ("temporal_memory_bias", 0.0, -1.0, 1.0),
        ("long_range_relation_bias", 0.0, -1.0, 1.0),
        ("residual_reuse_bias", 0.0, -1.0, 1.0),
        ("branching_bias", 0.0, -1.0, 1.0),
        ("trial_module_size", 16.0, 4.0, 32.0),
        ("module_cost_aversion", 0.5, 0.0, 1.0),
        ("specialization_bias", 0.0, -1.0, 1.0),
    )
    route_genes = (
        ("route_temperature", 1.5, 0.5, 3.0),
        ("route_sparsity_pressure", 0.25, 0.0, 1.0),
        ("route_novelty_sensitivity", 0.5, 0.0, 1.5),
        ("route_uncertainty_sensitivity", 0.5, 0.0, 1.5),
        ("route_switching_cost", 0.1, 0.0, 1.0),
        ("route_reuse_bias", 0.5, 0.0, 1.0),
        ("route_balance_strength", 0.05, 0.0, 0.5),
        ("route_persistence", 0.5, 0.0, 1.0),
    )
    genes = tuple(
        _gene(64 + index, name, "module", default, minimum, maximum)
        for index, (name, default, minimum, maximum) in enumerate(module_genes)
    ) + tuple(
        _gene(72 + index, name, "route", default, minimum, maximum)
        for index, (name, default, minimum, maximum) in enumerate(route_genes)
    )
    return GenomeSchemaV2("2.0.0", 64, genes)


FROZEN_SCHEMA_V2 = frozen_schema_v2()
