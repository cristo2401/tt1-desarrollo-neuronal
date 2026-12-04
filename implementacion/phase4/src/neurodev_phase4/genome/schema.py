"""Esquema explícito y versionado para cada una de las 64 dimensiones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from neurodev_phase4.genome.representation import BLOCK_SLICES, GenomeBlock


@dataclass(frozen=True, slots=True)
class GeneDefinition:
    gene_id: str
    gene_name: str
    block: GenomeBlock
    subpolicy: str
    raw_index: int
    default_raw: float
    lower_raw: float
    upper_raw: float
    decode_type: str
    decoded_default: float
    decoded_min: float
    decoded_max: float
    scale: float
    mutation_enabled: bool
    mutation_sigma: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_id": self.gene_id,
            "gene_name": self.gene_name,
            "block": self.block.value,
            "subpolicy": self.subpolicy,
            "raw_index": self.raw_index,
            "default_raw": self.default_raw,
            "lower_raw": self.lower_raw,
            "upper_raw": self.upper_raw,
            "decode_type": self.decode_type,
            "decoded_default": self.decoded_default,
            "decoded_min": self.decoded_min,
            "decoded_max": self.decoded_max,
            "scale": self.scale,
            "mutation_enabled": self.mutation_enabled,
            "mutation_sigma": self.mutation_sigma,
        }


@dataclass(frozen=True, slots=True)
class GenomeSchema:
    genome_schema_version: str
    genes: tuple[GeneDefinition, ...]

    def __post_init__(self) -> None:
        if not self.genome_schema_version:
            raise ValueError("genome schema version cannot be empty")
        if len(self.genes) != 64:
            raise ValueError("GenomeSchema v1 requires 64 typed genes")
        indices = tuple(gene.raw_index for gene in self.genes)
        if indices != tuple(range(64)):
            raise ValueError("gene raw indices must be contiguous and ordered")
        if len({gene.gene_id for gene in self.genes}) != 64:
            raise ValueError("gene IDs must be unique")
        for gene in self.genes:
            region = BLOCK_SLICES[gene.block]
            if gene.raw_index not in range(region.start, region.stop):
                raise ValueError("gene index does not belong to its declared block")

    def gene(self, gene_name: str) -> GeneDefinition:
        for definition in self.genes:
            if definition.gene_name == gene_name:
                return definition
        raise KeyError(gene_name)

    def validate_version(self, version: str) -> None:
        if version != self.genome_schema_version:
            raise ValueError(
                f"genome schema mismatch: expected {self.genome_schema_version}, got {version}"
            )


def frozen_schema_v1() -> GenomeSchema:
    genes: list[GeneDefinition] = []
    development_growth = (
        ("growth_plateau_weight", 0.30, -0.30, 0.90),
        ("growth_novelty_weight", 0.20, -0.20, 0.80),
        ("growth_interference_weight", 0.20, -0.20, 0.80),
        ("growth_saturation_weight", 0.20, -0.20, 0.80),
        ("growth_overfit_penalty", 0.35, 0.00, 1.00),
        ("growth_budget_penalty", 0.25, 0.00, 1.00),
        ("growth_threshold", 0.65, 0.50, 0.85),
        ("growth_persistence_windows", 3.0, 2.0, 6.0),
        ("growth_default_widen_units", 16.0, 4.0, 32.0),
        ("growth_widen_before_block", 2.0, 1.0, 5.0),
        ("growth_hysteresis_on", 0.65, 0.55, 0.85),
        ("growth_hysteresis_off", 0.40, 0.25, 0.50),
    )
    development_prune = (
        ("prune_unused_weight", 0.30, -0.20, 0.90),
        ("prune_redundancy_weight", 0.25, -0.20, 0.90),
        ("prune_importance_penalty", 0.35, 0.00, 1.00),
        ("prune_budget_weight", 0.20, 0.00, 0.80),
        ("prune_threshold", 0.65, 0.50, 0.85),
        ("minimum_maturity_age", 500.0, 250.0, 1000.0),
        ("minimum_diagnostic_windows", 3.0, 2.0, 6.0),
        ("dormant_observation_steps", 500.0, 250.0, 1000.0),
        ("reactivation_importance", 0.05, 0.01, 0.20),
        ("dormant_safe_importance", 0.01, -0.02, 0.05),
        ("structural_cooldown", 500.0, 250.0, 1000.0),
        ("maximum_width_fraction", 0.25, 0.05, 0.25),
    )
    learning = (
        ("regulator_smoothing", "regulator", 0.25, 0.05, 0.50),
        ("lr_plateau_response", "lr", 0.35, -0.20, 1.00),
        ("lr_instability_penalty", "lr", 0.90, 0.10, 1.80),
        ("lr_recent_mutation_penalty", "lr", 0.55, 0.00, 1.20),
        ("lr_minimum_multiplier", "lr", 0.50, 0.50, 0.95),
        ("lr_maximum_multiplier", "lr", 2.00, 1.05, 2.00),
        ("replay_forgetting_response", "replay", 1.80, 0.20, 3.00),
        ("replay_interference_response", "replay", 1.20, 0.10, 2.50),
        ("replay_novelty_response", "replay", 0.80, 0.00, 2.00),
        ("replay_maximum_ratio", "replay", 0.50, 0.05, 0.50),
        ("weight_loss_gap_response", "weighting", 0.60, 0.00, 1.50),
        ("weight_underrepresentation_response", "weighting", 0.80, 0.00, 1.80),
        ("weight_minimum", "weighting", 0.25, 0.25, 0.95),
        ("weight_maximum", "weighting", 4.00, 1.05, 4.00),
        ("weight_frequency_response", "weighting", 0.00, -1.00, 1.00),
        ("weight_uncertainty_response", "weighting", 0.00, -1.00, 1.00),
        ("weight_conflict_response", "weighting", 0.00, -1.00, 1.00),
        ("learning_identity_pull", "regulator", 1.00, 0.25, 2.00),
        ("learning_novelty_gate", "regulator", 1.00, 0.25, 2.00),
        ("learning_forgetting_gate", "regulator", 1.00, 0.25, 2.00),
    )
    mutation = (
        ("sigma_dev", 0.10, 0.01, 0.50),
        ("sigma_learn", 0.10, 0.01, 0.50),
        ("sigma_resource", 0.10, 0.01, 0.50),
        ("p_mut_dev", 1.00, 0.05, 1.00),
        ("p_mut_learn", 1.00, 0.05, 1.00),
        ("p_mut_resource", 0.00, 0.00, 1.00),
        ("mutation_mask_rate", 1.00, 0.05, 1.00),
        ("mutation_self_adaptation", 0.00, 0.00, 1.00),
    )
    resource = (
        ("target_parameter_utilization", 0.85, 0.50, 0.95),
        ("preferred_reserve_margin", 0.15, 0.05, 0.50),
        ("flops_sensitivity", 0.25, 0.00, 1.00),
        ("vram_sensitivity", 0.25, 0.00, 1.00),
        ("gpu_time_sensitivity", 0.25, 0.00, 1.00),
        ("resource_growth_fraction", 0.25, 0.05, 0.25),
        ("intervention_budget_fraction", 0.10, 0.01, 0.30),
        ("preferred_active_size_low", 0.30, 0.10, 0.70),
        ("preferred_active_size_high", 0.85, 0.40, 0.95),
        ("cost_per_parameter_weight", 0.25, 0.00, 1.00),
        ("cost_per_flop_weight", 0.25, 0.00, 1.00),
        ("cost_per_second_weight", 0.25, 0.00, 1.00),
    )
    for name, default, lower, upper in development_growth:
        genes.append(
            _definition(
                len(genes), name, GenomeBlock.DEVELOPMENT, "growth", default, lower, upper
            )
        )
    for name, default, lower, upper in development_prune:
        genes.append(
            _definition(
                len(genes), name, GenomeBlock.DEVELOPMENT, "prune", default, lower, upper
            )
        )
    for name, subpolicy, default, lower, upper in learning:
        genes.append(
            _definition(len(genes), name, GenomeBlock.LEARN, subpolicy, default, lower, upper)
        )
    for name, default, lower, upper in mutation:
        genes.append(
            _definition(
                len(genes),
                name,
                GenomeBlock.MUTATION,
                "mutation",
                default,
                lower,
                upper,
                mutation_enabled=False,
            )
        )
    for name, default, lower, upper in resource:
        genes.append(
            _definition(
                len(genes),
                name,
                GenomeBlock.RESOURCE,
                "resource",
                default,
                lower,
                upper,
                mutation_enabled=False,
            )
        )
    return GenomeSchema("1.0.0", tuple(genes))


def _definition(
    index: int,
    name: str,
    block: GenomeBlock,
    subpolicy: str,
    default: float,
    lower: float,
    upper: float,
    *,
    mutation_enabled: bool = True,
) -> GeneDefinition:
    scale = min(default - lower, upper - default)
    if scale <= 0:
        scale = max(upper - default, default - lower)
    return GeneDefinition(
        gene_id=f"gene-{index:02d}-{name}",
        gene_name=name,
        block=block,
        subpolicy=subpolicy,
        raw_index=index,
        default_raw=0.0,
        lower_raw=-3.0,
        upper_raw=3.0,
        decode_type="centered_tanh",
        decoded_default=default,
        decoded_min=lower,
        decoded_max=upper,
        scale=scale,
        mutation_enabled=mutation_enabled,
        mutation_sigma=0.10,
    )


FROZEN_SCHEMA = frozen_schema_v1()
