"""Decoder centrado para genes modulares y de routing, preservando Phase 4."""

from __future__ import annotations

import math
from dataclasses import dataclass

from neurodev_phase4.genome.decoder import DecodedGenome, decode_genome

from neurodev_phase5.genome.representation import GenomeV2
from neurodev_phase5.genome.schema_v2 import FROZEN_SCHEMA_V2


@dataclass(frozen=True, slots=True)
class ModulePredisposition:
    local_processing: float
    temporal_memory: float
    long_range_relation: float
    residual_reuse: float
    branching: float
    trial_module_size: int
    cost_aversion: float
    specialization: float


@dataclass(frozen=True, slots=True)
class RoutingPredisposition:
    temperature: float
    sparsity_pressure: float
    novelty_sensitivity: float
    uncertainty_sensitivity: float
    switching_cost: float
    reuse_bias: float
    balance_strength: float
    persistence: float


@dataclass(frozen=True, slots=True)
class DecodedGenomeV2:
    phase4: DecodedGenome
    module: ModulePredisposition
    routing: RoutingPredisposition


def decode_genome_v2(genome: GenomeV2) -> DecodedGenomeV2:
    values = {
        gene.gene_name: _decode(
            gene.decoded_default,
            gene.scale,
            raw,
            gene.decoded_min,
            gene.decoded_max,
        )
        for gene, raw in zip(FROZEN_SCHEMA_V2.new_genes, genome.values[64:], strict=True)
    }
    module = ModulePredisposition(
        values["local_processing_bias"],
        values["temporal_memory_bias"],
        values["long_range_relation_bias"],
        values["residual_reuse_bias"],
        values["branching_bias"],
        round(values["trial_module_size"]),
        values["module_cost_aversion"],
        values["specialization_bias"],
    )
    routing = RoutingPredisposition(
        values["route_temperature"],
        values["route_sparsity_pressure"],
        values["route_novelty_sensitivity"],
        values["route_uncertainty_sensitivity"],
        values["route_switching_cost"],
        values["route_reuse_bias"],
        values["route_balance_strength"],
        values["route_persistence"],
    )
    return DecodedGenomeV2(decode_genome(genome.as_phase4()), module, routing)


def _decode(default: float, scale: float, raw: float, low: float, high: float) -> float:
    return min(high, max(low, default + scale * math.tanh(raw)))
