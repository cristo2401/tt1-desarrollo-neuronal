"""Decoder centrado: el vector cero reproduce exactamente las políticas de Phase 3."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

from neurodev_phase3.controllers.development_heuristic import HeuristicControllerConfig
from neurodev_phase3.homeostasis.constraints import HomeostasisConstraints
from neurodev_phase3.homeostasis.scores import GrowthWeights, PruneWeights
from neurodev_phase3.regulation.adaptive_rules import RegulatorConfig

from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase4.genome.schema import FROZEN_SCHEMA, GeneDefinition, GenomeSchema


@dataclass(frozen=True, slots=True)
class DevelopmentProfile:
    controller: HeuristicControllerConfig
    homeostasis: HomeostasisConstraints
    growth_weights: GrowthWeights
    prune_weights: PruneWeights


@dataclass(frozen=True, slots=True)
class LearningProfile:
    regulator: RegulatorConfig
    frequency_response: float
    uncertainty_response: float
    conflict_response: float
    identity_pull: float
    novelty_gate: float
    forgetting_gate: float


@dataclass(frozen=True, slots=True)
class MutationProfile:
    sigma_dev: float
    sigma_learn: float
    sigma_resource: float
    p_mut_dev: float
    p_mut_learn: float
    p_mut_resource: float
    mutation_mask_rate: float
    self_adaptation: float


@dataclass(frozen=True, slots=True)
class ResourceProfile:
    target_parameter_utilization: float
    preferred_reserve_margin: float
    flops_sensitivity: float
    vram_sensitivity: float
    gpu_time_sensitivity: float
    maximum_growth_fraction: float
    intervention_budget_fraction: float
    preferred_active_size_low: float
    preferred_active_size_high: float
    cost_per_parameter_weight: float
    cost_per_flop_weight: float
    cost_per_second_weight: float
    hard_parameter_cap: int = 1_500_000


@dataclass(frozen=True, slots=True)
class DecodedGenome:
    genome_id: str
    genome_hash: str
    schema_version: str
    development: DevelopmentProfile
    learning: LearningProfile
    mutation: MutationProfile
    resource: ResourceProfile

    @property
    def phenotype_signature(self) -> str:
        payload = {
            "development": asdict(self.development),
            "learning": asdict(self.learning),
            "mutation": asdict(self.mutation),
            "resource": asdict(self.resource),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(canonical).hexdigest()


def decode_genome(
    genome: TypedGenome, schema: GenomeSchema = FROZEN_SCHEMA
) -> DecodedGenome:
    schema.validate_version(genome.schema_version)
    values = {
        gene.gene_name: _decode(gene, genome.values[gene.raw_index])
        for gene in schema.genes
    }
    growth = GrowthWeights(
        plateau=values["growth_plateau_weight"],
        novelty=values["growth_novelty_weight"],
        interference=values["growth_interference_weight"],
        saturation=values["growth_saturation_weight"],
        overfit=values["growth_overfit_penalty"],
        budget=values["growth_budget_penalty"],
    )
    prune = PruneWeights(
        unused=values["prune_unused_weight"],
        redundancy=values["prune_redundancy_weight"],
        importance=values["prune_importance_penalty"],
        budget=values["prune_budget_weight"],
        protection=1.0,
    )
    controller = HeuristicControllerConfig(
        growth_threshold=values["growth_threshold"],
        prune_threshold=values["prune_threshold"],
        reactivation_importance=values["reactivation_importance"],
        dormant_safe_importance=values["dormant_safe_importance"],
        default_widen_units=round(values["growth_default_widen_units"]),
        widen_before_add_block=round(values["growth_widen_before_block"]),
        growth_weights=growth,
        prune_weights=prune,
    )
    homeostasis = HomeostasisConstraints(
        minimum_maturity_age=round(values["minimum_maturity_age"]),
        minimum_diagnostic_windows=round(values["minimum_diagnostic_windows"]),
        structural_cooldown=round(values["structural_cooldown"]),
        rollback_cooldown_multiplier=2,
        persistence_windows=round(values["growth_persistence_windows"]),
        grow_on_threshold=values["growth_hysteresis_on"],
        grow_off_threshold=values["growth_hysteresis_off"],
        prune_threshold=values["prune_threshold"],
        maximum_width_fraction=values["maximum_width_fraction"],
        maximum_actions_per_task=4,
        dormant_observation_steps=round(values["dormant_observation_steps"]),
        budget_target_fraction=values["target_parameter_utilization"],
        hard_parameter_cap=1_500_000,
    )
    regulator = RegulatorConfig(
        smoothing=values["regulator_smoothing"],
        minimum_lr_multiplier=values["lr_minimum_multiplier"],
        maximum_lr_multiplier=values["lr_maximum_multiplier"],
        maximum_replay_ratio=values["replay_maximum_ratio"],
        minimum_sample_weight=values["weight_minimum"],
        maximum_sample_weight=values["weight_maximum"],
        lr_plateau_gain=values["lr_plateau_response"],
        lr_instability_gain=values["lr_instability_penalty"],
        lr_recent_mutation_gain=values["lr_recent_mutation_penalty"],
        replay_forgetting_gain=values["replay_forgetting_response"],
        replay_interference_gain=values["replay_interference_response"],
        replay_novelty_gain=values["replay_novelty_response"],
        weight_loss_gap_gain=values["weight_loss_gap_response"],
        weight_underrepresentation_gain=values[
            "weight_underrepresentation_response"
        ],
    )
    development = DevelopmentProfile(controller, homeostasis, growth, prune)
    learning = LearningProfile(
        regulator,
        values["weight_frequency_response"],
        values["weight_uncertainty_response"],
        values["weight_conflict_response"],
        values["learning_identity_pull"],
        values["learning_novelty_gate"],
        values["learning_forgetting_gate"],
    )
    mutation = MutationProfile(
        values["sigma_dev"],
        values["sigma_learn"],
        values["sigma_resource"],
        values["p_mut_dev"],
        values["p_mut_learn"],
        values["p_mut_resource"],
        values["mutation_mask_rate"],
        values["mutation_self_adaptation"],
    )
    resource = ResourceProfile(
        values["target_parameter_utilization"],
        values["preferred_reserve_margin"],
        values["flops_sensitivity"],
        values["vram_sensitivity"],
        values["gpu_time_sensitivity"],
        values["resource_growth_fraction"],
        values["intervention_budget_fraction"],
        values["preferred_active_size_low"],
        values["preferred_active_size_high"],
        values["cost_per_parameter_weight"],
        values["cost_per_flop_weight"],
        values["cost_per_second_weight"],
    )
    return DecodedGenome(
        genome.genome_id,
        genome.genome_hash,
        schema.genome_schema_version,
        development,
        learning,
        mutation,
        resource,
    )


def _decode(gene: GeneDefinition, raw: float) -> float:
    value = gene.decoded_default + gene.scale * math.tanh(raw)
    return min(gene.decoded_max, max(gene.decoded_min, value))
