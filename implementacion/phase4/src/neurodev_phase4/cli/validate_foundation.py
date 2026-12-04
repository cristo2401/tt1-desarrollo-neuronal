"""Valida Phase 4 con inferencia Fashion-MNIST y evolución analítica, siempre en CPU."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import cast

import torch
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from neurodev_phase3.controllers.development_heuristic import HeuristicControllerConfig
from neurodev_phase3.homeostasis.constraints import HomeostasisConstraints
from neurodev_phase3.organism.diagnostics import (
    ActivationStatistics,
    DiagnosticSnapshot,
    GlobalDiagnostic,
    GradientStatistics,
    ModuleCost,
    ModuleDiagnostic,
)
from neurodev_phase3.regulation.adaptive_rules import RegulatorConfig
from neurodev_phase3.regulation.controls import RegulatorObservation

from neurodev_phase4.benchmarks.toy_landscape import toy_evaluations
from neurodev_phase4.evolution.diversity import genotype_diversity
from neurodev_phase4.evolution.engine import EvolutionEngine
from neurodev_phase4.genome.birth import BirthSpec, birth_organism
from neurodev_phase4.genome.decoder import decode_genome
from neurodev_phase4.genome.representation import TypedGenome, zero_founder


def validate_foundation(data_dir: Path, batch_size: int = 64) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    torch.set_num_threads(1)
    neutral = zero_founder("genome-neutral", "lineage-neutral")
    perturbed_values = [0.0] * 64
    perturbed_values[6] = 3.0
    perturbed_values[25] = -3.0
    perturbed = TypedGenome(
        "genome-perturbed", "lineage-perturbed", 0, tuple(perturbed_values)
    )
    neutral_decoded = decode_genome(neutral)
    neutral_equivalent = (
        neutral_decoded.development.controller == HeuristicControllerConfig()
        and neutral_decoded.development.homeostasis == HomeostasisConstraints()
        and neutral_decoded.learning.regulator == RegulatorConfig()
    )
    if not neutral_equivalent:
        raise RuntimeError("neutral genome no longer reproduces Phase 3 defaults")

    birth_spec = BirthSpec("validation", 20260819, 20260820)
    neutral_organism = birth_organism(neutral, birth_spec)
    perturbed_organism = birth_organism(perturbed, birth_spec)
    repository = FashionMNISTRepository(
        data_dir, data_dir / "splits" / "seed_20260819.json"
    )
    validation = repository.dataset("validation")
    batch = [validation[index] for index in range(min(batch_size, len(validation)))]
    observations = torch.stack([example[0] for example in batch])
    with torch.inference_mode():
        neutral_logits = cast(torch.Tensor, neutral_organism.model(observations))
        perturbed_logits = cast(torch.Tensor, perturbed_organism.model(observations))
    finite_logits = bool(
        torch.isfinite(neutral_logits).all() and torch.isfinite(perturbed_logits).all()
    )
    if not finite_logits:
        raise RuntimeError("non-finite Fashion-MNIST inference")

    diagnostic = _causal_diagnostic()
    neutral_action = neutral_organism.lifetime.controller.decide(
        diagnostic, neutral_organism.lifetime.lifecycle
    )
    perturbed_action = perturbed_organism.lifetime.controller.decide(
        diagnostic, perturbed_organism.lifetime.lifecycle
    )
    regulator_observation = RegulatorObservation(
        train_loss=0.8,
        validation_loss=0.9,
        plateau=1.0,
        gradient_instability=0.0,
        forgetting=0.2,
        interference=0.1,
        novelty=0.1,
        recent_mutation=0.0,
    )
    neutral_controls = neutral_organism.lifetime.regulator.update(regulator_observation)
    perturbed_controls = perturbed_organism.lifetime.regulator.update(
        regulator_observation
    )
    if neutral_action.selected_action == perturbed_action.selected_action:
        raise RuntimeError("development gene perturbation did not alter the decision")
    if neutral_controls == perturbed_controls:
        raise RuntimeError("learning gene perturbation did not alter regulation")

    toy_engine = EvolutionEngine(20260819)
    initial_diversity = genotype_diversity(toy_engine.population.genomes)
    initial_quality = max(
        evaluation.fitness.scalar_control
        for evaluation in toy_evaluations(toy_engine.population)
    )
    for _ in range(20):
        toy_engine.commit_generation(toy_evaluations(toy_engine.population))
    final_evaluations = toy_evaluations(toy_engine.population)
    final_quality = max(
        evaluation.fitness.scalar_control for evaluation in final_evaluations
    )
    if toy_engine.population.generation != 20 or final_quality < initial_quality:
        raise RuntimeError("analytic evolution engine failed its 20-generation smoke test")
    return {
        "status": "PASSED",
        "scope": "IMPLEMENTATION_READ_ONLY_AND_ANALYTIC_ENGINE",
        "input_gate": "G2_IMPLEMENTATION_READY_EXPERIMENTAL_PENDING",
        "g3_status": "NOT_EVALUATED_REQUIRES_NEURAL_LIFETIME_TRAINING",
        "execution": "CPU_INFERENCE_ONLY_NO_WEIGHT_UPDATES",
        "dataset": "fashion-mnist",
        "dataset_hash": repository.dataset_hash,
        "split": "validation",
        "split_hash": repository.manifest.split_hash,
        "batch_size": len(batch),
        "finite_logits": finite_logits,
        "same_birth_seed_same_somatic_initialization": (
            neutral_organism.initial_model_hash == perturbed_organism.initial_model_hash
            and torch.equal(neutral_logits, perturbed_logits)
        ),
        "neutral_equals_phase3_defaults": neutral_equivalent,
        "neutral_controller": asdict(neutral_decoded.development.controller),
        "development_causal_actions": {
            "neutral": neutral_action.selected_action.value,
            "perturbed": perturbed_action.selected_action.value,
        },
        "learning_causal_lr_multipliers": {
            "neutral": neutral_controls.lr_multiplier,
            "perturbed": perturbed_controls.lr_multiplier,
        },
        "toy_engine": {
            "scope": "ANALYTIC_LANDSCAPE_ONLY_NOT_G3_EVIDENCE",
            "generations": toy_engine.population.generation,
            "population": len(toy_engine.population.genomes),
            "initial_best_control": initial_quality,
            "final_best_control": final_quality,
            "initial_genotype_diversity": initial_diversity,
            "final_genotype_diversity": genotype_diversity(
                toy_engine.population.genomes
            ),
            "migration_events": len(toy_engine.migration_records),
            "qd_cells": len(toy_engine.archive.cells),
            "genealogy_records": len(toy_engine.genealogy.records),
        },
    }


def _causal_diagnostic() -> DiagnosticSnapshot:
    activation = ActivationStatistics(0.1, 0.2, 1.0, 0.0, 0.8, 0.0, 1.0)
    module = ModuleDiagnostic(
        module_id="protected-seed",
        age=500,
        lifecycle_state="MATURE",
        activation=activation,
        gradient=GradientStatistics(0.0, 0.0, 0.0, 0.0, 0, False),
        redundancy=0.0,
        interventional_importance=1.0,
        cost=ModuleCost(100_000, 100_000, 100_000, 400_000),
        protected=True,
        diagnostic_windows=3,
    )
    global_state = GlobalDiagnostic(
        global_step=500,
        task_id="P4_CAUSAL_READ_ONLY",
        train_loss=0.8,
        validation_loss=0.8,
        loss_slope=0.0,
        plateau=1.0,
        overfit=0.0,
        novelty=1.0,
        interference=0.0,
        forgetting=0.0,
        saturation=0.8,
        budget_pressure=0.0,
    )
    return DiagnosticSnapshot(global_state, (module,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path("../phase1/data/fashion-mnist")
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    print(
        json.dumps(
            validate_foundation(args.data_dir, args.batch_size),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
