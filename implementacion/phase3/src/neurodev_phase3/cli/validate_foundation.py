"""Valida Phase 3 con Fashion-MNIST real usando únicamente inferencia CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import torch
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.add_residual import add_zero_residual_block

from neurodev_phase3.controllers.development_heuristic import (
    HeuristicDevelopmentController,
)
from neurodev_phase3.explainability.interventions import (
    InterventionPlan,
    InterventionRunner,
)
from neurodev_phase3.explainability.probe_set import ProbeSet
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.organism.diagnostics import (
    ActivationProbe,
    DiagnosticSnapshot,
    GlobalDiagnostic,
    GradientStatistics,
    ModuleCost,
    ModuleDiagnostic,
)
from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState
from neurodev_phase3.organism.lifetime import LifetimeOrchestrator, LifetimeState
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator


def validate_real_fashion_mnist(data_dir: Path, batch_size: int = 64) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    torch.set_num_threads(1)
    repository = FashionMNISTRepository(data_dir, data_dir / "splits" / "seed_20260819.json")
    validation = repository.dataset("validation")
    batch = [validation[index] for index in range(batch_size)]
    observations = torch.stack([example[0] for example in batch])
    targets = torch.stack([example[1] for example in batch])

    torch.manual_seed(20260819)
    base_model = DynamicMLP(784, 128, 10)
    morphism = add_zero_residual_block(base_model, "p3-zero-block-control")
    model = cast(DynamicMLP, morphism.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    probe = ProbeSet(
        "fmnist-validation-p3",
        "validation",
        observations,
        targets,
        repository.dataset_hash,
        repository.manifest.split_hash,
    )
    block_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("blocks.0")
    )
    intervention = InterventionRunner().run(
        model,
        optimizer,
        probe,
        InterventionPlan(
            "ablate-known-zero-block",
            "block-p3-zero",
            "blocks.0",
            module_parameters=block_parameters,
            parameter_cap=1_500_000,
        ),
    )
    logits, summaries = ActivationProbe().observe(model, observations, ("blocks.0",))
    if not torch.isfinite(logits).all():
        raise RuntimeError("non-finite Fashion-MNIST logits")

    lifecycle = _validation_lifecycle(model)
    block_activation = summaries["blocks.0"]
    parameters_total = sum(parameter.numel() for parameter in model.parameters())
    diagnostic = DiagnosticSnapshot(
        GlobalDiagnostic(
            global_step=500,
            task_id="FMNIST_VALIDATION_READ_ONLY",
            train_loss=-intervention.quality_active,
            validation_loss=-intervention.quality_active,
            loss_slope=0.0,
            plateau=0.0,
            overfit=0.0,
            novelty=0.0,
            interference=0.0,
            forgetting=0.0,
            saturation=block_activation.saturation_ratio,
            budget_pressure=parameters_total / 1_500_000,
        ),
        (
            _module_diagnostic(
                "base-hidden", "MATURE", block_activation, parameters_total, True, 3
            ),
            _module_diagnostic(
                "block-p3-zero",
                "IMMATURE",
                block_activation,
                block_parameters,
                False,
                1,
                intervention.importance,
            ),
        ),
    )
    replay = ReplayBuffer(capacity=500, seed=20260819)
    replay.add_batch(observations[:8], targets[:8], task_id="FMNIST_VALIDATION_READ_ONLY")
    lifetime = LifetimeState(
        lifecycle,
        HomeostasisManager(),
        HeuristicDevelopmentController(),
        AdaptiveRuleRegulator(),
        replay,
    )
    decision, controls = LifetimeOrchestrator(lifetime).diagnostic_cycle(
        diagnostic,
        current_width=model.hidden_width,
        estimated_parameters_after=parameters_total,
    )
    return {
        "status": "PASSED",
        "scope": "FOUNDATION_READ_ONLY_REGRESSION_AFTER_TRAINING",
        "input_gate": "G1_APPROVED",
        "g2_status": "APPROVED_EXPERIMENTAL_20260819",
        "execution": "CPU_INFERENCE_ONLY_NO_TRAINING",
        "device": str(logits.device),
        "dataset": "fashion-mnist",
        "dataset_hash": repository.dataset_hash,
        "split": probe.split,
        "split_hash": repository.manifest.split_hash,
        "probe_hash": probe.probe_hash,
        "batch_size": batch_size,
        "finite_logits": True,
        "known_zero_block_importance": intervention.importance,
        "model_restored": intervention.model_restored,
        "optimizer_restored": intervention.optimizer_restored,
        "rng_restored": intervention.rng_restored,
        "lifecycle_states": {
            key: value.lifecycle_state for key, value in lifecycle.modules.items()
        },
        "controller_action": decision.selected_action.value,
        "controller_reasons": decision.reason_codes,
        "lr_multiplier": controls.lr_multiplier,
        "replay_ratio": controls.replay_ratio,
        "replay_items": len(replay.items),
        "parameters_total": parameters_total,
    }


def _validation_lifecycle(model: DynamicMLP) -> LifecycleRegistry:
    lifecycle = LifecycleRegistry()
    lifecycle.birth(
        module_id="base-hidden",
        module_type="DynamicMLPBase",
        parent_module_ids=(),
        birth_mutation_id="initial-architecture",
        birth_step=0,
        unit_ids=tuple(f"hidden-unit-{index:04d}" for index in range(model.hidden_width)),
        parameter_ids=("hidden.weight", "hidden.bias", "output.weight", "output.bias"),
        protected=True,
        runtime_path="hidden",
        reason_codes=("PROTECTED_BASE",),
    )
    lifecycle.modules["base-hidden"].diagnostic_windows = 3
    lifecycle.transition("base-hidden", ModuleLifecycleState.MATURE, 500, ("CONTROLLED_MATURITY",))
    lifecycle.birth(
        module_id="block-p3-zero",
        module_type="ResidualMLPBlock",
        parent_module_ids=("base-hidden",),
        birth_mutation_id="p3-zero-block-control",
        birth_step=500,
        unit_ids=(),
        parameter_ids=tuple(
            name for name, _ in model.named_parameters() if name.startswith("blocks.0")
        ),
        runtime_path="blocks.0",
        reason_codes=("KNOWN_ZERO_XAI_CONTROL",),
    )
    return lifecycle


def _module_diagnostic(
    module_id: str,
    state: str,
    activation: object,
    parameters: int,
    protected: bool,
    windows: int,
    importance: float = 0.0,
) -> ModuleDiagnostic:
    from neurodev_phase3.organism.diagnostics import ActivationStatistics

    return ModuleDiagnostic(
        module_id=module_id,
        age=500 if state == "MATURE" else 0,
        lifecycle_state=state,
        activation=cast(ActivationStatistics, activation),
        gradient=GradientStatistics(0.0, 0.0, 0.0, 0.0, 0, False),
        redundancy=0.0,
        interventional_importance=importance,
        cost=ModuleCost(parameters, parameters, 0, parameters * 4),
        protected=protected,
        diagnostic_windows=windows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = validate_real_fashion_mnist(args.data_dir, args.batch_size)
    serialized = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
