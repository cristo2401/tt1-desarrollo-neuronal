"""Validación CPU sobre Fashion-MNIST con dry optimizer step aislado en una copia."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from neurodev.tasks.fashion_mnist import FashionMNISTRepository

from neurodev_phase2.development.actions import StructuralAction
from neurodev_phase2.development.engine import StructuralEngine
from neurodev_phase2.development.events import InMemoryStructuralEvents
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP


def validate_real_fashion_mnist(data_dir: Path, batch_size: int = 64) -> dict[str, object]:
    repository = FashionMNISTRepository(data_dir, data_dir / "splits" / "seed_20260819.json")
    validation = repository.dataset("validation")
    batch = [validation[index] for index in range(batch_size)]
    observations = torch.stack([example[0] for example in batch])
    targets = torch.stack([example[1] for example in batch])
    torch.manual_seed(20260819)
    model = DynamicMLP(784, 128, 10, second_hidden_width=64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    state = OrganismState(model, optimizer, initial_snapshot(model, ("hidden",)))
    events = InMemoryStructuralEvents()
    engine = StructuralEngine(state, events=events)
    result = engine.mutate(
        MutationProposal(
            mutation_id="real-fmnist-widen-128-160",
            action=StructuralAction.WIDEN,
            target_module_id="hidden",
            new_size=160,
            seed=20260819,
        ),
        observations,
        targets,
    )
    if not result.committed or result.shadow_report is None:
        raise RuntimeError(f"real-data structural validation failed: {result.reason}")
    commit_payload = events.events[-1].payload
    return {
        "status": "PASSED",
        "execution": "CPU_READ_ONLY_SHADOW_WITH_OPTIMIZER_DRY_STEP_ON_COPY",
        "dataset_hash": repository.dataset_hash,
        "split_hash": repository.manifest.split_hash,
        "split": "validation",
        "batch_size": batch_size,
        "architecture_version": engine.state.architecture.architecture_version,
        "architecture_hash": engine.state.architecture.architecture_hash,
        "parameter_mapping_hash": result.mapping.mapping_hash if result.mapping else None,
        "params_before": result.params_before,
        "params_after": result.params_after,
        "estimated_flops_before": commit_payload["flops_before"],
        "estimated_flops_after": commit_payload["flops_after"],
        "candidate_peak_parameter_bytes": commit_payload["candidate_peak_parameter_bytes"],
        "build_ms": commit_payload["build_ms"],
        "migration_ms": commit_payload["migration_ms"],
        "shadow_ms": commit_payload["shadow_ms"],
        "commit_ms": commit_payload["commit_ms"],
        "max_abs_logit_delta": result.shadow_report.max_abs_logit_delta,
        "relative_logit_delta": result.shadow_report.relative_logit_delta,
        "prediction_agreement": result.shadow_report.prediction_agreement,
        "optimizer_dry_step": result.shadow_report.optimization_dry_step,
        "gradients_finite": result.shadow_report.gradients_finite,
        "optimizer_state_valid": result.shadow_report.optimizer_state_valid,
        "parameters_updated_on_copy": result.shadow_report.parameters_updated,
        "events": [event.event_type.value for event in events.events],
    }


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
