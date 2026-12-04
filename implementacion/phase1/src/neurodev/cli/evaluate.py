"""Evaluate a checkpoint without updating weights; execution is explicit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from neurodev.cli.configuration import load_config, validate_plan
from neurodev.core.specs import OrganismSpec
from neurodev.models.factory import build_organism
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from neurodev.training.checkpoint import load_checkpoint
from neurodev.training.evaluator import Evaluator


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("validation", "meta", "sealed_test"), default="validation"
    )
    parser.add_argument(
        "--task-index",
        type=int,
        help="zero-based class-pair index for FMNIST_SPLIT_5X2",
    )
    parser.add_argument("--unlock-sealed-test", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    return parser


def main() -> None:
    args = _parser().parse_args()
    plan = validate_plan(
        load_config(args.config, overrides=tuple(args.override)),
        project_dir=args.project_dir,
    )
    if args.split == "sealed_test" and not args.unlock_sealed_test:
        raise PermissionError("sealed_test evaluation requires --unlock-sealed-test")
    payload: dict[str, object] = {
        "status": "VALIDATED_NOT_EXECUTED",
        "checkpoint": str(args.checkpoint),
        "checkpoint_exists": args.checkpoint.is_file(),
        "split": args.split,
        "config_hash": plan.config_hash,
        "architecture_hash": plan.architecture.architecture_hash,
    }
    if not args.execute:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    class_pair = None
    task_id = plan.task.task_id
    if plan.task.view == "split_5x2":
        if args.task_index is None:
            raise ValueError("--task-index is required for the split_5x2 view")
        try:
            class_pair = plan.task.class_pairs[args.task_index]
        except IndexError as error:
            raise ValueError("--task-index is outside the configured task sequence") from error
        task_id = f"task_{args.task_index + 1}_{class_pair[0]}_{class_pair[1]}"
    elif args.task_index is not None:
        raise ValueError("--task-index only applies to the split_5x2 view")

    device = torch.device(plan.config["runtime"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("runtime.device=cuda but CUDA is unavailable")
    repository = FashionMNISTRepository(plan.data_dir, plan.split_manifest_path)
    organism = build_organism(OrganismSpec("evaluation_organism", plan.architecture))
    optimizer = AdamW(
        organism.parameters(),
        lr=float(plan.config["optimizer"]["learning_rate"]),
        weight_decay=float(plan.config["optimizer"]["weight_decay"]),
    )
    trainer_state, resources = load_checkpoint(
        args.checkpoint,
        model=organism,
        optimizer=optimizer,
        expected_architecture_hash=plan.architecture.architecture_hash,
        expected_config_hash=plan.config_hash,
        restore_rng=False,
        map_location=device,
    )
    organism.resources = resources
    organism.to(device)
    loader = DataLoader(
        repository.dataset(args.split, class_pair),
        batch_size=int(plan.config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(plan.config["runtime"]["num_workers"]),
        pin_memory=bool(plan.config["runtime"]["pin_memory"]),
    )
    result = Evaluator(
        run_id="external_evaluation",
        organism=organism,
        device=device,
        num_classes=int(plan.config["model"]["num_classes"]),
        safety=plan.safety,
    ).evaluate(
        loader,
        task_id=task_id,
        split=args.split,
        global_step=trainer_state.global_step,
        epoch=trainer_state.epoch,
        trained_through_task=trainer_state.current_task,
    )
    payload.update(
        {
            "status": "EVALUATED",
            "task_id": task_id,
            "global_step": trainer_state.global_step,
            "samples": result.samples,
            "metrics": result.metrics,
            "wall_time_seconds": result.wall_time_seconds,
        }
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
