"""Safe-by-default training entry point; validation is the default action."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from neurodev.cli.configuration import ValidatedPlan, load_config, validate_plan
from neurodev.core.events import Event, EventType, ScopeType
from neurodev.core.ids import new_organism_id, new_run_id
from neurodev.core.specs import OrganismSpec, RunSpec, TaskSpec
from neurodev.models.factory import build_organism
from neurodev.observability.event_store import EventStore
from neurodev.observability.metric_store import MetricStore
from neurodev.observability.run_layout import RunLayout
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from neurodev.training.checkpoint import load_checkpoint
from neurodev.training.continual import ContinualRunner
from neurodev.training.evaluator import Evaluator
from neurodev.training.reproducibility import (
    EpochSeededRandomSampler,
    configure_reproducibility,
    dataloader_generator,
)
from neurodev.training.trainer import SupervisedTrainer, require_training_permission


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="OmegaConf dotlist override; repeat the flag for multiple overrides",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="execute training; without this flag only the plan is validated",
    )
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume a standard baseline from a checkpoint inside its existing run",
    )
    return parser


def _dry_run_payload(plan: ValidatedPlan, execute_requested: bool) -> dict[str, Any]:
    raw_ready = all((plan.data_dir / "raw" / filename).is_file() for filename in (
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ))
    return {
        "status": "VALIDATED_NOT_EXECUTED" if not execute_requested else "VALIDATED",
        "experiment_id": plan.config["experiment_id"],
        "config_hash": plan.config_hash,
        "architecture_hash": plan.architecture.architecture_hash,
        "parameters": plan.parameter_count,
        "structural_actions": sorted(
            action.value for action in plan.safety.budget.allowed_structural_actions
        ),
        "training_enabled": bool(plan.config["runtime"]["training_enabled"]),
        "execute_requested": execute_requested,
        "raw_data_ready": raw_ready,
        "split_manifest_ready": plan.split_manifest_path.is_file(),
    }


def _loader(
    dataset: Any,
    *,
    plan: ValidatedPlan,
    shuffle: bool,
    seed_offset: int = 0,
) -> DataLoader[Any]:
    sampler = (
        EpochSeededRandomSampler(
            dataset, seed=plan.seeds.dataloader + seed_offset
        )
        if shuffle
        else None
    )
    return DataLoader(
        dataset,
        batch_size=int(plan.config["training"]["batch_size"]),
        shuffle=False,
        sampler=sampler,
        num_workers=int(plan.config["runtime"]["num_workers"]),
        pin_memory=bool(plan.config["runtime"]["pin_memory"]),
        generator=dataloader_generator(plan.seeds.dataloader + seed_offset),
    )


def execute(plan: ValidatedPlan, *, resume_checkpoint: Path | None = None) -> Path:
    require_training_permission(
        config_enabled=bool(plan.config["runtime"]["training_enabled"]),
        execute_requested=True,
    )
    device = torch.device(plan.config["runtime"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("runtime.device=cuda but CUDA is unavailable")
    configure_reproducibility(
        plan.seeds,
        deterministic=bool(plan.config["runtime"]["deterministic"]),
    )
    repository = FashionMNISTRepository(plan.data_dir, plan.split_manifest_path)
    task = TaskSpec(
        task_id=plan.task.task_id,
        family=plan.task.family,
        view=plan.task.view,
        train_split=plan.task.train_split,
        evaluation_splits=plan.task.evaluation_splits,
        sealed_test_split=plan.task.sealed_test_split,
        class_pairs=plan.task.class_pairs,
        split_hash=repository.manifest.split_hash,
        dataset_hash=repository.dataset_hash,
    )
    if resume_checkpoint is None:
        organism_spec = OrganismSpec(
            organism_id=str(new_organism_id()),
            architecture=plan.architecture,
        )
        run_id = str(new_run_id())
        run_spec = RunSpec(
            run_id=run_id,
            experiment_id=plan.config["experiment_id"],
            organism=organism_spec,
            task=task,
            seeds=plan.seeds,
            config_hash=plan.config_hash,
            command=tuple(sys.argv),
        )
        runs_dir = Path(plan.config["logging"]["runs_dir"])
        if not runs_dir.is_absolute():
            runs_dir = plan.project_dir / runs_dir
        layout = RunLayout.create(runs_dir, run_id)
        layout.write_identity(run_spec, plan.config, project_dir=plan.project_dir)
    else:
        if task.view != "standard":
            raise NotImplementedError(
                "exact continual resume is deferred until task-boundary state is checkpointed"
            )
        resume_checkpoint = resume_checkpoint.resolve()
        if resume_checkpoint.parent.name != "checkpoints" or not resume_checkpoint.is_file():
            raise ValueError("resume checkpoint must exist inside a run's checkpoints directory")
        layout = RunLayout(root=resume_checkpoint.parent.parent)
        manifest = json.loads(layout.manifest.read_text(encoding="utf-8"))
        existing_events = EventStore(layout.events, fsync=False)
        if any(
            record["event_type"] == EventType.RUN_FINISHED
            for record in existing_events.records()
        ):
            raise ValueError("a completed run cannot be resumed")
        if layout.summary.exists():
            raise ValueError("a summarized run cannot be resumed")
        expected_identity = {
            "experiment_id": plan.config["experiment_id"],
            "config_hash": plan.config_hash,
            "architecture_hash_initial": plan.architecture.architecture_hash,
            "dataset_hash": repository.dataset_hash,
            "split_hash": repository.manifest.split_hash,
        }
        for key, expected in expected_identity.items():
            if manifest.get(key) != expected:
                raise ValueError(f"resume manifest mismatch for {key}")
        run_id = str(manifest["run_id"])
        organism_spec = OrganismSpec(
            organism_id=str(manifest["organism_id"]),
            architecture=plan.architecture,
        )
    event_store = EventStore(
        layout.events, fsync=bool(plan.config["logging"]["event_fsync"])
    )
    if resume_checkpoint is None:
        event_store.append(
            Event(
                run_id=run_id,
                event_type=EventType.RUN_STARTED,
                scope_type=ScopeType.RUN,
                scope_id=run_id,
            )
        )
        event_store.append(
            Event(
                run_id=run_id,
                event_type=EventType.DATA_SPLIT_CREATED,
                scope_type=ScopeType.TASK,
                scope_id=task.task_id,
                task_id=task.task_id,
                status="REGISTERED",
                after_hash=repository.manifest.split_hash,
                payload={"dataset_hash": repository.dataset_hash},
            )
        )
    organism = build_organism(organism_spec)
    plan.safety.validate_architecture(plan.architecture, organism.resources.params_total)
    if resume_checkpoint is None:
        event_store.append(
            Event(
                run_id=run_id,
                event_type=EventType.SYSTEM_INITIALIZED,
                scope_type=ScopeType.ORGANISM,
                scope_id=organism_spec.organism_id,
                after_hash=plan.architecture.architecture_hash,
                payload={
                    "parameters": organism.resources.params_total,
                    "structural_action": "NOOP",
                },
            )
        )
    optimizer = AdamW(
        organism.parameters(),
        lr=float(plan.config["optimizer"]["learning_rate"]),
        weight_decay=float(plan.config["optimizer"]["weight_decay"]),
    )
    with MetricStore(
        layout.metrics, flush_every=int(plan.config["logging"]["metric_flush_every"])
    ) as metric_store:
        trainer = SupervisedTrainer(
            run_id=run_id,
            organism=organism,
            optimizer=optimizer,
            device=device,
            safety=plan.safety,
            config_hash=plan.config_hash,
            event_store=event_store,
            metric_store=metric_store,
            checkpoint_dir=layout.checkpoints,
            num_classes=int(plan.config["model"]["num_classes"]),
            amp_enabled=bool(plan.config["runtime"]["amp"]),
        )
        if resume_checkpoint is not None:
            trainer.state, organism.resources = load_checkpoint(
                resume_checkpoint,
                model=organism,
                optimizer=optimizer,
                expected_architecture_hash=plan.architecture.architecture_hash,
                expected_config_hash=plan.config_hash,
                restore_rng=True,
                map_location=device,
            )
            plan.safety.validate_usage(organism.resources)
            event_store.append(
                Event(
                    run_id=run_id,
                    event_type=EventType.RUN_RESUMED,
                    scope_type=ScopeType.RUN,
                    scope_id=run_id,
                    task_id=trainer.state.current_task,
                    global_step=trainer.state.global_step,
                    after_hash=plan.architecture.architecture_hash,
                    payload={"checkpoint": str(resume_checkpoint)},
                )
            )
        evaluator = Evaluator(
            run_id=run_id,
            organism=organism,
            device=device,
            num_classes=int(plan.config["model"]["num_classes"]),
            event_store=event_store,
            metric_store=metric_store,
            safety=plan.safety,
        )
        training_config = plan.config["training"]
        if task.view == "standard":
            train_loader = _loader(repository.dataset("train"), plan=plan, shuffle=True)
            validation_loader = _loader(
                repository.dataset("validation"), plan=plan, shuffle=False
            )

            def periodic_validation(global_step: int, epoch: int) -> None:
                evaluator.evaluate(
                    validation_loader,
                    task_id=task.task_id,
                    split="validation",
                    global_step=global_step,
                    epoch=epoch,
                )

            trainer.fit(
                train_loader,
                epochs=int(training_config["epochs"]),
                task_id=task.task_id,
                checkpoint_every_steps=int(training_config["checkpoint_every_steps"]),
                evaluate_every_steps=int(training_config["evaluate_every_steps"]),
                evaluation_callback=periodic_validation,
            )
            result = evaluator.evaluate(
                validation_loader,
                task_id=task.task_id,
                split="validation",
                global_step=trainer.state.global_step,
                epoch=trainer.state.epoch,
            )
            summary: dict[str, Any] = {"validation": result.metrics}
        elif task.view == "split_5x2":
            task_ids = tuple(
                f"task_{index + 1}_{pair[0]}_{pair[1]}"
                for index, pair in enumerate(task.class_pairs)
            )
            train_loaders = {
                task_id: _loader(
                    repository.dataset("train", pair),
                    plan=plan,
                    shuffle=True,
                    seed_offset=index,
                )
                for index, (task_id, pair) in enumerate(
                    zip(task_ids, task.class_pairs, strict=True)
                )
            }
            validation_loaders = {
                task_id: _loader(repository.dataset("validation", pair), plan=plan, shuffle=False)
                for task_id, pair in zip(task_ids, task.class_pairs, strict=True)
            }
            matrix = ContinualRunner(trainer, evaluator).run(
                train_loaders=train_loaders,
                validation_loaders=validation_loaders,
                epochs_per_task=int(training_config["epochs_per_task"]),
                checkpoint_every_steps=int(training_config["checkpoint_every_steps"]),
            )
            summary = {
                "continual_matrix": matrix.to_records(),
                "final_average_accuracy": matrix.final_average_accuracy(),
                "average_forgetting": matrix.average_forgetting(),
            }
        else:
            raise ValueError(f"unsupported task view {task.view!r}")
    plan.safety.authorize_termination("COMPLETED")
    layout.write_summary(summary)
    event_store.append(
        Event(
            run_id=run_id,
            event_type=EventType.RUN_FINISHED,
            scope_type=ScopeType.RUN,
            scope_id=run_id,
            global_step=trainer.state.global_step,
            reason="COMPLETED",
            payload=summary,
        )
    )
    return layout.root


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config, overrides=tuple(args.override))
    plan = validate_plan(config, project_dir=args.project_dir)
    print(json.dumps(_dry_run_payload(plan, args.execute), indent=2, sort_keys=True))
    if not args.execute:
        return
    require_training_permission(
        config_enabled=bool(plan.config["runtime"]["training_enabled"]),
        execute_requested=args.execute,
    )
    run_dir = execute(plan, resume_checkpoint=args.resume)
    print(f"run completed: {run_dir}")


if __name__ == "__main__":
    main()
