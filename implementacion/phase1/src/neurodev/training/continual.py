"""Sequential task orchestration for the static no-replay baselines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch.utils.data import DataLoader

from neurodev.metrics.continual import ContinualMatrix
from neurodev.training.evaluator import Evaluator
from neurodev.training.trainer import SupervisedTrainer


class ContinualRunner:
    def __init__(self, trainer: SupervisedTrainer, evaluator: Evaluator) -> None:
        self.trainer = trainer
        self.evaluator = evaluator

    def run(
        self,
        *,
        train_loaders: Mapping[str, DataLoader[Any]],
        validation_loaders: Mapping[str, DataLoader[Any]],
        epochs_per_task: int,
        checkpoint_every_steps: int = 0,
    ) -> ContinualMatrix:
        task_ids = tuple(train_loaders)
        if tuple(validation_loaders) != task_ids:
            raise ValueError("train and validation task order must match exactly")
        matrix = ContinualMatrix(task_ids)
        for task_index, task_id in enumerate(task_ids):
            # Epoch is local to each continual task; global_step remains global to the run.
            self.trainer.state.epoch = 0
            self.trainer.state.batch_in_epoch = 0
            self.trainer.fit(
                train_loaders[task_id],
                epochs=epochs_per_task,
                task_id=task_id,
                checkpoint_every_steps=checkpoint_every_steps,
            )
            for evaluated_task in task_ids[: task_index + 1]:
                result = self.evaluator.evaluate(
                    validation_loaders[evaluated_task],
                    task_id=evaluated_task,
                    split="validation",
                    global_step=self.trainer.state.global_step,
                    epoch=self.trainer.state.epoch,
                    trained_through_task=task_id,
                )
                matrix.record(
                    trained_through=task_id,
                    evaluated_task=evaluated_task,
                    accuracy=result.metrics["accuracy"],
                )
        return matrix
