"""Loops supervisados separados de la observabilidad y del modelo."""

from neurodev.training.evaluator import Evaluator
from neurodev.training.trainer import SupervisedTrainer, require_training_permission

__all__ = ["Evaluator", "SupervisedTrainer", "require_training_permission"]

