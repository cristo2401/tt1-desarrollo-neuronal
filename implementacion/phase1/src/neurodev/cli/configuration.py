"""Strict translation from resolved OmegaConf data to Phase 1 contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from omegaconf import OmegaConf

from neurodev.core.budget import BudgetSpec
from neurodev.core.safety import SafetyKernel
from neurodev.core.specs import ArchitectureSpec, SeedSpec, StructuralAction, TaskSpec
from neurodev.models.cnn import build_cnn_seed_architecture
from neurodev.models.factory import build_model, count_parameters
from neurodev.models.mlp import build_mlp_architecture
from neurodev.observability.hashing import canonical_sha256


@dataclass(frozen=True, slots=True)
class ValidatedPlan:
    config: dict[str, Any]
    config_hash: str
    architecture: ArchitectureSpec
    parameter_count: int
    task: TaskSpec
    seeds: SeedSpec
    safety: SafetyKernel
    project_dir: Path

    @property
    def data_dir(self) -> Path:
        return _resolve(self.project_dir, self.config["task"]["data_dir"])

    @property
    def split_manifest_path(self) -> Path:
        return _resolve(self.project_dir, self.config["task"]["split_manifest"])


def load_config(path: Path, *, overrides: tuple[str, ...] = ()) -> dict[str, Any]:
    config = OmegaConf.load(path)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(config)
    payload = OmegaConf.to_container(config, resolve=True, enum_to_str=True)
    if not isinstance(payload, dict):
        raise TypeError("experiment config must resolve to a mapping")
    return cast(dict[str, Any], payload)


def validate_plan(config: dict[str, Any], *, project_dir: Path) -> ValidatedPlan:
    required_sections = {
        "model",
        "task",
        "optimizer",
        "training",
        "budget",
        "logging",
        "runtime",
    }
    missing = required_sections - set(config)
    if missing:
        raise ValueError(f"config is missing sections: {sorted(missing)}")
    model_config = config["model"]
    if model_config["family"] == "mlp":
        architecture = build_mlp_architecture(
            model_config["variant"],
            input_features=int(model_config["input_features"]),
            num_classes=int(model_config["num_classes"]),
            activation=model_config["activation"],
        )
    elif model_config["family"] == "cnn":
        architecture = build_cnn_seed_architecture(
            num_classes=int(model_config["num_classes"])
        )
    else:
        raise ValueError(f"unsupported model family {model_config['family']!r}")
    parameter_count = count_parameters(build_model(architecture))

    budget_config = config["budget"]
    actions = frozenset(
        StructuralAction(item) for item in budget_config["allowed_structural_actions"]
    )
    budget = BudgetSpec(
        max_parameters=int(budget_config["max_parameters"]),
        max_vram_bytes=int(budget_config["max_vram_bytes"]),
        max_gpu_seconds=float(budget_config["max_gpu_seconds"]),
        max_wall_seconds=float(budget_config["max_wall_seconds"]),
        max_steps=int(budget_config["max_steps"]),
        allowed_structural_actions=actions,
    )
    safety = SafetyKernel(
        budget=budget,
        allowed_training_splits=frozenset(budget_config["allowed_training_splits"]),
        sealed_splits=frozenset({config["task"]["sealed_test"]}),
        termination_reasons=frozenset(budget_config["termination_reasons"]),
    )
    safety.validate_architecture(architecture, parameter_count)
    safety.authorize_training_split(config["task"]["train_split"])

    training = config["training"]
    if int(training.get("replay_capacity", 0)) != 0:
        raise ValueError("Phase 1 canonical baselines do not use replay")
    task_config = config["task"]
    class_pairs_list: list[tuple[int, int]] = []
    for pair in task_config["class_pairs"]:
        if len(pair) != 2:
            raise ValueError("each continual class pair must contain exactly two labels")
        class_pairs_list.append((int(pair[0]), int(pair[1])))
    class_pairs = tuple(class_pairs_list)
    task = TaskSpec(
        task_id=task_config["id"],
        family=task_config["family"],
        view=task_config["view"],
        train_split=task_config["train_split"],
        evaluation_splits=tuple(task_config["eval_splits"]),
        sealed_test_split=task_config["sealed_test"],
        class_pairs=class_pairs,
    )
    runtime = config["runtime"]
    if runtime["device"] not in {"cpu", "cuda"}:
        raise ValueError("runtime.device must be cpu or cuda")
    if int(runtime["num_workers"]) != 0 and bool(runtime["deterministic"]):
        raise ValueError("reference deterministic mode requires num_workers=0")
    seeds = SeedSpec(
        python=int(runtime["seed_python"]),
        numpy=int(runtime["seed_numpy"]),
        torch_cpu=int(runtime["seed_torch_cpu"]),
        torch_cuda=int(runtime["seed_torch_cuda"]),
        dataloader=int(runtime["seed_dataloader"]),
    )
    return ValidatedPlan(
        config=config,
        config_hash=canonical_sha256(config),
        architecture=architecture,
        parameter_count=parameter_count,
        task=task,
        seeds=seeds,
        safety=safety,
        project_dir=project_dir.resolve(),
    )


def _resolve(project_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_dir / path
