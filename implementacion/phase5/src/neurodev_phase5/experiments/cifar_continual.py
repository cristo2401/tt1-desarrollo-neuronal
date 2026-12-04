"""Campaña CIFAR train-only para continual learning modular de Phase 5."""

from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor, nn

from neurodev_phase5.experiments.modular_model import (
    ExperimentalRouteDecision,
    HeterogeneousSequenceOrganism,
)
from neurodev_phase5.experiments.structural_lifetime import _autocast, seed_everything
from neurodev_phase5.modules.primitives import ModuleKind


class CIFARCondition(StrEnum):
    STATIC_SMALL = "STATIC_SMALL"
    STATIC_LARGE = "STATIC_LARGE"
    STATIC_REPLAY = "STATIC_REPLAY"
    EWC_STATIC = "EWC_STATIC"
    PROGRESSIVE_TASK_AWARE = "PROGRESSIVE_TASK_AWARE"
    DEN_ADAPTED = "DEN_ADAPTED"
    P4_HOMOGENEOUS = "P4_HOMOGENEOUS"
    HETERO_CONTEXT_ROUTE = "HETERO_CONTEXT_ROUTE"
    P5_FULL_EVOLVED = "P5_FULL_EVOLVED"


@dataclass(frozen=True, slots=True)
class CIFARTrainingConfig:
    dataset: str
    tasks: int
    classes_per_task: int
    model_dimension: int = 48
    maximum_branches: int = 4
    steps_per_task: int = 96
    batch_size: int = 128
    replay_batch_size: int = 64
    replay_per_class: int = 24
    evaluation_per_class: int = 100
    learning_rate: float = 8e-4
    weight_decay: float = 2e-4
    gradient_clip_norm: float = 5.0
    ewc_strength: float = 12.0
    fisher_batches: int = 12
    balance_weight: float = 0.05
    entropy_weight: float = 0.01
    route_temperature: float = 1.25
    autocast_bfloat16: bool = True
    parameter_cap: int = 1_500_000

    def __post_init__(self) -> None:
        classes = 10 if self.dataset == "cifar10" else 100
        if self.dataset not in {"cifar10", "cifar100"}:
            raise ValueError("dataset must be cifar10 or cifar100")
        if self.tasks * self.classes_per_task != classes:
            raise ValueError("tasks do not cover all classes")


class CIFARTrainOnly:
    """Carga exclusivamente archivos train y crea evaluación interna por clase."""

    def __init__(self, root: Path, dataset: str, *, split_seed: int = 505_001) -> None:
        self.root = root.resolve()
        self.dataset = dataset
        self.split_seed = split_seed
        self.images, self.labels, self.source_files = self._load_train()
        self.train_by_class: dict[int, Tensor] = {}
        self.evaluate_by_class: dict[int, Tensor] = {}
        classes = 10 if dataset == "cifar10" else 100
        for label in range(classes):
            indices = np.flatnonzero(self.labels.numpy() == label)
            order = np.random.default_rng(split_seed + label * 7_919).permutation(indices)
            boundary = len(order) - 100
            self.train_by_class[label] = torch.from_numpy(order[:boundary].copy()).long()
            self.evaluate_by_class[label] = torch.from_numpy(order[boundary:].copy()).long()

    def class_order(self, order_seed: int) -> tuple[int, ...]:
        classes = list(range(10 if self.dataset == "cifar10" else 100))
        random.Random(order_seed).shuffle(classes)
        return tuple(classes)

    def sample(
        self,
        classes: tuple[int, ...],
        batch_size: int,
        *,
        seed: int,
        device: torch.device,
        augment: bool,
        restricted_indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        if restricted_indices is None:
            pools = [self.train_by_class[label] for label in classes]
            pool = torch.cat(pools)
        else:
            pool = restricted_indices
        choices = torch.randint(0, len(pool), (batch_size,), generator=generator)
        indices = pool[choices]
        images = self.images[indices].to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0)
        labels = self.labels[indices].to(device)
        if augment:
            images = self._augment(images, generator)
        return images, labels

    def evaluation(
        self,
        classes: tuple[int, ...],
        device: torch.device,
        *,
        maximum_per_class: int,
    ) -> tuple[Tensor, Tensor]:
        indices = torch.cat(
            [self.evaluate_by_class[label][:maximum_per_class] for label in classes]
        )
        return (
            self.images[indices].to(device=device, dtype=torch.float32).div_(127.5).sub_(1.0),
            self.labels[indices].to(device),
        )

    def replay_indices(self, classes: tuple[int, ...], per_class: int) -> Tensor:
        return torch.cat([self.train_by_class[label][:per_class] for label in classes])

    @property
    def evidence(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "examples": len(self.labels),
            "source_hashes": {
                path.name: _sha256_file(path) for path in self.source_files
            },
            "split_seed": self.split_seed,
            "official_test_loaded": False,
        }

    def _load_train(self) -> tuple[Tensor, Tensor, tuple[Path, ...]]:
        if self.dataset == "cifar10":
            directory = self.root / "cifar10" / "extracted" / "cifar-10-batches-bin"
            files = tuple(sorted(directory.glob("data_batch_*.bin")))
            if len(files) != 5:
                raise FileNotFoundError("CIFAR10 train batches are missing")
            records = np.concatenate(
                [np.fromfile(path, dtype=np.uint8).reshape(-1, 3073) for path in files]
            )
            labels = records[:, 0]
            pixels = records[:, 1:]
        elif self.dataset == "cifar100":
            path = self.root / "cifar100" / "extracted" / "cifar-100-binary" / "train.bin"
            if not path.is_file():
                raise FileNotFoundError("CIFAR100 train archive is missing")
            files = (path,)
            records = np.fromfile(path, dtype=np.uint8).reshape(-1, 3074)
            labels = records[:, 1]
            pixels = records[:, 2:]
        else:
            raise ValueError("unsupported CIFAR dataset")
        images = torch.from_numpy(pixels.copy()).reshape(-1, 3, 32, 32)
        return images, torch.from_numpy(labels.astype(np.int64)), files

    @staticmethod
    def _augment(images: Tensor, generator: torch.Generator) -> Tensor:
        # Crop compartido por lote y flips por muestra: rápido, reproducible y sin torchvision.
        padded = nn.functional.pad(images, (4, 4, 4, 4), mode="reflect")
        top = int(torch.randint(0, 9, (), generator=generator).item())
        left = int(torch.randint(0, 9, (), generator=generator).item())
        cropped = padded[:, :, top : top + 32, left : left + 32]
        flips = torch.rand(len(cropped), generator=generator) < 0.5
        if bool(flips.any()):
            mask = flips.to(cropped.device)
            cropped[mask] = cropped[mask].flip(-1)
        return cropped


class CIFARModularOrganism(nn.Module):
    def __init__(
        self,
        classes: int,
        model_dimension: int,
        kinds: tuple[ModuleKind, ...],
        *,
        route_temperature: float,
        maximum_branches: int = 4,
    ) -> None:
        super().__init__()
        self.image_stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, model_dimension, 3, stride=2, padding=1),
            nn.GroupNorm(4, model_dimension),
            nn.GELU(),
        )
        self.core = HeterogeneousSequenceOrganism(
            model_dimension,
            model_dimension,
            classes,
            kinds,
            maximum_branches=maximum_branches,
            route_temperature=route_temperature,
        )

    def add_expert(self, kind: ModuleKind) -> int:
        return self.core.add_expert(kind)

    def expose_new_expert(self, index: int) -> None:
        self.core.expose_new_expert(index)

    def forward(
        self,
        images: Tensor,
        *,
        mode: str,
        forced_index: int | None = None,
        disabled_indices: tuple[int, ...] = (),
        random_index: int | None = None,
    ) -> tuple[Tensor, ExperimentalRouteDecision]:
        feature_map = cast(Tensor, self.image_stem(images))
        tokens = feature_map.flatten(2).transpose(1, 2)
        return cast(
            tuple[Tensor, ExperimentalRouteDecision],
            self.core(
                tokens,
                mode=mode,
                forced_index=forced_index,
                disabled_indices=disabled_indices,
                random_index=random_index,
            ),
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


@dataclass(slots=True)
class OnlineEWC:
    means: dict[str, Tensor]
    fisher: dict[str, Tensor]
    strength: float

    def penalty(self, model: nn.Module) -> Tensor:
        terms = [
            (self.fisher[name] * (parameter - self.means[name]).square()).sum()
            for name, parameter in model.named_parameters()
            if name in self.means
        ]
        if not terms:
            return next(model.parameters()).new_zeros(())
        return 0.5 * self.strength * torch.stack(terms).sum()


def _model_kinds(condition: CIFARCondition) -> tuple[ModuleKind, ...]:
    if condition is CIFARCondition.STATIC_LARGE:
        return (
            ModuleKind.MLP,
            ModuleKind.MLP,
            ModuleKind.MLP,
            ModuleKind.MLP,
        )
    if condition in {
        CIFARCondition.STATIC_SMALL,
        CIFARCondition.STATIC_REPLAY,
        CIFARCondition.EWC_STATIC,
        CIFARCondition.PROGRESSIVE_TASK_AWARE,
        CIFARCondition.DEN_ADAPTED,
    }:
        return (ModuleKind.MLP,)
    if condition is CIFARCondition.P4_HOMOGENEOUS:
        return (
            ModuleKind.MLP,
            ModuleKind.RESIDUAL,
            ModuleKind.RESIDUAL,
            ModuleKind.RESIDUAL,
        )
    return (
        ModuleKind.MLP,
        ModuleKind.CONV1D,
        ModuleKind.GRU_LITE,
        ModuleKind.ATTENTION_LITE,
    )


def _uses_replay(condition: CIFARCondition) -> bool:
    return condition not in {
        CIFARCondition.STATIC_SMALL,
        CIFARCondition.STATIC_LARGE,
        CIFARCondition.EWC_STATIC,
        CIFARCondition.PROGRESSIVE_TASK_AWARE,
    }


def run_cifar_lifetime(
    data: CIFARTrainOnly,
    condition: CIFARCondition,
    config: CIFARTrainingConfig,
    device: torch.device,
    *,
    seed: int,
    order_seed: int,
) -> dict[str, Any]:
    if condition is CIFARCondition.PROGRESSIVE_TASK_AWARE:
        return _run_progressive(data, config, device, seed=seed, order_seed=order_seed)
    seed_everything(seed)
    classes_total = config.tasks * config.classes_per_task
    model = CIFARModularOrganism(
        classes_total,
        config.model_dimension,
        _model_kinds(condition),
        route_temperature=config.route_temperature,
        maximum_branches=config.maximum_branches,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    order = data.class_order(order_seed)
    tasks = tuple(
        order[index : index + config.classes_per_task]
        for index in range(0, len(order), config.classes_per_task)
    )
    accuracy_matrix: list[list[float]] = []
    task_incremental_matrix: list[list[float]] = []
    adaptation_curves: list[list[float]] = []
    structure_events: list[dict[str, Any]] = []
    ewc: OnlineEWC | None = None
    start = time.perf_counter()
    for task_index, task_classes in enumerate(tasks):
        new_index: int | None = None
        if (
            condition is CIFARCondition.DEN_ADAPTED
            and task_index in {2, 5, 8}
            and len(model.core.experts) < config.maximum_branches
        ):
            new_index = model.add_expert(ModuleKind.RESIDUAL)
            structure_events.append(
                {
                    "task": task_index,
                    "action": "ADD_TYPED_MODULE",
                    "kind": "RESIDUAL",
                    "baseline": "DEN_ADAPTED",
                    "exact_den_reproduction": False,
                }
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
            )
        checkpoints = {
            0,
            config.steps_per_task // 3,
            2 * config.steps_per_task // 3,
            config.steps_per_task - 1,
        }
        curve: list[float] = []
        for step in range(config.steps_per_task):
            if new_index is not None and step == 4:
                model.expose_new_expert(new_index)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            current_x, current_y = data.sample(
                task_classes,
                config.batch_size,
                seed=seed * 100_000 + task_index * 10_000 + step,
                device=device,
                augment=True,
            )
            mode = (
                "all_active"
                if condition
                in {CIFARCondition.STATIC_LARGE, CIFARCondition.P4_HOMOGENEOUS}
                else "soft"
            )
            with _autocast(device, config.autocast_bfloat16):
                current_logits, current_decision = model(current_x, mode=mode)
                losses = [nn.functional.cross_entropy(current_logits, current_y)]
                probabilities = [current_decision.probabilities]
                if _uses_replay(condition) and task_index > 0:
                    replay_classes = tuple(value for group in tasks[:task_index] for value in group)
                    indices = data.replay_indices(replay_classes, config.replay_per_class)
                    replay_x, replay_y = data.sample(
                        replay_classes,
                        config.replay_batch_size,
                        seed=seed * 200_000 + task_index * 10_000 + step,
                        device=device,
                        augment=True,
                        restricted_indices=indices,
                    )
                    replay_logits, replay_decision = model(replay_x, mode=mode)
                    losses.append(nn.functional.cross_entropy(replay_logits, replay_y))
                    probabilities.append(replay_decision.probabilities)
                loss = torch.stack(losses).mean()
                if len(model.core.experts) > 1 and mode == "soft":
                    matrix = torch.stack(probabilities)
                    mean = matrix.mean(dim=0)
                    target = torch.full_like(mean, 1.0 / len(mean))
                    balance = (mean - target).square().sum()
                    entropy = -(matrix * matrix.clamp_min(1e-8).log()).sum(dim=1).mean()
                    loss = loss + config.balance_weight * balance + config.entropy_weight * entropy
                if ewc is not None:
                    loss = loss + ewc.penalty(model)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("non-finite CIFAR loss")
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            if step in checkpoints:
                curve.append(
                    _evaluate_cifar(
                        model,
                        data,
                        task_classes,
                        config,
                        device,
                        mode="hard" if len(model.core.experts) > 1 else "soft",
                        task_incremental=False,
                    )[0]
                )
        adaptation_curves.append(curve)
        if condition is CIFARCondition.EWC_STATIC:
            ewc = _estimate_fisher(
                model,
                data,
                task_classes,
                config,
                device,
                seed=seed + task_index * 1000,
                previous=ewc,
            )
        row: list[float] = []
        task_row: list[float] = []
        for eval_classes in tasks:
            row.append(
                _evaluate_cifar(
                    model,
                    data,
                    eval_classes,
                    config,
                    device,
                    mode="hard" if len(model.core.experts) > 1 else "soft",
                    task_incremental=False,
                )[0]
            )
            task_row.append(
                _evaluate_cifar(
                    model,
                    data,
                    eval_classes,
                    config,
                    device,
                    mode="hard" if len(model.core.experts) > 1 else "soft",
                    task_incremental=True,
                )[0]
            )
        accuracy_matrix.append(row)
        task_incremental_matrix.append(task_row)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gpu_seconds = time.perf_counter() - start
    routing_ablations = _routing_ablations(model, data, tasks, config, device)
    wall_time = _wall_time_benchmark(model, data, tasks[0], config, device)
    final = accuracy_matrix[-1]
    forgetting = _forgetting(accuracy_matrix)
    active_ratio = float(routing_ablations["HETERO_CONTEXT_ROUTE"]["compute_ratio"])
    payload: dict[str, Any] = {
        "schema_version": "5.0.0",
        "record_key": f"P5-CIFAR:{config.dataset}:{condition.value}:{seed}",
        "dataset": config.dataset,
        "condition": condition.value,
        "protocol": "CLASS_INCREMENTAL_SHARED_HEAD",
        "seed": seed,
        "order_seed": order_seed,
        "task_order": tasks,
        "accuracy_matrix": accuracy_matrix,
        "task_incremental_accuracy_matrix": task_incremental_matrix,
        "adaptation_curves": adaptation_curves,
        "final_accuracy": sum(final) / len(final),
        "final_task_incremental_accuracy": sum(task_incremental_matrix[-1]) / len(tasks),
        "forgetting": forgetting,
        "backward_transfer": _backward_transfer(accuracy_matrix),
        "routing_ablations": routing_ablations,
        "wall_time": wall_time,
        "structure_events": structure_events,
        "module_kinds": [kind.value for kind in model.core.kinds],
        "parameters_total": model.parameter_count,
        "active_compute_ratio": active_ratio,
        "gpu_seconds": gpu_seconds,
        "hard_budget_violation": model.parameter_count > config.parameter_cap,
        "finite": all(math.isfinite(value) for row in accuracy_matrix for value in row),
        "official_test_used": False,
        "config": asdict(config),
    }
    return payload


def _evaluate_cifar(
    model: CIFARModularOrganism,
    data: CIFARTrainOnly,
    classes: tuple[int, ...],
    config: CIFARTrainingConfig,
    device: torch.device,
    *,
    mode: str,
    task_incremental: bool,
    forced_index: int | None = None,
    random_index: int | None = None,
) -> tuple[float, ExperimentalRouteDecision]:
    model.eval()
    images, targets = data.evaluation(
        classes, device, maximum_per_class=config.evaluation_per_class
    )
    with torch.inference_mode(), _autocast(device, config.autocast_bfloat16):
        logits, decision = model(
            images,
            mode=mode,
            forced_index=forced_index,
            random_index=random_index,
        )
        if task_incremental:
            mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=device)
            mask[list(classes)] = False
            logits[:, mask] = -torch.inf
    accuracy = float((logits.argmax(dim=-1) == targets).float().mean().item())
    return accuracy, decision


def _routing_ablations(
    model: CIFARModularOrganism,
    data: CIFARTrainOnly,
    tasks: tuple[tuple[int, ...], ...],
    config: CIFARTrainingConfig,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    modes = {
        "HETERO_ALL_ACTIVE": "all_active",
        "HETERO_CONTEXT_ROUTE": "hard",
    }
    output: dict[str, dict[str, Any]] = {}
    forced_by_task: list[list[float]] = []
    for task in tasks:
        forced_by_task.append(
            [
                _evaluate_cifar(
                    model,
                    data,
                    task,
                    config,
                    device,
                    mode="hard",
                    task_incremental=False,
                    forced_index=index,
                )[0]
                for index in range(len(model.core.experts))
            ]
        )
    for name, mode in modes.items():
        accuracies: list[float] = []
        compute: list[float] = []
        selections: list[int] = []
        for task in tasks:
            accuracy, decision = _evaluate_cifar(
                model,
                data,
                task,
                config,
                device,
                mode=mode,
                task_incremental=False,
            )
            accuracies.append(accuracy)
            selections.append(decision.selected_indices[0])
            compute.append(_shared_compute_ratio(model, decision))
        output[name] = {
            "accuracy": sum(accuracies) / len(accuracies),
            "task_accuracies": accuracies,
            "compute_ratio": sum(compute) / len(compute),
            "selections": selections,
        }
    random_accuracy = sum(sum(row) / len(row) for row in forced_by_task) / len(tasks)
    oracle_accuracy = sum(max(row) for row in forced_by_task) / len(tasks)
    hard_ratio = float(output["HETERO_CONTEXT_ROUTE"]["compute_ratio"])
    output["HETERO_RANDOM_ROUTE"] = {
        "accuracy": random_accuracy,
        "task_accuracies": [sum(row) / len(row) for row in forced_by_task],
        "compute_ratio": hard_ratio,
    }
    output["HETERO_TASK_ORACLE"] = {
        "accuracy": oracle_accuracy,
        "task_accuracies": [max(row) for row in forced_by_task],
        "compute_ratio": hard_ratio,
        "task_id_required": True,
    }
    return output


def _shared_compute_ratio(
    model: CIFARModularOrganism, decision: ExperimentalRouteDecision
) -> float:
    expert_parameters = decision.total_parameters
    shared = model.parameter_count - expert_parameters
    return (shared + decision.active_parameters) / max(1, shared + expert_parameters)


def _wall_time_benchmark(
    model: CIFARModularOrganism,
    data: CIFARTrainOnly,
    classes: tuple[int, ...],
    config: CIFARTrainingConfig,
    device: torch.device,
) -> dict[str, float | int]:
    model.eval()
    images, _ = data.evaluation(
        classes,
        device,
        maximum_per_class=min(32, config.evaluation_per_class),
    )
    iterations = 60

    def measure(mode: str) -> float:
        with torch.inference_mode(), _autocast(device, config.autocast_bfloat16):
            for _ in range(10):
                model(images, mode=mode)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(iterations):
                model(images, mode=mode)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        return (time.perf_counter() - start) * 1000 / iterations

    all_active_ms = measure("all_active")
    hard_ms = measure("hard")
    return {
        "iterations": iterations,
        "batch_size": len(images),
        "all_active_ms": all_active_ms,
        "hard_top1_ms": hard_ms,
        "wall_speedup": all_active_ms / max(hard_ms, 1e-12),
    }


def _estimate_fisher(
    model: CIFARModularOrganism,
    data: CIFARTrainOnly,
    classes: tuple[int, ...],
    config: CIFARTrainingConfig,
    device: torch.device,
    *,
    seed: int,
    previous: OnlineEWC | None,
) -> OnlineEWC:
    fisher = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters()}
    model.eval()
    for batch_index in range(config.fisher_batches):
        model.zero_grad(set_to_none=True)
        images, targets = data.sample(
            classes,
            config.batch_size,
            seed=seed * 100 + batch_index,
            device=device,
            augment=False,
        )
        logits, _ = model(images, mode="soft")
        loss = nn.functional.cross_entropy(logits, targets)
        loss.backward()  # type: ignore[no-untyped-call]
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                fisher[name].add_(parameter.grad.detach().square())
    for value in fisher.values():
        value.div_(config.fisher_batches)
    if previous is not None:
        for name in fisher:
            if name in previous.fisher:
                fisher[name].add_(previous.fisher[name])
    means = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    return OnlineEWC(means, fisher, config.ewc_strength)


def _run_progressive(
    data: CIFARTrainOnly,
    config: CIFARTrainingConfig,
    device: torch.device,
    *,
    seed: int,
    order_seed: int,
) -> dict[str, Any]:
    seed_everything(seed)
    classes_total = config.tasks * config.classes_per_task
    order = data.class_order(order_seed)
    tasks = tuple(
        order[index : index + config.classes_per_task]
        for index in range(0, len(order), config.classes_per_task)
    )
    columns: list[CIFARModularOrganism] = []
    rows: list[list[float]] = []
    curves: list[list[float]] = []
    start = time.perf_counter()
    for task_index, task_classes in enumerate(tasks):
        seed_everything(seed + task_index * 101)
        model = CIFARModularOrganism(
            classes_total,
            config.model_dimension,
            (ModuleKind.MLP,),
            route_temperature=config.route_temperature,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        curve: list[float] = []
        checkpoints = {
            0,
            config.steps_per_task // 3,
            2 * config.steps_per_task // 3,
            config.steps_per_task - 1,
        }
        for step in range(config.steps_per_task):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            images, targets = data.sample(
                task_classes,
                config.batch_size,
                seed=seed * 100_000 + task_index * 10_000 + step,
                device=device,
                augment=True,
            )
            with _autocast(device, config.autocast_bfloat16):
                logits, _ = model(images, mode="soft")
                mask = torch.ones(classes_total, dtype=torch.bool, device=device)
                mask[list(task_classes)] = False
                logits[:, mask] = -torch.inf
                loss = nn.functional.cross_entropy(logits, targets)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
            if step in checkpoints:
                curve.append(
                    _evaluate_cifar(
                        model,
                        data,
                        task_classes,
                        config,
                        device,
                        mode="soft",
                        task_incremental=True,
                    )[0]
                )
        columns.append(model)
        curves.append(curve)
        row = []
        for eval_index, eval_classes in enumerate(tasks):
            if eval_index < len(columns):
                row.append(
                    _evaluate_cifar(
                        columns[eval_index],
                        data,
                        eval_classes,
                        config,
                        device,
                        mode="soft",
                        task_incremental=True,
                    )[0]
                )
            else:
                row.append(1.0 / config.classes_per_task)
        rows.append(row)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "schema_version": "5.0.0",
        "record_key": f"P5-CIFAR:{config.dataset}:PROGRESSIVE_TASK_AWARE:{seed}",
        "dataset": config.dataset,
        "condition": CIFARCondition.PROGRESSIVE_TASK_AWARE.value,
        "protocol": "TASK_INCREMENTAL_TASK_ID_REQUIRED",
        "seed": seed,
        "order_seed": order_seed,
        "task_order": tasks,
        "accuracy_matrix": rows,
        "adaptation_curves": curves,
        "final_accuracy": sum(rows[-1]) / len(rows[-1]),
        "forgetting": _forgetting(rows),
        "backward_transfer": _backward_transfer(rows),
        "parameters_total": sum(model.parameter_count for model in columns),
        "gpu_seconds": time.perf_counter() - start,
        "task_id_required": True,
        "hard_budget_violation": any(
            model.parameter_count > config.parameter_cap for model in columns
        ),
        "finite": all(math.isfinite(value) for row in rows for value in row),
        "official_test_used": False,
        "config": asdict(config),
    }


def _forgetting(matrix: list[list[float]]) -> float:
    tasks = len(matrix)
    if tasks < 2:
        return 0.0
    final = matrix[-1]
    return sum(
        max(matrix[stage][task] for stage in range(task, tasks)) - final[task]
        for task in range(tasks - 1)
    ) / (tasks - 1)


def _backward_transfer(matrix: list[list[float]]) -> float:
    tasks = len(matrix)
    if tasks < 2:
        return 0.0
    final = matrix[-1]
    return sum(final[task] - matrix[task][task] for task in range(tasks - 1)) / (tasks - 1)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()
