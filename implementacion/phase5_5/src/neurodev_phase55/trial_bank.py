"""Banco empírico disjunto de utilidades de módulos para Phase 5.5."""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from neurodev_phase5.experiments.learned_suite import (
    LearnedStructuralNeedSuite,
    NeedVariant,
    SuitePartition,
)
from neurodev_phase5.tasks.structural_need_suite import StructuralNeed
from torch import Tensor, nn

from neurodev_phase55.modules import EXPERT_KINDS, ExpertKind, TrialProbe

DESCRIPTOR_NAMES: tuple[str, ...] = (
    "mean",
    "standard_deviation",
    "mean_absolute",
    "maximum_absolute",
    "lag_1_similarity",
    "lag_4_similarity",
    "endpoint_similarity",
    "first_quarter_energy",
    "last_quarter_energy",
    "temporal_difference_energy",
    "channel_mean_dispersion",
    "sequence_sum_dispersion",
)


@dataclass(frozen=True, slots=True)
class TrialBankConfig:
    sequence_length: int = 24
    input_dimension: int = 16
    model_dimension: int = 48
    batch_size: int = 192
    evaluation_size: int = 1536
    training_steps: int = 36
    learning_rate: float = 8.0e-4
    utility_cost_weight: float = 0.025
    parameter_reference: int = 100_000


@dataclass(frozen=True, slots=True)
class ExpertTrial:
    kind: str
    accuracy_initial: float
    accuracy_final: float
    accuracy_auc: float
    utility: float
    parameters: int
    training_seconds: float


@dataclass(frozen=True, slots=True)
class TrialRecord:
    record_id: str
    partition: str
    analysis_need: str
    seed: int
    variant: int
    intensity: float
    descriptors: tuple[float, ...]
    trials: tuple[ExpertTrial, ...]
    task_id_given_to_controller: bool = False

    def utility_vector(self) -> tuple[float, ...]:
        by_kind = {trial.kind: trial.utility for trial in self.trials}
        return tuple(by_kind[kind.value] for kind in EXPERT_KINDS)


def _cosine_mean(left: Tensor, right: Tensor) -> Tensor:
    numerator = (left * right).sum(dim=-1)
    denominator = left.norm(dim=-1) * right.norm(dim=-1)
    return cast(Tensor, (numerator / denominator.clamp_min(1.0e-8)).mean())


def batch_descriptors(observations: Tensor) -> tuple[float, ...]:
    """Resumir contenido bruto sin necesidad, variante, etiqueta ni task-ID."""

    if observations.ndim != 3 or observations.shape[1] < 8:
        raise ValueError("expected observations shaped [batch, time>=8, channels]")
    values = observations.float()
    quarter = values.shape[1] // 4
    descriptors = (
        values.mean(),
        values.std(),
        values.abs().mean(),
        values.abs().amax(),
        _cosine_mean(values[:, :-1], values[:, 1:]),
        _cosine_mean(values[:, :-4], values[:, 4:]),
        _cosine_mean(values[:, 0], values[:, -1]),
        values[:, :quarter].square().mean().sqrt(),
        values[:, -quarter:].square().mean().sqrt(),
        (values[:, 1:] - values[:, :-1]).square().mean().sqrt(),
        values.mean(dim=(0, 1)).std(),
        values.sum(dim=1).std(dim=0).mean(),
    )
    return tuple(float(value.detach().cpu()) for value in descriptors)


def _accuracy(model: nn.Module, observations: Tensor, targets: Tensor) -> float:
    model.eval()
    with torch.inference_mode():
        logits = cast(Tensor, model(observations))
        return float((logits.argmax(dim=-1) == targets).float().mean().cpu())


def _autocast_context(device: torch.device) -> Any:
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def run_expert_trial(
    *,
    suite: LearnedStructuralNeedSuite,
    need_variant: NeedVariant,
    partition: SuitePartition,
    kind: ExpertKind,
    stem: nn.Module,
    config: TrialBankConfig,
    device: torch.device,
    trial_seed: int,
) -> ExpertTrial:
    torch.manual_seed(trial_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(trial_seed)
    model = TrialProbe(copy.deepcopy(stem), kind, config.model_dimension).to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=1.0e-4,
    )
    evaluation = suite.sample(
        need_variant,
        config.evaluation_size,
        partition=partition,
        step=900_000,
        device=device,
    )
    checkpoints = {0, config.training_steps // 3, 2 * config.training_steps // 3}
    accuracies = [_accuracy(model, evaluation.observations, evaluation.targets)]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started_at = time.perf_counter()
    for step in range(config.training_steps):
        model.train()
        batch = suite.sample(
            need_variant,
            config.batch_size,
            partition=partition,
            step=step,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device):
            logits = model(batch.observations)
            loss = torch.nn.functional.cross_entropy(logits.float(), batch.targets)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step + 1 in checkpoints:
            accuracies.append(_accuracy(model, evaluation.observations, evaluation.targets))
    accuracies.append(_accuracy(model, evaluation.observations, evaluation.targets))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started_at
    parameters = sum(parameter.numel() for parameter in model.expert.parameters())
    auc = float(sum(accuracies) / len(accuracies))
    cost = math.log1p(parameters) / math.log1p(config.parameter_reference)
    utility = 0.55 * accuracies[-1] + 0.45 * auc - config.utility_cost_weight * cost
    return ExpertTrial(
        kind.value,
        accuracies[0],
        accuracies[-1],
        auc,
        utility,
        parameters,
        seconds,
    )


def build_trial_record(
    *,
    partition: SuitePartition,
    need: StructuralNeed,
    seed: int,
    variant: int,
    intensity: float,
    config: TrialBankConfig,
    device: torch.device,
) -> TrialRecord:
    suite = LearnedStructuralNeedSuite(
        seed=seed,
        sequence_length=config.sequence_length,
        dimension=config.input_dimension,
    )
    need_variant = NeedVariant(need, variant, intensity)
    probe = suite.sample(
        need_variant,
        config.evaluation_size,
        partition=partition,
        step=800_000,
        device=device,
    )
    torch.manual_seed(seed + variant * 17)
    stem = nn.Sequential(
        nn.Linear(config.input_dimension, config.model_dimension),
        nn.LayerNorm(config.model_dimension),
    ).to(device)
    trials = tuple(
        run_expert_trial(
            suite=suite,
            need_variant=need_variant,
            partition=partition,
            kind=kind,
            stem=stem,
            config=config,
            device=device,
            trial_seed=seed * 101 + variant * 29 + index,
        )
        for index, kind in enumerate(EXPERT_KINDS)
    )
    return TrialRecord(
        record_id=f"{partition.value}:s{seed}:n{need.value}:v{variant}:i{intensity:.2f}",
        partition=partition.value,
        analysis_need=need.value,
        seed=seed,
        variant=variant,
        intensity=intensity,
        descriptors=batch_descriptors(probe.observations),
        trials=trials,
    )


def write_records(records: list[TrialRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(asdict(record), sort_keys=True) + "\n")


def read_records(path: Path) -> list[TrialRecord]:
    records: list[TrialRecord] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            raw = json.loads(line)
            records.append(
                TrialRecord(
                    record_id=str(raw["record_id"]),
                    partition=str(raw["partition"]),
                    analysis_need=str(raw["analysis_need"]),
                    seed=int(raw["seed"]),
                    variant=int(raw["variant"]),
                    intensity=float(raw["intensity"]),
                    descriptors=tuple(float(value) for value in raw["descriptors"]),
                    trials=tuple(ExpertTrial(**trial) for trial in raw["trials"]),
                    task_id_given_to_controller=bool(raw["task_id_given_to_controller"]),
                )
            )
    return records
