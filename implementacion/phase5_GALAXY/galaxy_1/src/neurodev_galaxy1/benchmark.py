"""Paired functional benchmark of compiled programs against native SOL.1 skills."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import torch
from neurodev_phase5sol.primitives import (
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)
from neurodev_phase5sol1.arena import CapabilityDataset
from neurodev_phase5sol1.contracts import SkillABI, SkillKind, canonical_coords
from neurodev_phase5sol1.skill_library import SkillLibrary
from torch import Tensor, nn
from torch.nn import functional

from .compiler import CompiledProgram
from .dsl import ProgramBudget, ProgramSpec
from .templates import ReferenceProgram, native_skill, reference_program, shuffled_program


class BenchmarkCondition(StrEnum):
    NOOP = "NOOP"
    NATIVE_SOL = "NATIVE_SOL"
    GALAXY_PROGRAM = "GALAXY_PROGRAM"
    SHUFFLED_PROGRAM = "SHUFFLED_PROGRAM"


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    batch_size: int = 64
    updates: int = 64
    evaluation_interval: int = 16
    learning_rate: float = 2e-3
    weight_decay: float = 8e-5
    gradient_clip: float = 3.0
    activation_gain: float = 0.25

    def __post_init__(self) -> None:
        if min(self.batch_size, self.updates, self.evaluation_interval) < 1:
            raise ValueError("benchmark integer settings must be positive")
        if self.updates % self.evaluation_interval:
            raise ValueError("updates must be divisible by evaluation_interval")
        if self.learning_rate <= 0.0 or self.gradient_clip <= 0.0:
            raise ValueError("optimization scales must be positive")
        if not 0.0 < self.activation_gain < 1.0:
            raise ValueError("activation gain must lie in (0,1)")


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    condition: BenchmarkCondition
    curve: tuple[float, ...]
    acquisition_auc: float
    endpoint_accuracy: float
    frozen_accuracy: float
    active_parameters: int
    resident_parameters: int
    training_examples: int
    gain: float
    model_sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "condition": self.condition.value,
            "curve": list(self.curve),
            "acquisition_auc": self.acquisition_auc,
            "endpoint_accuracy": self.endpoint_accuracy,
            "frozen_accuracy": self.frozen_accuracy,
            "active_parameters": self.active_parameters,
            "resident_parameters": self.resident_parameters,
            "training_examples": self.training_examples,
            "gain": self.gain,
            "model_sha256": self.model_sha256,
        }


class BenchmarkOrganism(nn.Module):
    """All branches are resident; a condition changes only the active route."""

    def __init__(
        self,
        program: ProgramSpec,
        native_kind: SkillKind,
        *,
        activation_gain: float,
        budget: ProgramBudget | None = None,
    ) -> None:
        super().__init__()
        # Fresh phenotype is initialized before structural branches in every condition.
        self.input_norm = nn.LayerNorm(48)
        self.adapter_down = nn.Linear(48, 12)
        self.adapter_up = nn.Linear(12, 48)
        self.head_norm = nn.LayerNorm(48)
        self.head = nn.Linear(48, 2)
        self.native_kind = native_kind
        self.native = SkillLibrary(SkillABI.reference())
        self.prototypes = nn.Parameter(torch.empty(8, 48))
        nn.init.normal_(self.prototypes, mean=0.0, std=0.02)
        self.program = CompiledProgram(program, budget)
        self.shuffled_spec = shuffled_program(program)
        self.shuffled = CompiledProgram(self.shuffled_spec, budget)
        raw_gain = math.atanh(activation_gain)
        self.gains = nn.ParameterDict(
            {
                BenchmarkCondition.NATIVE_SOL.value: nn.Parameter(torch.tensor(raw_gain)),
                BenchmarkCondition.GALAXY_PROGRAM.value: nn.Parameter(torch.tensor(raw_gain)),
                BenchmarkCondition.SHUFFLED_PROGRAM.value: nn.Parameter(torch.tensor(raw_gain)),
            }
        )
        if self.program.audit.parameter_count != self.shuffled.audit.parameter_count:
            raise RuntimeError("shuffled control must preserve program parameter count")

    def forward(self, batch: PrimitiveBatch, condition: BenchmarkCondition) -> Tensor:
        valid = batch.valid.unsqueeze(-1)
        masked = batch.values.masked_fill(~valid, 0.0)
        adapter = self.adapter_up(functional.gelu(self.adapter_down(self.input_norm(masked))))
        base = torch.where(valid, batch.values + adapter, batch.values)
        working = batch.with_values(base)
        if condition is BenchmarkCondition.NOOP:
            hidden = base
        elif condition is BenchmarkCondition.NATIVE_SOL:
            result = self.native(self.native_kind, working, self.prototypes)
            gain = torch.tanh(self.gains[condition.value])
            hidden = torch.where(valid, base + gain * result.delta, base)
        elif condition is BenchmarkCondition.GALAXY_PROGRAM:
            gain = torch.tanh(self.gains[condition.value])
            hidden = torch.where(valid, base + gain * self.program(working), base)
        elif condition is BenchmarkCondition.SHUFFLED_PROGRAM:
            gain = torch.tanh(self.gains[condition.value])
            hidden = torch.where(valid, base + gain * self.shuffled(working), base)
        else:  # pragma: no cover
            raise AssertionError(condition)
        pooled = working.masked_mean(hidden)
        return cast(Tensor, self.head(self.head_norm(pooled)))

    def active_parameters(self, condition: BenchmarkCondition) -> int:
        fresh = sum(
            parameter.numel()
            for module in (
                self.input_norm,
                self.adapter_down,
                self.adapter_up,
                self.head_norm,
                self.head,
            )
            for parameter in module.parameters()
        )
        if condition is BenchmarkCondition.NOOP:
            return fresh
        if condition is BenchmarkCondition.NATIVE_SOL:
            module = self.native.modules_by_kind[self.native_kind.value]
            branch = sum(parameter.numel() for parameter in module.parameters()) + 1
            if self.native_kind is SkillKind.GATED_MEMORY:
                branch += self.prototypes.numel()
            return fresh + branch
        branch_module = (
            self.program
            if condition is BenchmarkCondition.GALAXY_PROGRAM
            else self.shuffled
        )
        return fresh + sum(parameter.numel() for parameter in branch_module.parameters()) + 1


def run_benchmark_trial(
    condition: BenchmarkCondition,
    program_kind: ReferenceProgram,
    train: CapabilityDataset,
    report: CapabilityDataset,
    frozen: CapabilityDataset,
    schedule: tuple[tuple[int, ...], ...],
    *,
    model_seed: int,
    device: torch.device,
    config: BenchmarkConfig,
    budget: ProgramBudget | None = None,
) -> BenchmarkResult:
    program = reference_program(program_kind)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_seed)
        organism = BenchmarkOrganism(
            program,
            native_skill(program_kind),
            activation_gain=config.activation_gain,
            budget=budget,
        ).to(device)
    optimizer = torch.optim.AdamW(
        organism.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    curve = [_evaluate(organism, report, condition, device)]
    examples = 0
    for update, indices in enumerate(schedule, start=1):
        batch = _stack(train, indices)
        primitive = _primitive(batch, device)
        target = batch["target"].to(device)
        organism.train()
        optimizer.zero_grad(set_to_none=True)
        loss = functional.cross_entropy(organism(primitive, condition), target)
        torch.autograd.backward(loss)
        nn.utils.clip_grad_norm_(organism.parameters(), config.gradient_clip)
        optimizer.step()
        examples += int(target.numel())
        if update % config.evaluation_interval == 0:
            curve.append(_evaluate(organism, report, condition, device))
    endpoint = curve[-1]
    frozen_accuracy = _evaluate(organism, frozen, condition, device)
    gain = 0.0
    if condition is not BenchmarkCondition.NOOP:
        gain = float(torch.tanh(organism.gains[condition.value]).detach().cpu().item())
    return BenchmarkResult(
        condition=condition,
        curve=tuple(curve),
        acquisition_auc=_normalized_auc(curve),
        endpoint_accuracy=endpoint,
        frozen_accuracy=frozen_accuracy,
        active_parameters=organism.active_parameters(condition),
        resident_parameters=sum(parameter.numel() for parameter in organism.parameters()),
        training_examples=examples,
        gain=gain,
        model_sha256=_model_sha256(organism),
    )


def paired_schedule(
    dataset: CapabilityDataset, *, updates: int, batch_size: int, seed: int
) -> tuple[tuple[int, ...], ...]:
    generator = torch.Generator().manual_seed(seed)
    pool: list[int] = []
    result: list[tuple[int, ...]] = []
    while len(result) < updates:
        if len(pool) < batch_size:
            pool.extend(torch.randperm(len(dataset), generator=generator).tolist())
        result.append(tuple(pool[:batch_size]))
        del pool[:batch_size]
    return tuple(result)


@torch.inference_mode()
def _evaluate(
    organism: BenchmarkOrganism,
    dataset: CapabilityDataset,
    condition: BenchmarkCondition,
    device: torch.device,
) -> float:
    organism.eval()
    batch = _stack(dataset, tuple(range(len(dataset))))
    target = batch["target"].to(device)
    logits = organism(_primitive(batch, device), condition)
    return float((logits.argmax(dim=1) == target).float().mean().item())


def _stack(dataset: CapabilityDataset, indices: tuple[int, ...]) -> dict[str, Tensor]:
    samples = [dataset[index] for index in indices]
    return {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}


def _primitive(batch: dict[str, Tensor], device: torch.device) -> PrimitiveBatch:
    layout = PrimitiveLayout(int(batch["layout"][0].item()))
    source = {
        PrimitiveLayout.SET: PrimitiveSource.CONTROL,
        PrimitiveLayout.SEQUENCE: PrimitiveSource.TEMPORAL,
        PrimitiveLayout.GRID: PrimitiveSource.VISION,
    }[layout]
    values = batch["tokens"].to(device)
    valid = batch["valid"].to(device)
    return primitive_batch(
        values,
        role=PrimitiveRole.PHENOTYPE,
        layout=layout,
        source_type=source,
        valid=valid,
        coords=canonical_coords(layout, values.shape[0], like=values),
    )


def _normalized_auc(curve: list[float]) -> float:
    return sum((curve[index] + curve[index + 1]) * 0.5 for index in range(len(curve) - 1)) / (
        len(curve) - 1
    )


def _model_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(cpu.dtype).encode())
        digest.update(str(tuple(cpu.shape)).encode())
        digest.update(cpu.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
