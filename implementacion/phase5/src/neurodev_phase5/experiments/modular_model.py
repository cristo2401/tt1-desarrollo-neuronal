"""Organismo secuencial heterogéneo con routing contextual batch-level."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from neurodev_phase5.modules.primitives import (
    AttentionLite,
    Conv1DBlock,
    GRULite,
    MLPBlock,
    ModuleKind,
    ResidualBlock,
    StateCell,
)
from neurodev_phase5.modules.signatures import ResetPolicy

EXPERIMENTAL_KINDS: tuple[ModuleKind, ...] = (
    ModuleKind.CONV1D,
    ModuleKind.GRU_LITE,
    ModuleKind.ATTENTION_LITE,
    ModuleKind.RESIDUAL,
)


@dataclass(frozen=True, slots=True)
class ExperimentalRouteDecision:
    mode: str
    selected_indices: tuple[int, ...]
    probabilities: Tensor
    active_parameters: int
    total_parameters: int
    active_flops: int
    all_flops: int


class ExperimentalAttentionExpert(nn.Module):
    """Bloque de atención pequeño completo: atención y FFN residual."""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.attention = AttentionLite(dimension, 2)
        self.feed_forward = ResidualBlock(dimension, dimension * 2)

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.feed_forward(self.attention(inputs)))


def build_expert(kind: ModuleKind, dimension: int) -> nn.Module:
    if kind is ModuleKind.MLP:
        return MLPBlock(dimension, dimension * 2)
    if kind is ModuleKind.RESIDUAL:
        return ResidualBlock(dimension, dimension * 2)
    if kind is ModuleKind.CONV1D:
        return Conv1DBlock(dimension, 3)
    if kind is ModuleKind.GRU_LITE:
        return GRULite(dimension, ResetPolicy.PER_SAMPLE)
    if kind is ModuleKind.STATE_CELL:
        return StateCell(dimension, ResetPolicy.PER_SAMPLE)
    if kind is ModuleKind.ATTENTION_LITE:
        return ExperimentalAttentionExpert(dimension)
    raise ValueError(f"unsupported experimental expert: {kind}")


def pool_sequence(sequence: Tensor) -> Tensor:
    return torch.cat((sequence.mean(dim=1), sequence.amax(dim=1), sequence[:, -1]), dim=-1)


def expert_parameter_count(kind: ModuleKind, dimension: int) -> int:
    return sum(parameter.numel() for parameter in build_expert(kind, dimension).parameters())


class HeterogeneousSequenceOrganism(nn.Module):
    """Máximo cuatro ramas; el router nunca recibe identidad de tarea."""

    def __init__(
        self,
        input_dimension: int,
        model_dimension: int,
        classes: int,
        kinds: tuple[ModuleKind, ...] = (ModuleKind.MLP,),
        *,
        maximum_branches: int = 4,
        route_temperature: float = 1.25,
    ) -> None:
        super().__init__()
        if not kinds or len(kinds) > maximum_branches:
            raise ValueError("organism requires one to maximum_branches experts")
        self.input_dimension = input_dimension
        self.model_dimension = model_dimension
        self.classes = classes
        self.maximum_branches = maximum_branches
        self.route_temperature = route_temperature
        self.kinds = list(kinds)
        self.stem = nn.Sequential(
            nn.Linear(input_dimension, model_dimension), nn.LayerNorm(model_dimension)
        )
        self.experts = nn.ModuleList(build_expert(kind, model_dimension) for kind in kinds)
        self.context_projection = nn.Sequential(
            nn.Linear(model_dimension * 4, model_dimension),
            nn.Tanh(),
            nn.Linear(model_dimension, maximum_branches),
        )
        self.head = nn.Linear(model_dimension * 3, classes)
        with torch.no_grad():
            final = cast(nn.Linear, self.context_projection[-1])
            final.weight.zero_()
            final.bias.zero_()

    def add_expert(self, kind: ModuleKind, state: dict[str, Tensor] | None = None) -> int:
        if len(self.experts) >= self.maximum_branches:
            raise RuntimeError("branch cap reached")
        module = build_expert(kind, self.model_dimension).to(next(self.parameters()).device)
        if state is not None:
            module.load_state_dict(state)
        self.experts.append(module)
        self.kinds.append(kind)
        new_index = len(self.experts) - 1
        with torch.no_grad():
            final = cast(nn.Linear, self.context_projection[-1])
            final.bias[new_index] = -8.0
        return new_index

    def expose_new_expert(self, index: int) -> None:
        with torch.no_grad():
            final = cast(nn.Linear, self.context_projection[-1])
            final.bias[index] = 0.0

    def route_probabilities(self, embedded: Tensor) -> Tensor:
        context = torch.cat(
            (
                embedded.mean(dim=(0, 1)),
                embedded.std(dim=(0, 1)),
                embedded[:, 0].mean(dim=0),
                embedded[:, -1].mean(dim=0),
            )
        )
        logits = self.context_projection(context)[: len(self.experts)]
        return torch.softmax(logits / self.route_temperature, dim=0)

    def forward(
        self,
        inputs: Tensor,
        *,
        mode: str = "soft",
        forced_index: int | None = None,
        disabled_indices: tuple[int, ...] = (),
        random_index: int | None = None,
    ) -> tuple[Tensor, ExperimentalRouteDecision]:
        embedded = cast(Tensor, self.stem(inputs))
        probabilities = self.route_probabilities(embedded)
        available = tuple(
            index for index in range(len(self.experts)) if index not in disabled_indices
        )
        if not available:
            raise ValueError("routing intervention disabled every expert")
        selected: tuple[int, ...]
        if forced_index is not None:
            if forced_index not in available:
                raise ValueError("forced expert is disabled or absent")
            selected = (forced_index,)
            effective_mode = "forced"
        elif mode == "hard":
            selected = (max(available, key=lambda index: float(probabilities[index].detach())),)
            effective_mode = mode
        elif mode == "random":
            selected = (
                available[0]
                if random_index is None
                else available[random_index % len(available)],
            )
            effective_mode = mode
        elif mode in {"soft", "all_active"}:
            selected = available
            effective_mode = mode
        else:
            raise ValueError(f"unknown route mode: {mode}")

        outputs = [self._expert_forward(index, embedded) for index in selected]
        if effective_mode == "all_active":
            weights = torch.ones(len(selected), device=inputs.device) / len(selected)
        elif effective_mode in {"hard", "forced", "random"}:
            weights = torch.ones(1, device=inputs.device)
        else:
            weights = probabilities[list(selected)]
            weights = weights / weights.sum()
        fused = torch.zeros_like(outputs[0])
        for weight, output in zip(weights, outputs, strict=True):
            fused = fused + weight * output
        logits = self.head(pool_sequence(fused))
        params = tuple(sum(p.numel() for p in module.parameters()) for module in self.experts)
        flops = tuple(max(1, value * 2) for value in params)
        return logits, ExperimentalRouteDecision(
            effective_mode,
            selected,
            probabilities,
            sum(params[index] for index in selected),
            sum(params),
            sum(flops[index] for index in selected),
            sum(flops),
        )

    def _expert_forward(self, index: int, embedded: Tensor) -> Tensor:
        expert = self.experts[index]
        if isinstance(expert, (GRULite, StateCell)):
            expert.reset_state()
        return cast(Tensor, expert(embedded))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class CandidateProbe(nn.Module):
    """Trial aislado: stem congelado y el mismo probe para cada tipo."""

    def __init__(
        self,
        stem: nn.Module,
        kind: ModuleKind,
        model_dimension: int,
        classes: int,
    ) -> None:
        super().__init__()
        self.stem = stem
        for parameter in self.stem.parameters():
            parameter.requires_grad_(False)
        self.expert = build_expert(kind, model_dimension)
        self.head = nn.Linear(model_dimension * 3, classes)

    def forward(self, inputs: Tensor) -> Tensor:
        with torch.no_grad():
            embedded = cast(Tensor, self.stem(inputs))
        if isinstance(self.expert, (GRULite, StateCell)):
            self.expert.reset_state()
        return cast(Tensor, self.head(pool_sequence(cast(Tensor, self.expert(embedded)))))
