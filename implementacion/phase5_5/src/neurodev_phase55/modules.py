"""Gramática prefabricada ampliada y organismo modular Phase 5.5."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import torch
from torch import Tensor, nn


class ExpertKind(StrEnum):
    MLP = "MLP"
    CONV1D = "CONV1D"
    DILATED_CONV = "DILATED_CONV"
    GRU = "GRU"
    ATTENTION = "ATTENTION"
    RESIDUAL = "RESIDUAL"
    GATED_RESIDUAL = "GATED_RESIDUAL"


EXPERT_KINDS: tuple[ExpertKind, ...] = tuple(ExpertKind)


class TokenMLP(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimension, dimension * 2),
            nn.GELU(),
            nn.Linear(dimension * 2, dimension),
            nn.LayerNorm(dimension),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.network(inputs))


class LocalConv(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dimension, dimension, 3, padding=1)
        self.norm = nn.LayerNorm(dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.conv(inputs.transpose(1, 2)).transpose(1, 2)
        return cast(Tensor, self.norm(torch.nn.functional.gelu(output)))


class DilatedResidualConv(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.first = nn.Conv1d(dimension, dimension, 3, padding=2, dilation=2)
        self.second = nn.Conv1d(dimension, dimension, 3, padding=4, dilation=4)
        self.norm = nn.LayerNorm(dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        sequence = inputs.transpose(1, 2)
        output = torch.nn.functional.gelu(self.first(sequence))
        output = self.second(output).transpose(1, 2)
        return cast(Tensor, self.norm(inputs + output))


class GRUExpert(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.gru = nn.GRU(dimension, dimension, batch_first=True)
        self.norm = nn.LayerNorm(dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        output, _ = self.gru(inputs)
        return cast(Tensor, self.norm(output))


class AttentionExpert(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.pre = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, 4, batch_first=True, dropout=0.0)
        self.post = nn.LayerNorm(dimension)
        self.feed_forward = nn.Sequential(
            nn.Linear(dimension, dimension * 2),
            nn.GELU(),
            nn.Linear(dimension * 2, dimension),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        normalized = self.pre(inputs)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        first = inputs + attended
        return cast(Tensor, self.post(first + self.feed_forward(self.post(first))))


class ResidualMLP(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.pre = nn.LayerNorm(dimension)
        self.body = nn.Sequential(
            nn.Linear(dimension, dimension * 3),
            nn.GELU(),
            nn.Linear(dimension * 3, dimension),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, inputs + self.body(self.pre(inputs)))


class GatedResidualMLP(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.pre = nn.LayerNorm(dimension)
        self.up = nn.Linear(dimension, dimension * 2)
        self.gate = nn.Linear(dimension, dimension * 2)
        self.down = nn.Linear(dimension * 2, dimension)
        self.residual_gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, inputs: Tensor) -> Tensor:
        normalized = self.pre(inputs)
        hidden = torch.nn.functional.silu(self.up(normalized)) * torch.sigmoid(
            self.gate(normalized)
        )
        return cast(Tensor, inputs + torch.sigmoid(self.residual_gate) * self.down(hidden))


def build_expert(kind: ExpertKind, dimension: int) -> nn.Module:
    factories: dict[ExpertKind, type[nn.Module]] = {
        ExpertKind.MLP: TokenMLP,
        ExpertKind.CONV1D: LocalConv,
        ExpertKind.DILATED_CONV: DilatedResidualConv,
        ExpertKind.GRU: GRUExpert,
        ExpertKind.ATTENTION: AttentionExpert,
        ExpertKind.RESIDUAL: ResidualMLP,
        ExpertKind.GATED_RESIDUAL: GatedResidualMLP,
    }
    return factories[kind](dimension)


def pool_sequence(inputs: Tensor) -> Tensor:
    return torch.cat((inputs.mean(dim=1), inputs.amax(dim=1), inputs[:, -1]), dim=-1)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    selected: tuple[int, ...]
    probabilities: Tensor
    active_parameters: int
    total_expert_parameters: int


class JointModularOrganism(nn.Module):
    def __init__(
        self,
        input_dimension: int = 16,
        model_dimension: int = 48,
        classes: int = 2,
        kinds: tuple[ExpertKind, ...] = (ExpertKind.MLP,),
        maximum_branches: int = 6,
        route_temperature: float = 1.2,
    ) -> None:
        super().__init__()
        if not kinds or len(kinds) > maximum_branches:
            raise ValueError("invalid initial anatomy")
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
        self.router = nn.Sequential(
            nn.Linear(model_dimension * 4, model_dimension),
            nn.Tanh(),
            nn.Linear(model_dimension, maximum_branches),
        )
        self.head = nn.Linear(model_dimension * 3, classes)
        with torch.no_grad():
            final = cast(nn.Linear, self.router[-1])
            final.weight.zero_()
            final.bias.zero_()

    def add_expert(self, kind: ExpertKind) -> int:
        if len(self.experts) >= self.maximum_branches:
            raise RuntimeError("maximum branch count reached")
        module = build_expert(kind, self.model_dimension).to(next(self.parameters()).device)
        self.experts.append(module)
        self.kinds.append(kind)
        index = len(self.experts) - 1
        with torch.no_grad():
            cast(nn.Linear, self.router[-1]).bias[index] = -20.0
        return index

    def expose(self, index: int) -> None:
        with torch.no_grad():
            cast(nn.Linear, self.router[-1]).bias[index] = 0.0

    def probabilities(self, embedded: Tensor) -> Tensor:
        summary = torch.cat(
            (
                embedded.mean(dim=(0, 1)),
                embedded.std(dim=(0, 1)),
                embedded[:, 0].mean(dim=0),
                embedded[:, -1].mean(dim=0),
            )
        )
        logits = self.router(summary)[: len(self.experts)] / self.route_temperature
        return torch.softmax(logits, dim=0)

    def forward(
        self,
        inputs: Tensor,
        *,
        mode: str = "soft",
        forced_index: int | None = None,
        disabled: tuple[int, ...] = (),
    ) -> tuple[Tensor, RouteDecision]:
        embedded = cast(Tensor, self.stem(inputs))
        probabilities = self.probabilities(embedded)
        available = tuple(index for index in range(len(self.experts)) if index not in disabled)
        if not available:
            raise ValueError("all experts disabled")
        selected: tuple[int, ...]
        if forced_index is not None:
            selected = (forced_index,)
        elif mode == "hard":
            selected = (max(available, key=lambda index: float(probabilities[index].detach())),)
        elif mode in {"soft", "all_active"}:
            selected = available
        else:
            raise ValueError(f"unknown route mode: {mode}")
        outputs = [cast(Tensor, self.experts[index](embedded)) for index in selected]
        if mode == "all_active":
            weights = torch.ones(len(selected), device=inputs.device) / len(selected)
        elif mode == "soft" and forced_index is None:
            weights = probabilities[list(selected)]
            weights = weights / weights.sum()
        else:
            weights = torch.ones(1, device=inputs.device)
        fused = torch.zeros_like(outputs[0])
        for weight, output in zip(weights, outputs, strict=True):
            fused = fused + weight * output
        logits = self.head(pool_sequence(fused))
        counts = tuple(sum(p.numel() for p in module.parameters()) for module in self.experts)
        return logits, RouteDecision(
            selected,
            probabilities,
            sum(counts[index] for index in selected),
            sum(counts),
        )

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class TrialProbe(nn.Module):
    def __init__(self, stem: nn.Module, kind: ExpertKind, dimension: int) -> None:
        super().__init__()
        self.stem = stem
        for parameter in self.stem.parameters():
            parameter.requires_grad_(False)
        self.expert = build_expert(kind, dimension)
        self.head = nn.Linear(dimension * 3, 2)

    def forward(self, inputs: Tensor) -> Tensor:
        with torch.no_grad():
            embedded = cast(Tensor, self.stem(inputs))
        return cast(Tensor, self.head(pool_sequence(cast(Tensor, self.expert(embedded)))))
