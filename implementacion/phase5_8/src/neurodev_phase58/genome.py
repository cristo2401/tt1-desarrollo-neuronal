"""Sustratos genéticos separables, heredables y causalmente ablacionables."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import torch
from torch import Tensor, nn


class GenomeKind(StrEnum):
    NONE = "NONE"
    FAST_HEAD = "FAST_HEAD"
    LOW_RANK_RESIDUAL = "LOW_RANK_RESIDUAL"
    ATTENTION = "ATTENTION"
    ATTENTION_RESIDUAL = "ATTENTION_RESIDUAL"


class InheritanceComponent(StrEnum):
    FULL = "FULL"
    ATTENTION_ONLY = "ATTENTION_ONLY"
    RESIDUAL_ONLY = "RESIDUAL_ONLY"
    HEAD_ONLY = "HEAD_ONLY"
    RESET = "RESET"


@dataclass(frozen=True, slots=True)
class GenomeSpec:
    kind: GenomeKind
    input_dimension: int = 16
    model_dimension: int = 48
    classes: int = 2
    rank: int = 8
    slots: int = 8
    attention_heads: int = 4
    output_scale: float = 0.6

    def __post_init__(self) -> None:
        if self.model_dimension % self.attention_heads:
            raise ValueError("model dimension must be divisible by attention heads")
        if self.rank < 1 or self.slots < 1:
            raise ValueError("rank and slots must be positive")
        if not 0.0 <= self.output_scale <= 1.0:
            raise ValueError("output scale must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class GenomeOutput:
    logits: Tensor
    attention_entropy: Tensor
    residual_gate: Tensor


def _pool_sequence(inputs: Tensor) -> Tensor:
    return torch.cat((inputs.mean(dim=1), inputs.amax(dim=1), inputs[:, -1]), dim=-1)


class FastEncoder(nn.Module):
    def __init__(self, spec: GenomeSpec) -> None:
        super().__init__()
        self.input_projection = nn.Linear(spec.input_dimension, spec.model_dimension)
        self.norm = nn.LayerNorm(spec.model_dimension)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded = torch.nn.functional.gelu(self.input_projection(inputs))
        encoded = cast(Tensor, self.norm(encoded))
        zero = encoded.new_zeros(())
        return encoded, zero, zero


class LowRankEncoder(nn.Module):
    def __init__(self, spec: GenomeSpec) -> None:
        super().__init__()
        self.input_projection = nn.Linear(spec.input_dimension, spec.model_dimension)
        self.norm = nn.LayerNorm(spec.model_dimension)
        self.adapter_down = nn.Linear(spec.model_dimension, spec.rank, bias=False)
        self.adapter_up = nn.Linear(spec.rank, spec.model_dimension, bias=False)
        self.residual_gate = nn.Parameter(torch.tensor(-0.75))
        nn.init.zeros_(self.adapter_up.weight)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded = torch.nn.functional.gelu(self.input_projection(inputs))
        normalized = cast(Tensor, self.norm(encoded))
        residual = self.adapter_up(torch.nn.functional.gelu(self.adapter_down(normalized)))
        gate = torch.sigmoid(self.residual_gate)
        output = encoded + gate * residual
        return output, output.new_zeros(()), gate


class AttentionEncoder(nn.Module):
    def __init__(self, spec: GenomeSpec) -> None:
        super().__init__()
        self.input_projection = nn.Linear(spec.input_dimension, spec.model_dimension)
        self.pre_norm = nn.LayerNorm(spec.model_dimension)
        self.attention = nn.MultiheadAttention(
            spec.model_dimension,
            spec.attention_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.memory_slots = nn.Parameter(
            torch.empty(spec.slots, spec.model_dimension)
        )
        nn.init.normal_(self.memory_slots, mean=0.0, std=0.02)
        self.attention_gate = nn.Parameter(torch.tensor(-0.50))

    def _attention(self, encoded: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        normalized = cast(Tensor, self.pre_norm(encoded))
        slots = self.memory_slots.unsqueeze(0).expand(encoded.shape[0], -1, -1)
        context = torch.cat((normalized, slots), dim=1)
        attended, weights = self.attention(
            normalized,
            context,
            context,
            need_weights=True,
            average_attn_weights=False,
        )
        gate = torch.sigmoid(self.attention_gate)
        output = encoded + gate * attended
        probabilities = weights.float().clamp_min(1.0e-8)
        entropy = -(probabilities * probabilities.log()).sum(dim=-1).mean()
        entropy = entropy / math.log(max(2, encoded.shape[1]))
        return output, entropy, gate

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded = torch.nn.functional.gelu(self.input_projection(inputs))
        return self._attention(encoded)


class AttentionResidualEncoder(AttentionEncoder):
    def __init__(self, spec: GenomeSpec) -> None:
        super().__init__(spec)
        dimension = spec.model_dimension
        self.adapter_norm = nn.LayerNorm(dimension)
        self.adapter_down = nn.Linear(dimension, spec.rank, bias=False)
        self.adapter_up = nn.Linear(spec.rank, dimension, bias=False)
        self.residual_norm = nn.LayerNorm(dimension)
        self.residual_up = nn.Linear(dimension, dimension * 2)
        self.residual_down = nn.Linear(dimension * 2, dimension)
        self.residual_gate = nn.Parameter(torch.tensor(-1.0))
        nn.init.zeros_(self.adapter_up.weight)
        nn.init.zeros_(self.residual_down.weight)
        nn.init.zeros_(self.residual_down.bias)

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        encoded = torch.nn.functional.gelu(self.input_projection(inputs))
        attended, entropy, attention_gate = self._attention(encoded)
        adapter_input = cast(Tensor, self.adapter_norm(attended))
        adapter = self.adapter_up(
            torch.nn.functional.gelu(self.adapter_down(adapter_input))
        )
        residual_input = cast(Tensor, self.residual_norm(attended + adapter))
        residual = self.residual_down(
            torch.nn.functional.gelu(self.residual_up(residual_input))
        )
        residual_gate = torch.sigmoid(self.residual_gate)
        output = attended + adapter + residual_gate * residual
        return output, entropy, 0.5 * (attention_gate + residual_gate)


class HeritableGenome(nn.Module):
    """Rama neural independiente cuya salida inicial es exactamente neutral."""

    def __init__(self, spec: GenomeSpec) -> None:
        super().__init__()
        self.spec = spec
        if spec.kind is GenomeKind.NONE:
            self.encoder: nn.Module | None = None
            self.head: nn.Linear | None = None
            return
        encoders: dict[GenomeKind, type[nn.Module]] = {
            GenomeKind.FAST_HEAD: FastEncoder,
            GenomeKind.LOW_RANK_RESIDUAL: LowRankEncoder,
            GenomeKind.ATTENTION: AttentionEncoder,
            GenomeKind.ATTENTION_RESIDUAL: AttentionResidualEncoder,
        }
        self.encoder = encoders[spec.kind](spec)
        self.head = nn.Linear(spec.model_dimension * 3, spec.classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs: Tensor) -> GenomeOutput:
        if self.encoder is None or self.head is None:
            return GenomeOutput(
                inputs.new_zeros((inputs.shape[0], self.spec.classes)),
                inputs.new_zeros(()),
                inputs.new_zeros(()),
            )
        encoded, entropy, gate = self.encoder(inputs)
        logits = self.head(_pool_sequence(encoded))
        return GenomeOutput(cast(Tensor, logits), entropy, gate)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def l2_rms(self) -> float:
        parameters = [parameter.detach().float().flatten() for parameter in self.parameters()]
        if not parameters:
            return 0.0
        flattened = torch.cat(parameters)
        return float(flattened.square().mean().sqrt().cpu())


def combine_logits(body_logits: Tensor, genome_output: GenomeOutput, spec: GenomeSpec) -> Tensor:
    return body_logits + spec.output_scale * genome_output.logits


def _belongs_to_component(name: str, component: InheritanceComponent) -> bool:
    if component is InheritanceComponent.FULL:
        return True
    if component is InheritanceComponent.RESET:
        return False
    if component is InheritanceComponent.HEAD_ONLY:
        return name.startswith(("head.", "encoder.input_projection."))
    if component is InheritanceComponent.ATTENTION_ONLY:
        return (
            name.startswith(
                (
                    "head.",
                    "encoder.input_projection.",
                    "encoder.pre_norm.",
                    "encoder.attention.",
                )
            )
            or name == "encoder.memory_slots"
            or name == "encoder.attention_gate"
        )
    return (
        name.startswith(("head.", "encoder.input_projection."))
        or "adapter" in name
        or "residual" in name
    )


def inherited_copy(
    source: HeritableGenome,
    component: InheritanceComponent,
    *,
    seed: int,
    device: torch.device,
) -> HeritableGenome:
    """Crea un genoma neutral y copia solo el componente preregistrado."""

    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        target = HeritableGenome(source.spec).to(device)
    source_state = source.state_dict()
    target_state = target.state_dict()
    selected = {
        name: copy.deepcopy(value)
        for name, value in source_state.items()
        if name in target_state and _belongs_to_component(name, component)
    }
    target_state.update(selected)
    target.load_state_dict(target_state)
    return target


def parameter_groups(genome: HeritableGenome) -> dict[str, int]:
    groups = {"attention": 0, "residual": 0, "head": 0, "other": 0}
    for name, parameter in genome.named_parameters():
        if "attention" in name:
            group = "attention"
        elif "adapter" in name or "residual" in name:
            group = "residual"
        elif name.startswith("head.") or "input_projection" in name:
            group = "head"
        else:
            group = "other"
        groups[group] += parameter.numel()
    return groups
