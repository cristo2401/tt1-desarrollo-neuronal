"""Bloques neuronales pequeños y prefabricados de la gramática Phase 5."""

from __future__ import annotations

from enum import StrEnum
from typing import cast

import torch
from torch import Tensor, nn

from neurodev_phase5.modules.signatures import ResetPolicy


class ModuleKind(StrEnum):
    IDENTITY = "IDENTITY"
    MLP = "MLP"
    CONV1D = "CONV1D"
    CONV2D = "CONV2D"
    RESIDUAL = "RESIDUAL"
    GRU_LITE = "GRU_LITE"
    STATE_CELL = "STATE_CELL"
    TEMPORAL_CONV = "TEMPORAL_CONV"
    ATTENTION_LITE = "ATTENTION_LITE"
    ADAPTER_SPATIAL_TO_SEQUENCE = "ADAPTER_SPATIAL_TO_SEQUENCE"
    LAYER_NORM = "LAYER_NORM"
    GROUP_NORM = "GROUP_NORM"


class IdentityModule(nn.Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return inputs


class MLPBlock(nn.Module):
    def __init__(self, dimension: int, hidden: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dimension, hidden), nn.GELU(), nn.Linear(hidden, dimension)
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.network(inputs))


class ResidualBlock(nn.Module):
    def __init__(self, dimension: int, hidden: int) -> None:
        super().__init__()
        self.body = MLPBlock(dimension, hidden)
        self.norm = nn.LayerNorm(dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.norm(inputs + self.body(inputs)))


class Conv1DBlock(nn.Module):
    """Convolución local que conserva el contrato BTD."""

    def __init__(self, dimension: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            dimension, dimension, kernel_size, padding=kernel_size // 2
        )
        self.norm = nn.LayerNorm(dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        output = self.conv(inputs.transpose(1, 2)).transpose(1, 2)
        return cast(Tensor, self.norm(torch.nn.functional.gelu(output)))


class Conv2DBlock(nn.Module):
    def __init__(self, channels: int, groups: int = 4) -> None:
        super().__init__()
        valid_groups = max(1, min(groups, channels))
        while channels % valid_groups:
            valid_groups -= 1
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.GroupNorm(valid_groups, channels)

    def forward(self, inputs: Tensor) -> Tensor:
        return torch.nn.functional.gelu(self.norm(self.conv(inputs)))


class AttentionLite(nn.Module):
    def __init__(self, dimension: int, heads: int = 2) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            dimension, heads, batch_first=True, dropout=0.0
        )
        self.norm = nn.LayerNorm(dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        attended, _ = self.attention(inputs, inputs, inputs, need_weights=False)
        return cast(Tensor, self.norm(inputs + attended))


class GRULite(nn.Module):
    """Estado efímero deliberadamente excluido de state_dict/checkpoints."""

    def __init__(
        self, dimension: int, reset_policy: ResetPolicy = ResetPolicy.PER_SEQUENCE
    ) -> None:
        super().__init__()
        self.cell = nn.GRU(dimension, dimension, batch_first=True)
        self.reset_policy = reset_policy
        self._ephemeral_state: Tensor | None = None

    @property
    def ephemeral_state(self) -> Tensor | None:
        return self._ephemeral_state

    def reset_state(self) -> None:
        self._ephemeral_state = None

    def forward(self, inputs: Tensor) -> Tensor:
        if self.reset_policy is ResetPolicy.PER_SAMPLE:
            self.reset_state()
        state = self._ephemeral_state
        if state is not None and state.shape[1] != inputs.shape[0]:
            state = None
        output, next_state = self.cell(inputs, state)
        self._ephemeral_state = next_state.detach()
        return cast(Tensor, output)


class StateCell(nn.Module):
    def __init__(
        self, dimension: int, reset_policy: ResetPolicy = ResetPolicy.PER_SEQUENCE
    ) -> None:
        super().__init__()
        self.projection = nn.Linear(dimension * 2, dimension)
        self.reset_policy = reset_policy
        self._ephemeral_state: Tensor | None = None

    @property
    def ephemeral_state(self) -> Tensor | None:
        return self._ephemeral_state

    def reset_state(self) -> None:
        self._ephemeral_state = None

    def forward(self, inputs: Tensor) -> Tensor:
        if self.reset_policy is ResetPolicy.PER_SAMPLE:
            self.reset_state()
        batch, _, dimension = inputs.shape
        state = self._ephemeral_state
        if state is None or state.shape != (batch, dimension):
            state = inputs.new_zeros((batch, dimension))
        outputs: list[Tensor] = []
        for step in inputs.unbind(dim=1):
            state = torch.tanh(self.projection(torch.cat((step, state), dim=-1)))
            outputs.append(state)
        self._ephemeral_state = state.detach()
        return torch.stack(outputs, dim=1)


class LayerNormModule(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.norm(inputs))


class GroupNormModule(nn.Module):
    def __init__(self, channels: int, groups: int = 4) -> None:
        super().__init__()
        valid_groups = max(1, min(groups, channels))
        while channels % valid_groups:
            valid_groups -= 1
        self.norm = nn.GroupNorm(valid_groups, channels)

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.norm(inputs))
