"""MLP mínimo con máscara lógica y bloques residuales insertables."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn


class ResidualMLPBlock(nn.Module):
    active_gate: Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(width, width)
        self.activation = nn.ReLU()
        self.output_projection = nn.Linear(width, width)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)
        self.register_buffer("active_gate", torch.tensor(1.0), persistent=True)

    @property
    def active(self) -> bool:
        return bool(self.active_gate.item())

    def set_active(self, active: bool) -> None:
        """Activa o deriva el bloque sin perder su identidad ni sus parámetros."""
        self.active_gate.fill_(1.0 if active else 0.0)

    def forward(self, inputs: Tensor) -> Tensor:
        residual = cast(
            Tensor, self.output_projection(self.activation(self.input_projection(inputs)))
        )
        return inputs + self.active_gate.to(dtype=residual.dtype) * residual


class DynamicMLP(nn.Module):
    hidden_mask: Tensor

    def __init__(
        self,
        input_features: int = 784,
        hidden_width: int = 128,
        classes: int = 10,
        second_hidden_width: int | None = None,
    ) -> None:
        super().__init__()
        self.input_features = input_features
        self.classes = classes
        self.flatten = nn.Flatten()
        self.hidden = nn.Linear(input_features, hidden_width)
        self.activation = nn.ReLU()
        self.blocks = nn.ModuleList()
        self.second_hidden = (
            nn.Linear(hidden_width, second_hidden_width)
            if second_hidden_width is not None
            else None
        )
        self.activation2 = nn.ReLU()
        self.output = nn.Linear(second_hidden_width or hidden_width, classes)
        self.register_buffer("hidden_mask", torch.ones(hidden_width), persistent=True)

    @property
    def hidden_width(self) -> int:
        return self.hidden.out_features

    @property
    def consumer_width(self) -> int:
        """Output extent of the layer that directly consumes the widenable representation."""
        return self.second_hidden.out_features if self.second_hidden is not None else self.classes

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.activation(self.hidden(self.flatten(inputs)))
        hidden = hidden * self.hidden_mask
        for block in self.blocks:
            hidden = block(hidden)
        if self.second_hidden is not None:
            hidden = self.activation2(self.second_hidden(hidden))
        return cast(Tensor, self.output(hidden))
