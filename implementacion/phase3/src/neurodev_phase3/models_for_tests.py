"""Modelos deterministas mínimos compartidos por pruebas causales read-only."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn


class TinyProbeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.hidden.weight.copy_(torch.eye(2))

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.hidden(inputs))


class TransformBlock(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode

    def forward(self, inputs: Tensor) -> Tensor:
        if self.mode == "identity":
            return inputs
        if self.mode == "flip":
            return inputs.flip(dims=(1,))
        raise ValueError(self.mode)


class ControlledInterventionModel(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.block = TransformBlock(mode)

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.block(inputs) + self.anchor * 0)


class DuplicatedBranchModel(nn.Module):
    """Dos ramas idénticas permiten medir la baja importancia marginal de una copia."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.block = TransformBlock("identity")
        self.duplicate = TransformBlock("identity")

    def forward(self, inputs: Tensor) -> Tensor:
        combined = (self.block(inputs) + self.duplicate(inputs)) / 2
        return cast(Tensor, combined + self.anchor * 0)
