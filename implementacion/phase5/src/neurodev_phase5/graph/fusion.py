"""Fusiones explícitas y no destructivas entre ramas compatibles."""

from __future__ import annotations

from enum import StrEnum
from typing import cast

import torch
from torch import Tensor, nn


class FusionKind(StrEnum):
    SUM = "SUM"
    GATED_SUM = "GATED_SUM"
    CONCAT_PROJECTION = "CONCAT_PROJECTION"


class SumFusion(nn.Module):
    def forward(self, branches: tuple[Tensor, ...]) -> Tensor:
        if not branches:
            raise ValueError("fusion requires branches")
        output = branches[0]
        for branch in branches[1:]:
            if branch.shape != output.shape:
                raise ValueError("SUM fusion requires identical branch shapes")
            output = output + branch
        return output


class GatedSumFusion(nn.Module):
    def __init__(self, branches: int, *, old_route_only: bool = False) -> None:
        super().__init__()
        initial = torch.ones(branches)
        if old_route_only:
            initial[1:] = 0.0
        self.gates = nn.Parameter(initial)

    def forward(self, branches: tuple[Tensor, ...]) -> Tensor:
        if len(branches) != self.gates.numel():
            raise ValueError("gate count and branch count disagree")
        output = torch.zeros_like(branches[0])
        for index, branch in enumerate(branches):
            if branch.shape != output.shape:
                raise ValueError("GATED_SUM requires identical branch shapes")
            output = output + self.gates[index] * branch
        return output


class ConcatProjectionFusion(nn.Module):
    def __init__(self, dimension: int, branches: int = 2) -> None:
        super().__init__()
        if branches < 2:
            raise ValueError("concat fusion requires at least two branches")
        self.dimension = dimension
        self.branches = branches
        self.projection = nn.Linear(dimension * branches, dimension)
        self.initialize_copy_old_route()

    def initialize_copy_old_route(self) -> None:
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.bias.zero_()
            self.projection.weight[:, : self.dimension].copy_(torch.eye(self.dimension))

    def forward(self, branches: tuple[Tensor, ...]) -> Tensor:
        if len(branches) != self.branches:
            raise ValueError("concat branch count mismatch")
        if any(branch.shape[:-1] != branches[0].shape[:-1] for branch in branches):
            raise ValueError("concat branches must share all non-feature dimensions")
        return cast(Tensor, self.projection(torch.cat(branches, dim=-1)))
