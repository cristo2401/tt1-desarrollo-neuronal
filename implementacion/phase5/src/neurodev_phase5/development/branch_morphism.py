"""Inserción de rama con contribución exactamente nula y gestión de optimizer sin pasos."""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import torch
from torch import Tensor, nn


class GatedBranch(nn.Module):
    def __init__(self, old_route: nn.Module, new_route: nn.Module) -> None:
        super().__init__()
        self.old_route = old_route
        self.new_route = new_route
        self.new_branch_gate = nn.Parameter(torch.zeros(()))

    def forward(self, inputs: Tensor) -> Tensor:
        old_output = cast(Tensor, self.old_route(inputs))
        new_output = cast(Tensor, self.new_route(inputs))
        if new_output.shape != old_output.shape:
            raise ValueError("branch outputs must have identical signatures")
        return old_output + self.new_branch_gate * new_output


def register_new_module_parameters(
    optimizer: torch.optim.Optimizer, parameters: Iterable[nn.Parameter]
) -> tuple[int, ...]:
    existing = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    additions = tuple(parameter for parameter in parameters if id(parameter) not in existing)
    if additions:
        optimizer.add_param_group({"params": additions})
    return tuple(id(parameter) for parameter in additions)


def remove_module_parameters(
    optimizer: torch.optim.Optimizer, parameters: Iterable[nn.Parameter]
) -> None:
    removed = {id(parameter) for parameter in parameters}
    for group in optimizer.param_groups:
        group["params"] = [
            parameter for parameter in group["params"] if id(parameter) not in removed
        ]
    empty_groups = [group for group in optimizer.param_groups if not group["params"]]
    for group in empty_groups:
        optimizer.param_groups.remove(group)
    for parameter in tuple(optimizer.state):
        if id(parameter) in removed:
            del optimizer.state[parameter]
