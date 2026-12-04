"""Routers soft/hard y ejecutor que omite módulos inactivos físicamente."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from neurodev_phase5.routing.base import RoutingCondition, RoutingDecision, RoutingMode
from neurodev_phase5.routing.budgeted_topk import budgeted_topk, selection_mask


@dataclass(frozen=True, slots=True)
class RouterConfig:
    branches: int
    input_dimension: int
    temperature: float = 1.5
    top_k: int = 1
    flops_budget: int = 1_000_000
    condition: RoutingCondition = RoutingCondition.CONTEXTUAL

    def __post_init__(self) -> None:
        if self.branches < 2 or self.input_dimension <= 0:
            raise ValueError("router requires at least two branches and positive input size")
        if self.temperature <= 0 or not 1 <= self.top_k <= self.branches:
            raise ValueError("invalid router temperature or top-k")


class ContextRouter(nn.Module):
    def __init__(self, config: RouterConfig, *, preserve_old_route: bool = False) -> None:
        super().__init__()
        self.config = config
        self.projection = nn.Linear(config.input_dimension, config.branches)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        if preserve_old_route:
            with torch.no_grad():
                self.projection.bias.fill_(-20.0)
                self.projection.bias[0] = 20.0

    def probabilities(self, summary: Tensor) -> Tensor:
        if summary.ndim == 2:
            summary = summary.mean(dim=0)
        if summary.ndim != 1 or summary.shape[0] != self.config.input_dimension:
            raise ValueError("router summary has an invalid shape")
        return torch.softmax(self.projection(summary) / self.config.temperature, dim=-1)

    def decide(
        self,
        summary: Tensor,
        mode: RoutingMode,
        costs: tuple[int, ...],
        parameters: tuple[int, ...],
        *,
        immature_indices: tuple[int, ...] = (),
        development_step: int = 0,
        minimum_exposure_interval: int = 4,
    ) -> RoutingDecision:
        probabilities = self.probabilities(summary)
        if len(costs) != self.config.branches or len(parameters) != self.config.branches:
            raise ValueError("route metadata count mismatch")
        if mode is RoutingMode.ALL_ACTIVE or mode is RoutingMode.SOFT:
            selected = tuple(range(self.config.branches))
        else:
            selected = budgeted_topk(
                probabilities,
                costs,
                top_k=self.config.top_k,
                budget=self.config.flops_budget,
            )
            if immature_indices and development_step % minimum_exposure_interval == 0:
                forced = immature_indices[development_step % len(immature_indices)]
                selected = (forced, *tuple(index for index in selected if index != forced))[
                    : self.config.top_k
                ]
        mask = selection_mask(self.config.branches, selected, probabilities.device)
        return RoutingDecision(
            mode,
            selected,
            probabilities,
            mask,
            self.config.condition is RoutingCondition.TASK_ORACLE,
            sum(costs),
            sum(costs[index] for index in selected),
            sum(parameters),
            sum(parameters[index] for index in selected),
        )


class RouteGroupExecutor(nn.Module):
    def __init__(
        self,
        branches: tuple[nn.Module, ...],
        costs: tuple[int, ...],
        parameters: tuple[int, ...],
    ) -> None:
        super().__init__()
        if not 2 <= len(branches) <= 4:
            raise ValueError("route group must contain between two and four branches")
        if len(branches) != len(costs) or len(branches) != len(parameters):
            raise ValueError("route group metadata mismatch")
        self.branches = nn.ModuleList(branches)
        self.costs = costs
        self.parameters_per_branch = parameters

    def forward(self, inputs: Tensor, decision: RoutingDecision) -> Tensor:
        if decision.mode is RoutingMode.HARD:
            outputs = [self.branches[index](inputs) for index in decision.selected_indices]
            weights = decision.probabilities[list(decision.selected_indices)]
            weights = weights / weights.sum()
            output = torch.zeros_like(outputs[0])
            for weight, branch_output in zip(weights, outputs, strict=True):
                output = output + weight * branch_output
            return output
        outputs = [branch(inputs) for branch in self.branches]
        if decision.mode is RoutingMode.ALL_ACTIVE:
            weights = torch.full_like(decision.probabilities, 1.0 / len(outputs))
        else:
            weights = decision.probabilities
        output = torch.zeros_like(outputs[0])
        for weight, branch_output in zip(weights, outputs, strict=True):
            output = output + weight * branch_output
        return output
