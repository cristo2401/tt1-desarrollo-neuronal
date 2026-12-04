"""Mecanismos comparables de estabilización de parámetros genéticos."""

from __future__ import annotations

from enum import StrEnum

import torch
from neurodev_phase58.genome import HeritableGenome
from torch import Tensor


class ConsolidationKind(StrEnum):
    DUAL = "DUAL"
    DIAGONAL_FISHER = "DIAGONAL_FISHER"
    SLOT_FISHER = "SLOT_FISHER"
    SYNAPTIC_INTELLIGENCE = "SYNAPTIC_INTELLIGENCE"
    EMA_SLOW = "EMA_SLOW"
    HOMEOSTATIC_SLOT = "HOMEOSTATIC_SLOT"


class GeneticConsolidator:
    def __init__(self, kind: ConsolidationKind, genome: HeritableGenome) -> None:
        self.kind = kind
        self.anchor = {
            name: parameter.detach().clone() for name, parameter in genome.named_parameters()
        }
        self.importance = {
            name: torch.zeros_like(parameter) for name, parameter in genome.named_parameters()
        }
        self.path_integral = {
            name: torch.zeros_like(parameter) for name, parameter in genome.named_parameters()
        }
        self.before_step = {
            name: parameter.detach().clone() for name, parameter in genome.named_parameters()
        }
        self.ema = {
            name: parameter.detach().clone() for name, parameter in genome.named_parameters()
        }
        self.novelty = 1.0
        self.forgetting = 0.0
        self.mean_plasticity = 1.0

    def penalty(self, genome: HeritableGenome) -> Tensor:
        reference = next(genome.parameters(), None)
        if reference is None or self.kind is ConsolidationKind.DUAL:
            return torch.zeros((), device=reference.device if reference is not None else None)
        penalty = reference.new_zeros(())
        for name, parameter in genome.named_parameters():
            if self.kind is ConsolidationKind.EMA_SLOW:
                weight = torch.ones_like(parameter)
                target = self.ema[name]
            else:
                weight = self.importance[name]
                target = self.anchor[name]
                if self.kind is ConsolidationKind.SLOT_FISHER and "memory_slots" not in name:
                    weight = torch.zeros_like(weight)
            penalty = penalty + (weight * (parameter - target).square()).mean()
        strength = 0.10
        if self.kind is ConsolidationKind.HOMEOSTATIC_SLOT:
            strength = 0.04 + 0.35 * min(1.0, self.forgetting * 8.0)
        elif self.kind is ConsolidationKind.EMA_SLOW:
            strength = 0.035
        return strength * penalty

    def prepare_step(self, genome: HeritableGenome) -> None:
        for name, parameter in genome.named_parameters():
            self.before_step[name] = parameter.detach().clone()

    def transform_gradients(self, genome: HeritableGenome) -> None:
        if self.kind is not ConsolidationKind.HOMEOSTATIC_SLOT:
            self.mean_plasticity = 1.0
            return
        base = max(0.15, min(1.0, 0.30 + 0.65 * self.novelty - 1.25 * self.forgetting))
        values: list[float] = []
        for name, parameter in genome.named_parameters():
            if parameter.grad is None:
                continue
            gate = base
            if "memory_slots" in name:
                gate *= 0.70
            elif name.startswith("head."):
                gate = min(1.0, gate * 1.25)
            protection = 1.0 / (1.0 + 4.0 * float(self.importance[name].mean()))
            gate *= protection
            parameter.grad.mul_(gate)
            values.append(gate)
        self.mean_plasticity = sum(values) / len(values) if values else 0.0

    def after_step(self, genome: HeritableGenome) -> None:
        for name, parameter in genome.named_parameters():
            if self.kind is ConsolidationKind.SYNAPTIC_INTELLIGENCE:
                delta = parameter.detach() - self.before_step[name]
                gradient = parameter.grad.detach() if parameter.grad is not None else 0.0
                self.path_integral[name].add_((-gradient * delta).clamp_min(0.0))
            if self.kind is ConsolidationKind.EMA_SLOW:
                self.ema[name].mul_(0.995).add_(parameter.detach(), alpha=0.005)

    def end_task(
        self,
        genome: HeritableGenome,
        fisher: dict[str, Tensor],
        *,
        novelty: float,
        forgetting: float,
    ) -> None:
        self.novelty = novelty
        self.forgetting = forgetting
        for name, parameter in genome.named_parameters():
            if self.kind is ConsolidationKind.SYNAPTIC_INTELLIGENCE:
                displacement = (parameter.detach() - self.anchor[name]).square() + 1.0e-4
                estimate = self.path_integral[name] / displacement
                self.path_integral[name].zero_()
            else:
                estimate = fisher[name]
            self.importance[name].mul_(0.90).add_(estimate, alpha=0.10)
            self.importance[name].clamp_(0.0, 10.0)
            self.anchor[name] = parameter.detach().clone()

