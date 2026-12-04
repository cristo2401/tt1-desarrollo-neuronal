"""Contrato EWC estático y penalty computable sin ejecutar entrenamiento."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class EWCConfig:
    strength: float = 10.0
    online: bool = False
    task_aware: bool = False


class EWCReference:
    def __init__(
        self,
        parameters: dict[str, Tensor],
        fisher_diagonal: dict[str, Tensor],
        config: EWCConfig | None = None,
    ) -> None:
        if parameters.keys() != fisher_diagonal.keys():
            raise ValueError("EWC reference and Fisher keys disagree")
        self.parameters = {key: value.detach().clone() for key, value in parameters.items()}
        self.fisher = {key: value.detach().clone() for key, value in fisher_diagonal.items()}
        self.config = config or EWCConfig()

    def penalty(self, model: nn.Module) -> Tensor:
        terms: list[Tensor] = []
        for name, parameter in model.named_parameters():
            if name in self.parameters:
                terms.append(
                    (self.fisher[name] * (parameter - self.parameters[name]).square()).sum()
                )
        if not terms:
            return torch.zeros((), dtype=torch.float32)
        return 0.5 * self.config.strength * torch.stack(terms).sum()
