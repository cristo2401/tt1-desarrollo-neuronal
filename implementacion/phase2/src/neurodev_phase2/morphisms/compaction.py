"""Contabilidad independiente para demostrar compactación física."""

from torch import nn


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
