"""Adapters explícitos: ningún cambio de layout ocurre silenciosamente."""

from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn


class SpatialToSequenceAdapter(nn.Module):
    """BCHW -> BTD con T=H*W y proyección C->D."""

    def __init__(self, input_channels: int, output_dimension: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_channels, output_dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        tokens = inputs.permute(0, 2, 3, 1).reshape(inputs.shape[0], -1, inputs.shape[1])
        return cast(Tensor, self.projection(tokens))


def initialize_projection_identity(projection: nn.Linear) -> None:
    with torch.no_grad():
        projection.weight.zero_()
        projection.bias.zero_()
        diagonal = min(projection.in_features, projection.out_features)
        projection.weight[:diagonal, :diagonal].copy_(torch.eye(diagonal))
