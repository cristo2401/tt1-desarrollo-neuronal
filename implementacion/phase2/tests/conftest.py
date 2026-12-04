from __future__ import annotations

import torch
from torch import nn

from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP


def populated_adamw(model: nn.Module, step: int = 7) -> torch.optim.AdamW:
    """Populate AdamW state deterministically without backward or optimizer.step."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    for offset, parameter in enumerate(model.parameters(), start=1):
        optimizer.state[parameter] = {
            "step": torch.tensor(float(step)),
            "exp_avg": torch.full_like(parameter, float(offset)),
            "exp_avg_sq": torch.full_like(parameter, float(offset * 10)),
        }
    return optimizer


def mlp_state(dtype: torch.dtype = torch.float64) -> OrganismState:
    torch.manual_seed(12)
    model = DynamicMLP(input_features=16, hidden_width=8, classes=3).to(dtype=dtype)
    optimizer = populated_adamw(model)
    return OrganismState(model, optimizer, initial_snapshot(model, ("hidden",)), global_step=7)
