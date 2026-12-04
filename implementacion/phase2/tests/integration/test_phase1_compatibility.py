from __future__ import annotations

import torch
from neurodev.core.specs import OrganismSpec
from neurodev.models.factory import build_organism
from neurodev.models.mlp import build_mlp_architecture

from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.compaction import parameter_count


def test_dynamic_mlp_matches_phase1_small_initialization_and_logits() -> None:
    seed = 20260821
    torch.manual_seed(seed)
    phase1 = build_organism(OrganismSpec("phase1_reference", build_mlp_architecture("small")))
    torch.manual_seed(seed)
    phase2 = DynamicMLP(784, 128, 10, second_hidden_width=64)
    mapping = {
        "model.linear_1.weight": "hidden.weight",
        "model.linear_1.bias": "hidden.bias",
        "model.linear_2.weight": "second_hidden.weight",
        "model.linear_2.bias": "second_hidden.bias",
        "model.classifier.weight": "output.weight",
        "model.classifier.bias": "output.bias",
    }
    phase1_state = phase1.state_dict()
    phase2_state = phase2.state_dict()
    for old_name, new_name in mapping.items():
        assert torch.equal(phase1_state[old_name], phase2_state[new_name])
    observations = torch.rand(16, 1, 28, 28)
    assert torch.equal(phase1(observations), phase2(observations))
    assert parameter_count(phase2) == 109_386
