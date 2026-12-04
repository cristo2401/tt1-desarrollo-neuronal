import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from neurodev_galaxy2.arena import ArenaSplit, Mechanism, MechanisticDataset


@pytest.fixture
def diagnostic():
    path = Path(__file__).resolve().parents[1] / "tools/state_ablation.py"
    spec = importlib.util.spec_from_file_location("state_ablation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ExplicitTestMemory(nn.Module):
    def forward(self, tokens, state):
        if "cue" in state:
            score = state["cue"][:, 0] + tokens[:, :, 1].mean(1)
        else:
            score = tokens[:, :, 2].mean(1) - 0.25 * tokens[:, :, 3].mean(1)
        return torch.stack((-score, score), dim=-1), {"cue": tokens[:, :, 0].mean(1)[:, None]}, 1


class StatelessTestModel(nn.Module):
    def forward(self, tokens, state):
        score = tokens[:, :, 1].mean(1)
        return torch.stack((-score, score), dim=-1), {}, 0


def test_state_ablation_detects_actual_causal_memory(diagnostic):
    panel = MechanisticDataset(
        Mechanism.SET_EPISODIC, ArenaSplit.POSTFREEZE_ECOLOGY, seed=1309, examples=1024
    )
    result = diagnostic.state_interventions(ExplicitTestMemory(), panel, permutation_seed=7)
    assert result["first_call_accuracy"] == result["second_call_accuracy"] == 1
    assert result["natural_minus_reset"] > 0.3
    assert result["natural_minus_permuted"] > 0.15


def test_stateless_is_invariant_and_input_preserved(diagnostic):
    panel = MechanisticDataset(
        Mechanism.SET_EPISODIC, ArenaSplit.POSTFREEZE_ECOLOGY, seed=1310, examples=128
    )
    original = panel.tensors()
    result = diagnostic.state_interventions(StatelessTestModel(), panel, permutation_seed=8)
    assert result["natural_minus_reset"] == result["natural_minus_permuted"] == 0
    assert result["reset_max_logit_change"] == 0
    assert all(torch.equal(a, b) for a, b in zip(original, panel.tensors(), strict=True))


def test_non_episodic_panel_rejected(diagnostic):
    panel = MechanisticDataset(
        Mechanism.SET_COPY, ArenaSplit.POSTFREEZE_ECOLOGY, seed=1311, examples=32
    )
    with pytest.raises(ValueError, match="episodic"):
        diagnostic.state_interventions(StatelessTestModel(), panel, permutation_seed=8)
