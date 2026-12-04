from __future__ import annotations

import torch
from torch import Tensor, nn

from neurodev_phase3.explainability.interventions import (
    InterventionPlan,
    InterventionRunner,
)
from neurodev_phase3.explainability.probe_set import ProbeSet
from neurodev_phase3.models_for_tests import (
    ControlledInterventionModel,
    DuplicatedBranchModel,
)


def _optimizer(model: nn.Module) -> torch.optim.AdamW:
    optimizer = torch.optim.AdamW(model.parameters())
    for parameter in model.parameters():
        optimizer.state[parameter] = {
            "step": torch.tensor(3.0),
            "exp_avg": torch.ones_like(parameter),
            "exp_avg_sq": torch.ones_like(parameter),
        }
    return optimizer


def _probe(targets_for_flipped: bool) -> ProbeSet:
    observations = torch.tensor([[4.0, -1.0], [-2.0, 3.0], [5.0, 1.0]])
    logits = observations.flip(1) if targets_for_flipped else observations
    return ProbeSet("controlled", "validation", observations, logits.argmax(1))


def test_intervention_restores_model_exactly() -> None:
    model = ControlledInterventionModel("flip")
    report = InterventionRunner().run(
        model,
        _optimizer(model),
        _probe(True),
        InterventionPlan("i1", "block", "block", module_parameters=1),
    )
    assert report.model_restored
    assert report.optimizer_restored
    assert report.rng_restored


def test_intervention_does_not_change_optimizer() -> None:
    model = ControlledInterventionModel("flip")
    report = InterventionRunner().run(
        model,
        _optimizer(model),
        _probe(True),
        InterventionPlan("optimizer", "block", "block", module_parameters=1),
    )
    assert report.optimizer_restored


def test_known_zero_block_has_low_importance() -> None:
    model = ControlledInterventionModel("identity")
    report = InterventionRunner().run(
        model,
        _optimizer(model),
        _probe(False),
        InterventionPlan("zero", "block", "block", module_parameters=1),
    )
    assert abs(report.importance) <= 1e-12


def test_known_useful_block_has_high_importance() -> None:
    model = ControlledInterventionModel("flip")
    report = InterventionRunner().run(
        model,
        _optimizer(model),
        _probe(True),
        InterventionPlan("useful", "block", "block", module_parameters=1),
    )
    assert report.importance > 0


def test_known_harmful_block_has_negative_importance() -> None:
    model = ControlledInterventionModel("flip")
    report = InterventionRunner().run(
        model,
        _optimizer(model),
        _probe(False),
        InterventionPlan("harmful", "block", "block", module_parameters=1),
    )
    assert report.importance < 0


def test_duplicated_block_has_lower_marginal_importance_than_useful_block() -> None:
    useful_model = ControlledInterventionModel("flip")
    useful = InterventionRunner().run(
        useful_model,
        _optimizer(useful_model),
        _probe(True),
        InterventionPlan("useful-ranking", "block", "block", module_parameters=1),
    )
    duplicated_model = DuplicatedBranchModel()
    duplicated = InterventionRunner().run(
        duplicated_model,
        _optimizer(duplicated_model),
        _probe(False),
        InterventionPlan(
            "duplicate-ranking",
            "block",
            "block",
            mode="ZERO_OUTPUT",
            module_parameters=1,
        ),
    )
    assert 0 < duplicated.importance < useful.importance


def test_intervention_does_not_use_test_split() -> None:
    observations = torch.ones(2, 2)
    targets = torch.zeros(2, dtype=torch.long)
    try:
        ProbeSet("forbidden", "sealed_test", observations, targets)
    except ValueError as error:
        assert "never use a test" in str(error)
    else:
        raise AssertionError("sealed test probe was accepted")


def test_cohort_mask_is_restored() -> None:
    class MaskedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.eye(2))
            self.register_buffer("hidden_mask", torch.ones(2))

        def forward(self, inputs: Tensor) -> Tensor:
            return inputs @ self.weight * self.hidden_mask

    model = MaskedModel()
    original_mask = model.hidden_mask.clone()
    report = InterventionRunner().run(
        model,
        _optimizer(model),
        _probe(False),
        InterventionPlan("cohort", "cohort", "", mode="MASK_COHORT", cohort_indices=(0,)),
    )
    assert report.importance > 0
    assert torch.equal(model.hidden_mask, original_mask)
