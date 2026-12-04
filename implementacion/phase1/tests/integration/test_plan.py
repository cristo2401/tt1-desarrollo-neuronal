from pathlib import Path

import pytest

from neurodev.cli.configuration import load_config, validate_plan
from neurodev.training.trainer import TrainingDisabledError, require_training_permission

PROJECT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "name",
    [
        "sup_static_small.yaml",
        "sup_static_large.yaml",
        "sup_static_cnn_seed.yaml",
        "cl_static_no_replay.yaml",
        "cl_static_large_no_replay.yaml",
    ],
)
def test_all_canonical_experiment_plans_validate_but_disable_training(name: str) -> None:
    config = load_config(PROJECT / "configs" / "experiment" / name)
    plan = validate_plan(config, project_dir=PROJECT)
    assert plan.config["runtime"]["training_enabled"] is False
    assert plan.safety.budget.allowed_structural_actions == {"NOOP"}


def test_both_training_permissions_are_required() -> None:
    with pytest.raises(TrainingDisabledError):
        require_training_permission(config_enabled=False, execute_requested=True)
    with pytest.raises(TrainingDisabledError):
        require_training_permission(config_enabled=True, execute_requested=False)
    require_training_permission(config_enabled=True, execute_requested=True)
