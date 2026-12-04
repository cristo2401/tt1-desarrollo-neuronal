from __future__ import annotations

import torch
from conftest import populated_adamw

from neurodev_phase2.development.actions import OptimizerPolicy
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.add_residual import add_zero_residual_block
from neurodev_phase2.morphisms.optimizer_transfer import (
    assert_optimizer_coverage,
    snapshot_auxiliary_state,
    transfer_adamw,
)
from neurodev_phase2.morphisms.widen_linear import widen_linear


def test_surviving_optimizer_state_is_copied() -> None:
    model = DynamicMLP(16, 8, 3)
    optimizer = populated_adamw(model)
    result = widen_linear(model, 11, "opt-widen")
    migrated = transfer_adamw(optimizer, model, result.model, result.mapping)
    old_output_bias = optimizer.state[dict(model.named_parameters())["output.bias"]]
    new_output_bias = migrated.state[dict(result.model.named_parameters())["output.bias"]]
    assert torch.equal(old_output_bias["exp_avg"], new_output_bias["exp_avg"])
    assert old_output_bias["exp_avg"].data_ptr() != new_output_bias["exp_avg"].data_ptr()


def test_new_optimizer_state_is_initialized() -> None:
    model = DynamicMLP(16, 8, 3)
    optimizer = populated_adamw(model)
    result = add_zero_residual_block(model, "opt-add")
    migrated = transfer_adamw(optimizer, model, result.model, result.mapping, current_step=7)
    new_parameter = dict(result.model.named_parameters())["blocks.0.input_projection.weight"]
    assert torch.count_nonzero(migrated.state[new_parameter]["exp_avg"]).item() == 0
    assert migrated.state[new_parameter]["step"].item() == 7


def test_duplicate_optimizer_policies_have_valid_shapes() -> None:
    model = DynamicMLP(16, 8, 3)
    optimizer = populated_adamw(model)
    result = widen_linear(model, 11, "policies")
    for policy in OptimizerPolicy:
        migrated = transfer_adamw(optimizer, model, result.model, result.mapping, policy)
        assert_optimizer_coverage(migrated, result.model)
        if policy is OptimizerPolicy.RESET_ALL:
            assert not migrated.state
            continue
        for parameter, state in migrated.state.items():
            assert state["exp_avg"].shape == parameter.shape
            assert torch.isfinite(state["exp_avg_sq"]).all()


def test_no_stale_optimizer_parameters() -> None:
    model = DynamicMLP(16, 8, 3)
    optimizer = populated_adamw(model)
    result = widen_linear(model, 11, "coverage")
    migrated = transfer_adamw(optimizer, model, result.model, result.mapping)
    assert_optimizer_coverage(migrated, result.model)


def test_scheduler_amp_and_counters_are_preserved_as_data() -> None:
    class DummyStateful:
        def __init__(self, state: dict[str, object]) -> None:
            self.state = state

        def state_dict(self) -> dict[str, object]:
            return self.state

        def load_state_dict(self, state_dict: dict[str, object]) -> None:
            self.state = state_dict

    scheduler = DummyStateful({"last_epoch": 31})
    scaler = DummyStateful({"scale": 65536.0})
    snapshot = snapshot_auxiliary_state(scheduler, scaler, 40, {"epoch": 2})
    scheduler.state["last_epoch"] = 99
    assert snapshot.scheduler == {"last_epoch": 31}
    assert snapshot.amp_scaler == {"scale": 65536.0}
    assert snapshot.global_step == 40
    assert snapshot.trainer_counters == {"epoch": 2}
