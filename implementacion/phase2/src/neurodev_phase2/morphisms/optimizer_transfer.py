"""Transferencia explícita de AdamW gobernada por `ParameterMapping`."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol, cast

import torch
from torch import Tensor, nn

from neurodev_phase2.development.actions import OptimizerPolicy
from neurodev_phase2.development.mappings import (
    ParameterMapping,
    TensorOperation,
    TensorRule,
)


class Stateful(Protocol):
    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state_dict: dict[str, Any]) -> None: ...


@dataclass(frozen=True, slots=True)
class AuxiliaryState:
    scheduler: dict[str, Any] | None
    amp_scaler: dict[str, Any] | None
    global_step: int
    trainer_counters: dict[str, int | float]


def snapshot_auxiliary_state(
    scheduler: Stateful | None,
    amp_scaler: Stateful | None,
    global_step: int,
    trainer_counters: dict[str, int | float],
) -> AuxiliaryState:
    return AuxiliaryState(
        scheduler=deepcopy(scheduler.state_dict()) if scheduler is not None else None,
        amp_scaler=deepcopy(amp_scaler.state_dict()) if amp_scaler is not None else None,
        global_step=global_step,
        trainer_counters=deepcopy(trainer_counters),
    )


def transfer_adamw(
    old_optimizer: torch.optim.AdamW,
    old_model: nn.Module,
    new_model: nn.Module,
    mapping: ParameterMapping,
    policy: OptimizerPolicy = OptimizerPolicy.ZERO_NEW_MOMENTS,
    current_step: int = 0,
) -> torch.optim.AdamW:
    old_by_name = dict(old_model.named_parameters())
    new_by_name = dict(new_model.named_parameters())
    old_name_by_identity = {id(parameter): name for name, parameter in old_by_name.items()}
    rules = {rule.new_name: rule for rule in mapping.tensor_rules}
    if set(rules) != set(new_by_name):
        raise ValueError("optimizer transfer requires a complete parameter mapping")

    group_specs: list[dict[str, Any]] = []
    assigned: set[str] = set()
    for old_group in old_optimizer.param_groups:
        group_names = [
            old_name_by_identity[id(parameter)]
            for parameter in old_group["params"]
            if id(parameter) in old_name_by_identity
        ]
        new_names = [name for name in group_names if name in new_by_name]
        assigned.update(new_names)
        group_spec = {key: value for key, value in old_group.items() if key != "params"}
        group_spec["params"] = [new_by_name[name] for name in new_names]
        group_specs.append(group_spec)
    unassigned = [parameter for name, parameter in new_by_name.items() if name not in assigned]
    if unassigned:
        if not group_specs:
            raise ValueError("old optimizer has no parameter groups")
        group_specs[0]["params"].extend(unassigned)
    new_optimizer = torch.optim.AdamW(group_specs)
    if policy is OptimizerPolicy.RESET_ALL:
        assert_optimizer_coverage(new_optimizer, new_model)
        return new_optimizer

    for new_name, new_parameter in new_by_name.items():
        rule = rules[new_name]
        if rule.old_name is None:
            new_optimizer.state[new_parameter] = _zero_adam_state(new_parameter, current_step)
            continue
        old_parameter = old_by_name[rule.old_name]
        old_state = old_optimizer.state.get(old_parameter)
        if not old_state:
            continue
        new_state: dict[str, Any] = {}
        for key, value in old_state.items():
            if key == "step":
                new_state[key] = value.clone() if isinstance(value, Tensor) else deepcopy(value)
            elif key in {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}:
                squared = key in {"exp_avg_sq", "max_exp_avg_sq"}
                new_state[key] = _transform_moment(
                    cast(Tensor, value), rule, new_parameter.shape, policy, squared
                )
            else:
                new_state[key] = deepcopy(value)
        new_optimizer.state[new_parameter] = new_state
    assert_optimizer_coverage(new_optimizer, new_model)
    return new_optimizer


def _zero_adam_state(parameter: nn.Parameter, current_step: int) -> dict[str, Tensor]:
    return {
        "step": torch.tensor(float(current_step), device=parameter.device),
        "exp_avg": torch.zeros_like(parameter),
        "exp_avg_sq": torch.zeros_like(parameter),
    }


def _transform_moment(
    value: Tensor,
    rule: TensorRule,
    new_shape: torch.Size,
    policy: OptimizerPolicy,
    squared: bool,
) -> Tensor:
    if rule.operation is TensorOperation.COPY:
        return value.clone()
    if rule.operation is TensorOperation.INITIALIZE:
        return value.new_zeros(new_shape)
    if rule.axis is None:
        raise ValueError("shape-changing optimizer rule requires an axis")
    if rule.operation is TensorOperation.SELECT:
        indices = torch.tensor(rule.index_map, device=value.device)
        return value.index_select(rule.axis, indices).clone()
    if rule.operation is TensorOperation.MERGE_GROUPS:
        pieces = [
            value.index_select(rule.axis, torch.tensor(group, device=value.device)).sum(
                dim=rule.axis
            )
            for group in rule.groups
        ]
        return torch.stack(pieces, dim=rule.axis)
    if rule.operation is not TensorOperation.EXPAND:
        raise ValueError(f"unsupported optimizer tensor operation {rule.operation}")
    if rule.original_extent is None:
        raise ValueError("EXPAND requires original_extent")
    if policy is OptimizerPolicy.ZERO_NEW_MOMENTS:
        result = value.new_zeros(new_shape)
        destination = [slice(None)] * value.ndim
        destination[rule.axis] = slice(0, rule.original_extent)
        result[tuple(destination)] = value
        return result
    indices = torch.tensor(rule.index_map, device=value.device)
    result = value.index_select(rule.axis, indices).clone()
    if policy is OptimizerPolicy.SPLIT_PARENT_MOMENTS and rule.value_scales:
        scales = value.new_tensor(rule.value_scales)
        if squared:
            scales = scales.square()
        view = [1] * value.ndim
        view[rule.axis] = len(rule.value_scales)
        result.mul_(scales.view(view))
    return result


def assert_optimizer_coverage(optimizer: torch.optim.Optimizer, model: nn.Module) -> None:
    active = {id(parameter) for parameter in model.parameters()}
    grouped = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    state_parameters = {id(parameter) for parameter in optimizer.state}
    if active != grouped:
        raise ValueError("active_parameters != optimizer_parameters")
    if not state_parameters.issubset(active):
        raise ValueError("stale_optimizer_states != 0")
