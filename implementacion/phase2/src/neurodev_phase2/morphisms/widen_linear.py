"""Net2Wider exacto para el par `hidden -> output` del MLP dinámico."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from neurodev_phase2.development.actions import DuplicateSelection
from neurodev_phase2.development.mappings import (
    MappingEntry,
    MappingType,
    ParameterMapping,
    TensorOperation,
    TensorRule,
)
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.base import MorphismResult, WidenRecord
from neurodev_phase2.morphisms.selection import select_parent_indices


def widen_linear(
    model: DynamicMLP,
    new_width: int,
    mutation_id: str,
    selection: DuplicateSelection = DuplicateSelection.ROUND_ROBIN,
    fixed_indices: tuple[int, ...] = (),
    seed: int = 0,
    random_new_units: bool = False,
) -> MorphismResult:
    old_width = model.hidden_width
    if new_width <= old_width:
        raise ValueError("new width must be greater than current width")
    if model.blocks:
        raise ValueError(
            "widening an MLP with residual blocks is deferred until block remapping exists"
        )
    duplicates = select_parent_indices(
        old_width, new_width - old_width, selection, fixed_indices, seed
    )
    index_map = tuple(range(old_width)) + duplicates
    counts = torch.bincount(torch.tensor(index_map), minlength=old_width)
    candidate = deepcopy(model)
    device = model.hidden.weight.device
    dtype = model.hidden.weight.dtype
    new_hidden = nn.Linear(model.input_features, new_width).to(device=device, dtype=dtype)
    consumer = model.second_hidden if model.second_hidden is not None else model.output
    new_consumer = nn.Linear(new_width, consumer.out_features).to(device=device, dtype=dtype)
    indices = torch.tensor(index_map, device=device)
    scales = counts.to(device=device, dtype=dtype).reciprocal().index_select(0, indices)
    with torch.no_grad():
        if random_new_units:
            new_hidden.weight[:old_width].copy_(model.hidden.weight)
            new_hidden.bias[:old_width].copy_(model.hidden.bias)
            new_consumer.weight[:, :old_width].copy_(consumer.weight)
        else:
            new_hidden.weight.copy_(model.hidden.weight.index_select(0, indices))
            new_hidden.bias.copy_(model.hidden.bias.index_select(0, indices))
            new_consumer.weight.copy_(
                consumer.weight.index_select(1, indices) * scales.unsqueeze(0)
            )
        new_consumer.bias.copy_(consumer.bias)
    candidate.hidden = new_hidden
    consumer_name = "second_hidden" if model.second_hidden is not None else "output"
    if model.second_hidden is not None:
        candidate.second_hidden = new_consumer
    else:
        candidate.output = new_consumer
    candidate.hidden_mask = torch.clone(model.hidden_mask.index_select(0, indices))
    entries: tuple[MappingEntry, ...] = (
        MappingEntry("hidden.weight", "hidden.weight", MappingType.COPY, "0:n", "0:n"),
        MappingEntry("hidden.weight", "hidden.weight", MappingType.DUPLICATE),
        MappingEntry("hidden.bias", "hidden.bias", MappingType.COPY, "0:n", "0:n"),
        MappingEntry("hidden.bias", "hidden.bias", MappingType.DUPLICATE),
        MappingEntry(f"{consumer_name}.weight", f"{consumer_name}.weight", MappingType.SPLIT),
        MappingEntry(f"{consumer_name}.bias", f"{consumer_name}.bias", MappingType.COPY),
    )
    if random_new_units:
        entries += (
            MappingEntry(None, "hidden.weight", MappingType.INITIALIZE, new_slice="n:n+k"),
            MappingEntry(None, "hidden.bias", MappingType.INITIALIZE, new_slice="n:n+k"),
            MappingEntry(None, f"{consumer_name}.weight", MappingType.INITIALIZE),
        )
    scale_values = tuple(float(value) for value in scales.cpu().tolist())
    rules: tuple[TensorRule, ...] = (
        TensorRule(
            "hidden.weight",
            "hidden.weight",
            TensorOperation.EXPAND,
            axis=0,
            index_map=index_map,
            original_extent=old_width,
        ),
        TensorRule(
            "hidden.bias",
            "hidden.bias",
            TensorOperation.EXPAND,
            axis=0,
            index_map=index_map,
            original_extent=old_width,
        ),
        TensorRule(
            f"{consumer_name}.weight",
            f"{consumer_name}.weight",
            TensorOperation.EXPAND,
            axis=1,
            index_map=index_map,
            original_extent=old_width,
            value_scales=scale_values,
        ),
        TensorRule(f"{consumer_name}.bias", f"{consumer_name}.bias", TensorOperation.COPY),
    )
    if model.second_hidden is not None:
        entries += (
            MappingEntry("output.weight", "output.weight", MappingType.COPY),
            MappingEntry("output.bias", "output.bias", MappingType.COPY),
        )
        rules += (
            TensorRule("output.weight", "output.weight", TensorOperation.COPY),
            TensorRule("output.bias", "output.bias", TensorOperation.COPY),
        )
    mapping = ParameterMapping(mutation_id, entries, rules)
    mapping.validate_complete(
        {name for name, _ in model.named_parameters()},
        {name for name, _ in candidate.named_parameters()},
    )
    return MorphismResult(
        model=candidate,
        mapping=mapping,
        widen_record=WidenRecord("hidden", consumer_name, old_width, index_map),
    )
