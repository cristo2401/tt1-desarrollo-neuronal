"""Poda lógica y compactación física del MLP."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from neurodev_phase2.development.mappings import (
    MappingEntry,
    MappingType,
    ParameterMapping,
    TensorOperation,
    TensorRule,
)
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.base import MorphismResult, WidenRecord


def logical_prune(model: DynamicMLP, indices: tuple[int, ...], mutation_id: str) -> MorphismResult:
    _validate_prune_indices(model.hidden_width, indices)
    candidate = deepcopy(model)
    candidate.hidden_mask[torch.tensor(indices)] = 0
    rules = tuple(
        TensorRule(name, name, TensorOperation.COPY) for name, _ in model.named_parameters()
    )
    entries = tuple(
        MappingEntry(name, name, MappingType.COPY) for name, _ in model.named_parameters()
    )
    return MorphismResult(candidate, ParameterMapping(mutation_id, entries, rules))


def compact_linear(
    model: DynamicMLP,
    indices_to_remove: tuple[int, ...],
    mutation_id: str,
) -> MorphismResult:
    _validate_prune_indices(model.hidden_width, indices_to_remove)
    if model.blocks:
        raise ValueError("physical compaction with residual blocks requires block compaction")
    removed = set(indices_to_remove)
    kept = tuple(index for index in range(model.hidden_width) if index not in removed)
    return _build_compacted(model, kept, tuple((index,) for index in kept), mutation_id)


def prune_widen_duplicates(
    model: DynamicMLP,
    record: WidenRecord,
    mutation_id: str,
) -> MorphismResult:
    if record.target_module_id != "hidden" or model.hidden_width != len(record.index_map):
        raise ValueError("widen record does not describe this MLP")
    groups = tuple(
        tuple(index for index, parent in enumerate(record.index_map) if parent == original)
        for original in range(record.original_width)
    )
    kept = tuple(group[0] for group in groups)
    return _build_compacted(model, kept, groups, mutation_id)


def _build_compacted(
    model: DynamicMLP,
    kept: tuple[int, ...],
    output_groups: tuple[tuple[int, ...], ...],
    mutation_id: str,
) -> MorphismResult:
    candidate = deepcopy(model)
    device = model.hidden.weight.device
    dtype = model.hidden.weight.dtype
    new_width = len(kept)
    hidden = nn.Linear(model.input_features, new_width).to(device=device, dtype=dtype)
    consumer = model.second_hidden if model.second_hidden is not None else model.output
    compacted_consumer = nn.Linear(new_width, consumer.out_features).to(device=device, dtype=dtype)
    keep_tensor = torch.tensor(kept, device=device)
    with torch.no_grad():
        hidden.weight.copy_(model.hidden.weight.index_select(0, keep_tensor))
        hidden.bias.copy_(model.hidden.bias.index_select(0, keep_tensor))
        merged_columns = [consumer.weight[:, list(group)].sum(dim=1) for group in output_groups]
        compacted_consumer.weight.copy_(torch.stack(merged_columns, dim=1))
        compacted_consumer.bias.copy_(consumer.bias)
    candidate.hidden = hidden
    consumer_name = "second_hidden" if model.second_hidden is not None else "output"
    if model.second_hidden is not None:
        candidate.second_hidden = compacted_consumer
    else:
        candidate.output = compacted_consumer
    candidate.hidden_mask = torch.clone(model.hidden_mask.index_select(0, keep_tensor))
    entries: tuple[MappingEntry, ...] = (
        MappingEntry("hidden.weight", "hidden.weight", MappingType.DROP),
        MappingEntry("hidden.bias", "hidden.bias", MappingType.DROP),
        MappingEntry(f"{consumer_name}.weight", f"{consumer_name}.weight", MappingType.MERGE),
        MappingEntry(f"{consumer_name}.bias", f"{consumer_name}.bias", MappingType.COPY),
    )
    rules: tuple[TensorRule, ...] = (
        TensorRule("hidden.weight", "hidden.weight", TensorOperation.SELECT, 0, kept),
        TensorRule("hidden.bias", "hidden.bias", TensorOperation.SELECT, 0, kept),
        TensorRule(
            f"{consumer_name}.weight",
            f"{consumer_name}.weight",
            TensorOperation.MERGE_GROUPS,
            axis=1,
            groups=output_groups,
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
    mapping = ParameterMapping(
        mutation_id,
        entries,
        rules,
    )
    mapping.validate_complete(
        {name for name, _ in model.named_parameters()},
        {name for name, _ in candidate.named_parameters()},
    )
    return MorphismResult(candidate, mapping)


def _validate_prune_indices(width: int, indices: tuple[int, ...]) -> None:
    if not indices:
        raise ValueError("at least one unit must be selected")
    if len(set(indices)) != len(indices):
        raise ValueError("prune indices must be unique")
    if any(index < 0 or index >= width for index in indices):
        raise ValueError("prune index is outside the layer")
    if len(indices) >= width:
        raise ValueError("cannot prune every unit")
