"""Compactación exacta de un bloque residual previamente dormido."""

from __future__ import annotations

from copy import deepcopy

from neurodev_phase2.development.mappings import (
    MappingEntry,
    MappingType,
    ParameterMapping,
    TensorOperation,
    TensorRule,
)
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.base import MorphismResult


def remove_dormant_residual_block(
    model: DynamicMLP, block_index: int, mutation_id: str
) -> MorphismResult:
    if block_index < 0 or block_index >= len(model.blocks):
        raise IndexError("residual block index is out of range")
    if model.blocks[block_index].active:
        raise ValueError("a residual block must be dormant before physical compaction")

    candidate = deepcopy(model)
    del candidate.blocks[block_index]
    old_names = {name for name, _ in model.named_parameters()}
    new_names = {name for name, _ in candidate.named_parameters()}
    rules: list[TensorRule] = []
    entries: list[MappingEntry] = []
    mapped_old: set[str] = set()
    for new_name in sorted(new_names):
        old_name = _old_name_for(new_name, block_index)
        if old_name not in old_names:
            raise ValueError(f"cannot map compacted parameter {new_name!r}")
        mapped_old.add(old_name)
        rules.append(TensorRule(old_name, new_name, TensorOperation.COPY))
        entries.append(MappingEntry(old_name, new_name, MappingType.COPY))
    for old_name in sorted(old_names - mapped_old):
        entries.append(MappingEntry(old_name, None, MappingType.DROP))
    mapping = ParameterMapping(mutation_id, tuple(entries), tuple(rules))
    mapping.validate_complete(old_names, new_names)
    return MorphismResult(candidate, mapping)


def _old_name_for(new_name: str, removed_index: int) -> str:
    prefix = "blocks."
    if not new_name.startswith(prefix):
        return new_name
    remainder = new_name[len(prefix) :]
    raw_index, separator, suffix = remainder.partition(".")
    if not separator:
        raise ValueError(f"invalid residual parameter name {new_name!r}")
    new_index = int(raw_index)
    old_index = new_index if new_index < removed_index else new_index + 1
    return f"blocks.{old_index}.{suffix}"
