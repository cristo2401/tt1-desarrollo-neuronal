"""Inserción preservadora de un único `ResidualMLPBlock`."""

from __future__ import annotations

from copy import deepcopy

from neurodev_phase2.development.mappings import (
    MappingEntry,
    MappingType,
    ParameterMapping,
    TensorOperation,
    TensorRule,
)
from neurodev_phase2.models.dynamic_mlp import DynamicMLP, ResidualMLPBlock
from neurodev_phase2.morphisms.base import MorphismResult


def add_zero_residual_block(model: DynamicMLP, mutation_id: str) -> MorphismResult:
    candidate = deepcopy(model)
    block = ResidualMLPBlock(model.hidden_width).to(
        device=model.hidden.weight.device, dtype=model.hidden.weight.dtype
    )
    candidate.blocks.append(block)
    old_names = {name for name, _ in model.named_parameters()}
    rules: list[TensorRule] = []
    entries: list[MappingEntry] = []
    for name, _ in candidate.named_parameters():
        if name in old_names:
            rules.append(TensorRule(name, name, TensorOperation.COPY))
            entries.append(MappingEntry(name, name, MappingType.COPY))
        else:
            rules.append(TensorRule(None, name, TensorOperation.INITIALIZE))
            entries.append(MappingEntry(None, name, MappingType.INITIALIZE))
    mapping = ParameterMapping(mutation_id, tuple(entries), tuple(rules))
    mapping.validate_complete(old_names, {name for name, _ in candidate.named_parameters()})
    return MorphismResult(candidate, mapping)
