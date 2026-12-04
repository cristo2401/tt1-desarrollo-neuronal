"""Compactación exacta de canales duplicados por `widen_conv`."""

from __future__ import annotations

from copy import deepcopy
from typing import cast

import torch
from torch import nn

from neurodev_phase2.development.mappings import (
    MappingEntry,
    MappingType,
    ParameterMapping,
    TensorOperation,
    TensorRule,
)
from neurodev_phase2.models.small_cnn import SmallCNN
from neurodev_phase2.morphisms.base import MorphismResult, WidenRecord


def prune_widen_duplicates(
    model: SmallCNN, record: WidenRecord, mutation_id: str
) -> MorphismResult:
    if record.target_module_id != "conv1" or model.conv1.out_channels != len(record.index_map):
        raise ValueError("widen record does not describe this CNN")
    groups = tuple(
        tuple(index for index, parent in enumerate(record.index_map) if parent == original)
        for original in range(record.original_width)
    )
    kept = tuple(group[0] for group in groups)
    device = model.conv1.weight.device
    dtype = model.conv1.weight.dtype
    conv1 = nn.Conv2d(
        model.conv1.in_channels,
        record.original_width,
        cast(tuple[int, int], model.conv1.kernel_size),
        stride=cast(tuple[int, int], model.conv1.stride),
        padding=cast(tuple[int, int], model.conv1.padding),
        bias=model.conv1.bias is not None,
    ).to(device=device, dtype=dtype)
    conv2 = nn.Conv2d(
        record.original_width,
        model.conv2.out_channels,
        cast(tuple[int, int], model.conv2.kernel_size),
        stride=cast(tuple[int, int], model.conv2.stride),
        padding=cast(tuple[int, int], model.conv2.padding),
        bias=model.conv2.bias is not None,
    ).to(device=device, dtype=dtype)
    keep_tensor = torch.tensor(kept, device=device)
    with torch.no_grad():
        conv1.weight.copy_(model.conv1.weight.index_select(0, keep_tensor))
        if conv1.bias is not None and model.conv1.bias is not None:
            conv1.bias.copy_(model.conv1.bias.index_select(0, keep_tensor))
        merged = [model.conv2.weight[:, list(group)].sum(dim=1) for group in groups]
        conv2.weight.copy_(torch.stack(merged, dim=1))
        if conv2.bias is not None and model.conv2.bias is not None:
            conv2.bias.copy_(model.conv2.bias)
    candidate = deepcopy(model)
    candidate.conv1 = conv1
    candidate.conv2 = conv2
    mapping = ParameterMapping(
        mutation_id,
        (
            MappingEntry("conv1.weight", "conv1.weight", MappingType.DROP),
            MappingEntry("conv1.bias", "conv1.bias", MappingType.DROP),
            MappingEntry("conv2.weight", "conv2.weight", MappingType.MERGE),
            MappingEntry("conv2.bias", "conv2.bias", MappingType.COPY),
            MappingEntry("classifier.weight", "classifier.weight", MappingType.COPY),
            MappingEntry("classifier.bias", "classifier.bias", MappingType.COPY),
        ),
        (
            TensorRule("conv1.weight", "conv1.weight", TensorOperation.SELECT, 0, kept),
            TensorRule("conv1.bias", "conv1.bias", TensorOperation.SELECT, 0, kept),
            TensorRule(
                "conv2.weight",
                "conv2.weight",
                TensorOperation.MERGE_GROUPS,
                axis=1,
                groups=groups,
            ),
            TensorRule("conv2.bias", "conv2.bias", TensorOperation.COPY),
            TensorRule("classifier.weight", "classifier.weight", TensorOperation.COPY),
            TensorRule("classifier.bias", "classifier.bias", TensorOperation.COPY),
        ),
    )
    mapping.validate_complete(
        {name for name, _ in model.named_parameters()},
        {name for name, _ in candidate.named_parameters()},
    )
    return MorphismResult(candidate, mapping)
