"""Net2Wider exacto para canales `conv1 -> conv2`, sin BatchNorm."""

from __future__ import annotations

from copy import deepcopy
from typing import cast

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
from neurodev_phase2.models.small_cnn import SmallCNN
from neurodev_phase2.morphisms.base import MorphismResult, WidenRecord
from neurodev_phase2.morphisms.selection import select_parent_indices


def widen_conv(
    model: SmallCNN,
    new_channels: int,
    mutation_id: str,
    selection: DuplicateSelection = DuplicateSelection.ROUND_ROBIN,
    fixed_indices: tuple[int, ...] = (),
    seed: int = 0,
) -> MorphismResult:
    old_channels = model.conv1.out_channels
    if new_channels <= old_channels:
        raise ValueError("new channel count must exceed current channels")
    duplicates = select_parent_indices(
        old_channels, new_channels - old_channels, selection, fixed_indices, seed
    )
    index_map = tuple(range(old_channels)) + duplicates
    counts = torch.bincount(torch.tensor(index_map), minlength=old_channels)
    candidate = deepcopy(model)
    device = model.conv1.weight.device
    dtype = model.conv1.weight.dtype
    conv1 = nn.Conv2d(
        model.conv1.in_channels,
        new_channels,
        cast(tuple[int, int], model.conv1.kernel_size),
        stride=cast(tuple[int, int], model.conv1.stride),
        padding=cast(tuple[int, int], model.conv1.padding),
        bias=model.conv1.bias is not None,
    ).to(device=device, dtype=dtype)
    conv2 = nn.Conv2d(
        new_channels,
        model.conv2.out_channels,
        cast(tuple[int, int], model.conv2.kernel_size),
        stride=cast(tuple[int, int], model.conv2.stride),
        padding=cast(tuple[int, int], model.conv2.padding),
        bias=model.conv2.bias is not None,
    ).to(device=device, dtype=dtype)
    indices = torch.tensor(index_map, device=device)
    scales = counts.to(device=device, dtype=dtype).reciprocal().index_select(0, indices)
    with torch.no_grad():
        conv1.weight.copy_(model.conv1.weight.index_select(0, indices))
        if model.conv1.bias is not None and conv1.bias is not None:
            conv1.bias.copy_(model.conv1.bias.index_select(0, indices))
        conv2.weight.copy_(
            model.conv2.weight.index_select(1, indices) * scales[None, :, None, None]
        )
        if model.conv2.bias is not None and conv2.bias is not None:
            conv2.bias.copy_(model.conv2.bias)
    candidate.conv1 = conv1
    candidate.conv2 = conv2
    scale_values = tuple(float(value) for value in scales.cpu().tolist())
    entries = (
        MappingEntry("conv1.weight", "conv1.weight", MappingType.DUPLICATE),
        MappingEntry("conv1.bias", "conv1.bias", MappingType.DUPLICATE),
        MappingEntry("conv2.weight", "conv2.weight", MappingType.SPLIT),
        MappingEntry("conv2.bias", "conv2.bias", MappingType.COPY),
        MappingEntry("classifier.weight", "classifier.weight", MappingType.COPY),
        MappingEntry("classifier.bias", "classifier.bias", MappingType.COPY),
    )
    rules = (
        TensorRule(
            "conv1.weight", "conv1.weight", TensorOperation.EXPAND, 0, index_map, old_channels
        ),
        TensorRule("conv1.bias", "conv1.bias", TensorOperation.EXPAND, 0, index_map, old_channels),
        TensorRule(
            "conv2.weight",
            "conv2.weight",
            TensorOperation.EXPAND,
            1,
            index_map,
            old_channels,
            scale_values,
        ),
        TensorRule("conv2.bias", "conv2.bias", TensorOperation.COPY),
        TensorRule("classifier.weight", "classifier.weight", TensorOperation.COPY),
        TensorRule("classifier.bias", "classifier.bias", TensorOperation.COPY),
    )
    mapping = ParameterMapping(mutation_id, entries, rules)
    mapping.validate_complete(
        {name for name, _ in model.named_parameters()},
        {name for name, _ in candidate.named_parameters()},
    )
    return MorphismResult(
        candidate,
        mapping,
        WidenRecord("conv1", "conv2", old_channels, index_map),
    )
