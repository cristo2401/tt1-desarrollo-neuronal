"""Identity-free functional signature over the existing SOL.1 capability arena."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import torch
from neurodev_phase5sol.primitives import (
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)
from neurodev_phase5sol1.arena import ArenaLayout, CapabilityDataset
from neurodev_phase5sol1.contracts import canonical_coords
from torch import Tensor

FEATURE_NAMES: Final = (
    "layout_set",
    "layout_sequence",
    "layout_grid",
    "valid_fraction",
    "input_mean",
    "input_std",
    "input_abs_mean",
    "input_rms",
    "adjacent_rms",
    "distant_rms",
    "horizontal_rms",
    "vertical_rms",
    "positive_fraction",
    "class_delta_rms",
    "class_delta_abs_mean",
    "class_delta_max",
    *(f"class_token_energy_{index}" for index in range(8)),
    "class_channel_energy_mean",
    "class_channel_energy_std",
    "class_channel_energy_max",
    *(f"class_channel_energy_{index}" for index in range(8)),
    "class_adjacent_change",
    "class_endpoint_change",
)


@dataclass(frozen=True, slots=True)
class ProbeSignature:
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.values) != len(FEATURE_NAMES):
            raise ValueError("probe signature dimension mismatch")
        tensor = torch.tensor(self.values)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("probe signature must be finite")

    def tensor(self) -> Tensor:
        return torch.tensor(self.values, dtype=torch.float32)

    def to_dict(self) -> dict[str, object]:
        return {"schema": "phase5-galaxy0-probe-signature-v1", "values": list(self.values)}


def stack_samples(dataset: CapabilityDataset, indices: Sequence[int]) -> dict[str, Tensor]:
    if not indices:
        raise ValueError("at least one sample is required")
    samples = [dataset[index] for index in indices]
    return {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}


def full_batch(dataset: CapabilityDataset) -> dict[str, Tensor]:
    return stack_samples(dataset, tuple(range(len(dataset))))


def visible_probe_signature(dataset: CapabilityDataset) -> ProbeSignature:
    """Summarize visible tensors/labels without capability, family or sample identifiers."""

    batch = full_batch(dataset)
    tokens = batch["tokens"].float()
    valid = batch["valid"]
    targets = batch["target"]
    layouts = batch["layout"]
    if not bool((layouts == layouts[0]).all()):
        raise ValueError("a diagnostic probe must contain one layout")
    layout = ArenaLayout(int(layouts[0].item()))
    masked = tokens * valid.unsqueeze(-1)
    positive = masked[targets == 1]
    negative = masked[targets == 0]
    if positive.numel() == 0 or negative.numel() == 0:
        raise ValueError("probe signature requires both target classes")
    delta = positive.mean(dim=0) - negative.mean(dim=0)
    token_energy = delta.square().mean(dim=1).sqrt()
    channel_energy = delta.square().mean(dim=0).sqrt()
    adjacent = (tokens[:, 1:] - tokens[:, :-1]).square().mean().sqrt()
    distant = (tokens[:, -1] - tokens[:, 0]).square().mean().sqrt()
    grid = tokens.reshape(tokens.shape[0], 2, 4, tokens.shape[-1])
    horizontal = (grid[:, :, 1:] - grid[:, :, :-1]).square().mean().sqrt()
    vertical = (grid[:, 1:] - grid[:, :-1]).square().mean().sqrt()
    class_adjacent = (delta[1:] - delta[:-1]).square().mean().sqrt()
    class_endpoint = (delta[-1] - delta[0]).square().mean().sqrt()
    layout_features = [float(layout is item) for item in ArenaLayout]
    values = (
        *layout_features,
        float(valid.float().mean().item()),
        float(masked.mean().item()),
        float(masked.std(unbiased=False).item()),
        float(masked.abs().mean().item()),
        float(masked.square().mean().sqrt().item()),
        float(adjacent.item()),
        float(distant.item()),
        float(horizontal.item()),
        float(vertical.item()),
        float(targets.float().mean().item()),
        float(delta.square().mean().sqrt().item()),
        float(delta.abs().mean().item()),
        float(delta.abs().max().item()),
        *(float(value.item()) for value in token_energy),
        float(channel_energy.mean().item()),
        float(channel_energy.std(unbiased=False).item()),
        float(channel_energy.max().item()),
        *(float(value.item()) for value in channel_energy[:8]),
        float(class_adjacent.item()),
        float(class_endpoint.item()),
    )
    return ProbeSignature(tuple(values))


def primitive_from_visible(batch: Mapping[str, Tensor], device: torch.device) -> PrimitiveBatch:
    layouts = batch["layout"]
    if not bool((layouts == layouts[0]).all()):
        raise ValueError("primitive conversion cannot mix layouts")
    arena_layout = ArenaLayout(int(layouts[0].item()))
    layout = PrimitiveLayout(int(arena_layout))
    source = {
        ArenaLayout.SET: PrimitiveSource.CONTROL,
        ArenaLayout.SEQUENCE: PrimitiveSource.TEMPORAL,
        ArenaLayout.GRID: PrimitiveSource.VISION,
    }[arena_layout]
    values = batch["tokens"].to(device)
    valid = batch["valid"].to(device)
    return primitive_batch(
        values,
        role=PrimitiveRole.PHENOTYPE,
        layout=layout,
        source_type=source,
        valid=valid,
        coords=canonical_coords(layout, values.shape[0], like=values),
    )


def probe_layout(dataset: CapabilityDataset) -> PrimitiveLayout:
    value = int(dataset[0]["layout"].item())
    return PrimitiveLayout(value)
