"""Procedural capability arena for contaminated SOL.1 discovery.

The arena is deliberately small and mechanistic.  Samples expose tensors and a layout only;
capability names, pair identifiers and generation facts live behind ``metadata()`` and must
never be passed to a model or controller.  Nothing in this file is a confirmatory test.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Final

import torch
from torch import Tensor
from torch.utils.data import Dataset

TOKENS: Final = 8
DIMENSION: Final = 48
DEFAULT_SEED: Final = 5_910_101
DEFAULT_PAIRS_PER_CAPABILITY: Final = 32


class DiscoverySplit(StrEnum):
    TRAIN = "train"
    INNER_PROBE = "inner_probe"
    ACQUISITION_REPORT = "acquisition_report"
    FROZEN_INFERENCE = "frozen_inference"
    FRESH_BODY_RECOVERY = "fresh_body_recovery"


class ArenaLayout(IntEnum):
    SET = 0
    SEQUENCE = 1
    GRID = 2


class Capability(StrEnum):
    VALUE_COPY = "value_copy"
    LOCAL_1D = "local_1d"
    LOCAL_2D = "local_2d"
    DISTANT_BINDING = "distant_binding"
    DELAYED_MEMORY = "delayed_memory"
    DEEP_RESIDUAL = "deep_residual"
    SCALE_SHIFT = "scale_shift"
    MIXED_ROUTING = "mixed_routing"


_LAYOUT_BY_CAPABILITY: Final = {
    Capability.VALUE_COPY: ArenaLayout.SET,
    Capability.LOCAL_1D: ArenaLayout.SEQUENCE,
    Capability.LOCAL_2D: ArenaLayout.GRID,
    Capability.DISTANT_BINDING: ArenaLayout.SET,
    Capability.DELAYED_MEMORY: ArenaLayout.SEQUENCE,
    Capability.DEEP_RESIDUAL: ArenaLayout.SET,
    Capability.SCALE_SHIFT: ArenaLayout.SET,
    Capability.MIXED_ROUTING: ArenaLayout.SET,
}


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _tensor_hash(*tensors: Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        contiguous = tensor.detach().cpu().contiguous()
        digest.update(str(contiguous.dtype).encode())
        digest.update(str(tuple(contiguous.shape)).encode())
        digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class CapabilityMetadata:
    split: DiscoverySplit
    capability: Capability
    pair_index: int
    pair_member: int
    layout: ArenaLayout
    sample_hash: str
    pair_marginal_hash: str
    generator_seed: int
    confirmatory: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "split": self.split.value,
            "capability": self.capability.value,
            "pair_index": self.pair_index,
            "pair_member": self.pair_member,
            "layout": self.layout.name,
            "sample_hash": self.sample_hash,
            "pair_marginal_hash": self.pair_marginal_hash,
            "generator_seed": self.generator_seed,
            "confirmatory": self.confirmatory,
        }


class CapabilityDataset(Dataset[dict[str, Tensor]]):
    _VISIBLE_KEYS: Final = frozenset({"tokens", "valid", "coords", "layout", "target"})

    def __init__(
        self,
        split: DiscoverySplit,
        *,
        generation_seed: int = DEFAULT_SEED,
        pairs_per_capability: int = DEFAULT_PAIRS_PER_CAPABILITY,
        capabilities: tuple[Capability, ...] = tuple(Capability),
    ) -> None:
        if pairs_per_capability < 1:
            raise ValueError("pairs_per_capability must be positive")
        if not capabilities or len(set(capabilities)) != len(capabilities):
            raise ValueError("capabilities must be non-empty and unique")
        self.split = split
        self.generation_seed = generation_seed
        self.pairs_per_capability = pairs_per_capability
        self.capabilities = capabilities
        self._items: list[dict[str, Tensor]] = []
        self._metadata: list[CapabilityMetadata] = []
        self._generate()

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: value.clone() for name, value in self._items[index].items()}

    def metadata(self, index: int) -> CapabilityMetadata:
        return self._metadata[index]

    @property
    def dataset_hash(self) -> str:
        payload = {
            "schema": "phase5-sol1-capability-arena-v1",
            "split": self.split.value,
            "seed": self.generation_seed,
            "pairs_per_capability": self.pairs_per_capability,
            "capabilities": [item.value for item in self.capabilities],
            "samples": [item.sample_hash for item in self._metadata],
        }
        return hashlib.sha256(_canonical_json(payload).encode()).hexdigest()

    def manifest(self) -> dict[str, object]:
        counts = {
            capability.value: sum(meta.capability is capability for meta in self._metadata)
            for capability in self.capabilities
        }
        positives = {
            capability.value: sum(
                int(self._items[index]["target"].item())
                for index, meta in enumerate(self._metadata)
                if meta.capability is capability
            )
            for capability in self.capabilities
        }
        return {
            "schema_version": "phase5-sol1-capability-arena-v1",
            "status": "RETROSPECTIVE_CONTAMINATED_DISCOVERY",
            "split": self.split.value,
            "generator_seed": self.generation_seed,
            "tokens": TOKENS,
            "dimension": DIMENSION,
            "counts": counts,
            "positive_counts": positives,
            "dataset_hash": self.dataset_hash,
            "confirmatory": False,
            "external_data": False,
        }

    def audit_integrity(self) -> dict[str, object]:
        for index, item in enumerate(self._items):
            if frozenset(item) != self._VISIBLE_KEYS:
                raise ValueError(f"visible sample schema corruption at {index}")
            if item["tokens"].shape != (TOKENS, DIMENSION):
                raise ValueError(f"token shape corruption at {index}")
            if item["valid"].shape != (TOKENS,) or item["valid"].dtype is not torch.bool:
                raise ValueError(f"valid-mask corruption at {index}")
            if item["coords"].shape != (TOKENS, 2):
                raise ValueError(f"coordinate shape corruption at {index}")
            metadata = self._metadata[index]
            actual = _tensor_hash(
                item["tokens"], item["valid"], item["coords"], item["layout"], item["target"]
            )
            if actual != metadata.sample_hash:
                raise ValueError(f"sample hash corruption at {index}")
        for capability in self.capabilities:
            members = [
                int(self._items[index]["target"].item())
                for index, meta in enumerate(self._metadata)
                if meta.capability is capability
            ]
            if members.count(0) != members.count(1):
                raise ValueError(f"class imbalance for {capability.value}")
        return {
            "status": "PASS",
            "samples": len(self),
            "dataset_hash": self.dataset_hash,
            "metadata_visible": False,
            "balanced_by_capability": True,
            "confirmatory": False,
        }

    def _generate(self) -> None:
        split_offset = list(DiscoverySplit).index(self.split) * 1_000_003
        for capability_index, capability in enumerate(self.capabilities):
            for pair_index in range(self.pairs_per_capability):
                pair_seed = (
                    self.generation_seed
                    + split_offset
                    + capability_index * 100_003
                    + pair_index * 97
                )
                generator = torch.Generator().manual_seed(pair_seed)
                members = _generate_pair(capability, generator)
                marginal_hash = _pair_marginal_hash(members)
                for pair_member, (tokens, valid, coords, layout, target) in enumerate(members):
                    item = {
                        "tokens": tokens,
                        "valid": valid,
                        "coords": coords,
                        "layout": torch.tensor(int(layout), dtype=torch.long),
                        "target": torch.tensor(target, dtype=torch.long),
                    }
                    sample_hash = _tensor_hash(*item.values())
                    self._items.append(item)
                    self._metadata.append(
                        CapabilityMetadata(
                            split=self.split,
                            capability=capability,
                            pair_index=pair_index,
                            pair_member=pair_member,
                            layout=layout,
                            sample_hash=sample_hash,
                            pair_marginal_hash=marginal_hash,
                            generator_seed=pair_seed,
                        )
                    )


class CapabilityArena:
    def __init__(
        self,
        *,
        generation_seed: int = DEFAULT_SEED,
        pairs_per_capability: int = DEFAULT_PAIRS_PER_CAPABILITY,
    ) -> None:
        self.generation_seed = generation_seed
        self.pairs_per_capability = pairs_per_capability
        self._datasets = {
            split: CapabilityDataset(
                split,
                generation_seed=generation_seed,
                pairs_per_capability=pairs_per_capability,
            )
            for split in DiscoverySplit
        }

    def dataset(self, split: DiscoverySplit) -> CapabilityDataset:
        return self._datasets[split]

    def audit(self) -> dict[str, object]:
        reports = {split.value: dataset.audit_integrity() for split, dataset in self._datasets.items()}
        hashes = {dataset.dataset_hash for dataset in self._datasets.values()}
        if len(hashes) != len(DiscoverySplit):
            raise ValueError("discovery splits must have distinct dataset hashes")
        return {
            "status": "PASS",
            "schema_version": "phase5-sol1-capability-arena-v1",
            "splits": reports,
            "split_hashes_distinct": True,
            "confirmatory": False,
        }


def _empty_tokens(generator: torch.Generator) -> Tensor:
    return torch.randn(TOKENS, DIMENSION, generator=generator) * 0.03


def _coords(layout: ArenaLayout) -> Tensor:
    result = torch.zeros(TOKENS, 2)
    if layout is ArenaLayout.SEQUENCE:
        result[:, 0] = torch.linspace(0.0, 1.0, TOKENS)
    elif layout is ArenaLayout.GRID:
        for index in range(TOKENS):
            result[index] = torch.tensor((index // 4, index % 4), dtype=torch.float32)
        result[:, 0] /= 1.0
        result[:, 1] /= 3.0
    return result


def _sample_positions(generator: torch.Generator, count: int) -> list[int]:
    return torch.randperm(TOKENS, generator=generator)[:count].tolist()


def _generate_pair(
    capability: Capability, generator: torch.Generator
) -> tuple[tuple[Tensor, Tensor, Tensor, ArenaLayout, int], ...]:
    layout = _LAYOUT_BY_CAPABILITY[capability]
    valid = torch.ones(TOKENS, dtype=torch.bool)
    coords = _coords(layout)
    base = _empty_tokens(generator)

    if capability is Capability.VALUE_COPY:
        positive_pos, negative_pos = _sample_positions(generator, 2)
        base[positive_pos, 0] = 1.0
        base[negative_pos, 0] = -1.0
        positive = base.clone()
        negative = base.clone()
        positive[positive_pos, 1] = 1.0
        negative[negative_pos, 1] = 1.0
    elif capability is Capability.LOCAL_1D:
        start = int(torch.randint(0, TOKENS - 2, (), generator=generator).item())
        positive = base.clone()
        negative = base.clone()
        positive[start : start + 2, 0] = 1.0
        negative[start, 0] = 1.0
        negative[start + 2, 0] = 1.0
        positive[:, 1] = negative[:, 1] = torch.linspace(-1.0, 1.0, TOKENS)
    elif capability is Capability.LOCAL_2D:
        row = int(torch.randint(0, 2, (), generator=generator).item())
        col = int(torch.randint(0, 3, (), generator=generator).item())
        first = row * 4 + col
        horizontal = first + 1
        nonlocal_index = (first + 4) % TOKENS
        positive = base.clone()
        negative = base.clone()
        positive[[first, horizontal], 0] = 1.0
        negative[[first, nonlocal_index], 0] = 1.0
        positive[:, 1:3] = negative[:, 1:3] = coords
    elif capability is Capability.DISTANT_BINDING:
        query, left, right = _sample_positions(generator, 3)
        positive = base.clone()
        negative = base.clone()
        for item in (positive, negative):
            item[query, 2] = 1.0
            item[query, 0] = 1.0
            item[left, 3] = 1.0
            item[right, 3] = 1.0
            item[left, 0] = 1.0
            item[right, 0] = -1.0
        positive[left, 1], positive[right, 1] = 1.0, -1.0
        negative[left, 1], negative[right, 1] = -1.0, 1.0
    elif capability is Capability.DELAYED_MEMORY:
        positive = base.clone()
        negative = base.clone()
        positive[0, 0], positive[3, 0] = 1.0, -1.0
        negative[0, 0], negative[3, 0] = -1.0, 1.0
        positive[-1, 1] = negative[-1, 1] = 1.0
        positive[:, 2] = negative[:, 2] = torch.linspace(0.0, 1.0, TOKENS)
    elif capability is Capability.DEEP_RESIDUAL:
        bits = torch.where(torch.rand(4, generator=generator) > 0.5, 1.0, -1.0)
        parity = int(torch.prod(bits).item() > 0)
        positive_bits = bits if parity == 1 else bits.index_put((torch.tensor([0]),), -bits[0])
        negative_bits = positive_bits.clone()
        negative_bits[0] *= -1.0
        positive = base.clone()
        negative = base.clone()
        positive[:4, 0] = positive_bits
        negative[:4, 0] = negative_bits
        positive[:4, 1] = negative[:4, 1] = 1.0
    elif capability is Capability.SCALE_SHIFT:
        direction = torch.randn(TOKENS, generator=generator)
        direction -= direction.mean()
        scale = float(torch.exp(torch.empty(()).uniform_(-3.0, 3.0, generator=generator)).item())
        positive = base.clone()
        negative = base.clone()
        positive[:, 0] = scale * direction
        negative[:, 0] = -scale * direction
        weights = torch.linspace(-1.0, 1.0, TOKENS)
        if torch.dot(positive[:, 0], weights) < 0:
            positive, negative = negative, positive
        positive[:, 1] = negative[:, 1] = weights
    elif capability is Capability.MIXED_ROUTING:
        # A content cue, rather than a hidden family id, selects which relation matters.
        positive = base.clone()
        negative = base.clone()
        cue = int(torch.randint(0, 2, (), generator=generator).item())
        positive[:, 4] = negative[:, 4] = float(cue * 2 - 1)
        if cue == 0:
            positive[1:3, 0] = 1.0
            negative[[1, 3], 0] = 1.0
        else:
            positive[0, 0], positive[-1, 1] = 1.0, 1.0
            negative[0, 0], negative[-1, 1] = -1.0, 1.0
            positive[3, 0], negative[3, 0] = -1.0, 1.0
    else:  # pragma: no cover - exhaustive enum guard
        raise AssertionError(capability)

    if not torch.isfinite(positive).all() or not torch.isfinite(negative).all():
        raise ValueError("arena generation produced non-finite values")
    return (
        (positive, valid.clone(), coords.clone(), layout, 1),
        (negative, valid.clone(), coords.clone(), layout, 0),
    )


def _pair_marginal_hash(
    pair: tuple[tuple[Tensor, Tensor, Tensor, ArenaLayout, int], ...],
) -> str:
    # This is diagnostic, not a claim that every task preserves every higher-order marginal.
    sorted_values = [torch.sort(member[0], dim=0).values for member in pair]
    aggregate = torch.stack(sorted_values).mean(dim=0)
    if not math.isfinite(float(aggregate.norm().item())):
        raise ValueError("non-finite pair marginal")
    return _tensor_hash(aggregate)
