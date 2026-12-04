"""Deterministic curriculum and resumable batch streams for SOL.1 discovery."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Final, Protocol, TypedDict, cast

import torch
from torch import Tensor
from torch.utils.data import Dataset

from neurodev_phase5sol1.arena import Capability, CapabilityDataset


class TensorSample(TypedDict):
    tokens: Tensor
    valid: Tensor
    coords: Tensor
    layout: Tensor
    target: Tensor


class TensorDatasetProtocol(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> dict[str, Tensor]: ...


@dataclass(frozen=True, slots=True)
class CurriculumStage:
    name: str
    capabilities: tuple[Capability, ...]
    updates: int

    def __post_init__(self) -> None:
        if not self.name or self.updates < 1 or not self.capabilities:
            raise ValueError("curriculum stages require name, capabilities and updates")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("stage capabilities must be unique")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "capabilities": [item.value for item in self.capabilities],
            "updates": self.updates,
        }


DEFAULT_CURRICULUM: Final = (
    CurriculumStage("A_LOCAL", (Capability.VALUE_COPY, Capability.LOCAL_1D), 80),
    CurriculumStage("B_GEOMETRY", (Capability.LOCAL_2D, Capability.DISTANT_BINDING), 80),
    CurriculumStage("C_STATE", (Capability.DELAYED_MEMORY, Capability.DEEP_RESIDUAL), 80),
    CurriculumStage("D_DRIFT", (Capability.SCALE_SHIFT, Capability.MIXED_ROUTING), 80),
    CurriculumStage("A_REVISIT", (Capability.VALUE_COPY, Capability.LOCAL_1D), 80),
)


@dataclass(slots=True)
class CurriculumState:
    stage_index: int = 0
    update_in_stage: int = 0
    global_update: int = 0

    def validate(self, stages: tuple[CurriculumStage, ...]) -> None:
        if self.stage_index < 0 or self.stage_index > len(stages):
            raise ValueError("stage index outside curriculum")
        if self.stage_index == len(stages):
            if self.update_in_stage != 0:
                raise ValueError("completed curriculum must have zero local update")
            return
        if self.update_in_stage < 0 or self.update_in_stage >= stages[self.stage_index].updates:
            raise ValueError("local update outside stage")
        if self.global_update < 0:
            raise ValueError("global update must be non-negative")

    def is_complete(self, stages: tuple[CurriculumStage, ...]) -> bool:
        return self.stage_index == len(stages)

    def advance(self, stages: tuple[CurriculumStage, ...]) -> None:
        self.validate(stages)
        if self.is_complete(stages):
            raise StopIteration("curriculum already complete")
        self.global_update += 1
        self.update_in_stage += 1
        if self.update_in_stage == stages[self.stage_index].updates:
            self.stage_index += 1
            self.update_in_stage = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, int]) -> CurriculumState:
        if set(payload) != {"stage_index", "update_in_stage", "global_update"}:
            raise ValueError("invalid curriculum-state schema")
        return cls(**payload)


class StageDataset(Dataset[dict[str, Tensor]]):
    """A metadata-free view selected by the orchestration layer before training."""

    def __init__(self, source: CapabilityDataset, capabilities: tuple[Capability, ...]) -> None:
        allowed = frozenset(capabilities)
        if not allowed:
            raise ValueError("stage view requires capabilities")
        self.source = source
        self.indices = tuple(
            index
            for index in range(len(source))
            if source.metadata(index).capability in allowed
        )
        if not self.indices:
            raise ValueError("stage view is empty")
        payload = {
            "source_hash": source.dataset_hash,
            "capabilities": sorted(item.value for item in allowed),
            "indices": self.indices,
        }
        self.dataset_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return self.source[self.indices[index]]


class BatchStreamState(TypedDict):
    schema_version: str
    dataset_hash: str
    epoch: int
    cursor: int
    order: list[int]
    generator_state: Tensor
    order_chain_hash: str


class CheckpointableBatchStream:
    """A deterministic, mid-epoch resumable alternative to an opaque DataLoader iterator."""

    def __init__(
        self,
        dataset: TensorDatasetProtocol,
        *,
        dataset_hash: str,
        batch_size: int,
        seed: int,
        shuffle: bool = True,
    ) -> None:
        if batch_size < 1 or len(dataset) < 1:
            raise ValueError("batch stream requires positive batch size and non-empty dataset")
        self.dataset = dataset
        self.dataset_hash = dataset_hash
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch = 0
        self.cursor = 0
        self.order: list[int] = []
        self.order_chain_hash = "0" * 64
        self._new_epoch()

    def next_batch(self) -> TensorSample:
        if self.cursor >= len(self.order):
            self._new_epoch()
        stop = min(self.cursor + self.batch_size, len(self.order))
        indices = self.order[self.cursor : stop]
        self.cursor = stop
        samples = [self.dataset[index] for index in indices]
        keys = {"tokens", "valid", "coords", "layout", "target"}
        if any(set(sample) != keys for sample in samples):
            raise ValueError("unexpected visible dataset fields")
        return cast(
            TensorSample,
            {name: torch.stack([sample[name] for sample in samples]) for name in sorted(keys)},
        )

    def state_dict(self) -> BatchStreamState:
        return {
            "schema_version": "phase5-sol1-batch-stream-v1",
            "dataset_hash": self.dataset_hash,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": list(self.order),
            "generator_state": self.generator.get_state().clone(),
            "order_chain_hash": self.order_chain_hash,
        }

    def load_state_dict(self, state: BatchStreamState) -> None:
        if state["schema_version"] != "phase5-sol1-batch-stream-v1":
            raise ValueError("unsupported batch-stream checkpoint")
        if state["dataset_hash"] != self.dataset_hash:
            raise ValueError("batch-stream dataset hash mismatch")
        order = state["order"]
        if sorted(order) != list(range(len(self.dataset))):
            raise ValueError("batch-stream order is not a dataset permutation")
        cursor = state["cursor"]
        if cursor < 0 or cursor > len(order) or state["epoch"] < 1:
            raise ValueError("invalid batch-stream position")
        generator_state = state["generator_state"]
        if generator_state.dtype is not torch.uint8 or generator_state.ndim != 1:
            raise ValueError("invalid generator state")
        expected_hash = self._chain_hash(
            previous="0" * 64 if state["epoch"] == 1 else None,
            epoch=state["epoch"],
            order=order,
            previous_from_state=state["order_chain_hash"],
        )
        # For epochs >1 the previous chain head is not reconstructible from a compact state;
        # the stored head is still covered by checkpoint-v2's outer digest.
        if state["epoch"] == 1 and expected_hash != state["order_chain_hash"]:
            raise ValueError("batch-stream order hash mismatch")
        self.epoch = state["epoch"]
        self.cursor = cursor
        self.order = list(order)
        self.order_chain_hash = state["order_chain_hash"]
        self.generator.set_state(generator_state.clone())

    def _new_epoch(self) -> None:
        self.epoch += 1
        self.cursor = 0
        if self.shuffle:
            self.order = torch.randperm(len(self.dataset), generator=self.generator).tolist()
        else:
            self.order = list(range(len(self.dataset)))
        self.order_chain_hash = self._chain_hash(
            previous=self.order_chain_hash,
            epoch=self.epoch,
            order=self.order,
        )

    @staticmethod
    def _chain_hash(
        *,
        previous: str | None,
        epoch: int,
        order: list[int],
        previous_from_state: str | None = None,
    ) -> str:
        if previous is None:
            return previous_from_state or ""
        payload = {"previous": previous, "epoch": epoch, "order": order}
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


class ProbeConsumptionLedger:
    """Prevents accidental reuse of a nominally prequential reward block."""

    def __init__(self) -> None:
        self._consumed: set[str] = set()

    def consume(self, probe_id: str) -> None:
        if not probe_id:
            raise ValueError("probe id is required")
        if probe_id in self._consumed:
            raise ValueError(f"probe {probe_id!r} was already consumed")
        self._consumed.add(probe_id)

    def state_dict(self) -> dict[str, object]:
        return {
            "schema_version": "phase5-sol1-probe-ledger-v1",
            "consumed": sorted(self._consumed),
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        if state.get("schema_version") != "phase5-sol1-probe-ledger-v1":
            raise ValueError("unsupported probe ledger")
        raw = state.get("consumed")
        if not isinstance(raw, list) or not all(isinstance(item, str) and item for item in raw):
            raise ValueError("invalid consumed probe list")
        if len(set(raw)) != len(raw):
            raise ValueError("duplicate consumed probe")
        self._consumed = set(raw)
