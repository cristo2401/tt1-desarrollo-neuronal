"""Probe fijo, hasheado y explícitamente separado del test sellado."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, slots=True)
class ProbeSet:
    probe_id: str
    split: str
    observations: Tensor
    targets: Tensor
    dataset_hash: str | None = None
    split_hash: str | None = None

    def __post_init__(self) -> None:
        if self.split == "sealed_test" or "test" in self.split.lower():
            raise ValueError("intervention probes can never use a test split")
        if self.observations.shape[0] != self.targets.shape[0]:
            raise ValueError("probe observations and targets have different sizes")

    @property
    def probe_hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.probe_id.encode())
        digest.update(self.split.encode())
        digest.update(self.observations.detach().cpu().contiguous().numpy().tobytes())
        digest.update(self.targets.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()
