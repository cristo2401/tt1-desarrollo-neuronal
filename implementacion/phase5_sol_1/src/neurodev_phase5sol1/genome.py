"""Genoma aprendido: genes, prototipos, regulacion y habilidades heredables."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast

import torch
from neurodev_phase5sol.primitives import PrimitiveBatch
from torch import Tensor, nn

from .contracts import (
    MODEL_DIMENSION,
    EpisodicMemoryState,
    SkillKind,
    mask_delta,
)
from .dna import StructuralDNA
from .skill_library import SkillLibrary

HERITABLE_MANIFEST_SCHEMA: Final = "phase5-sol1-heritable-state-v1"


@dataclass(frozen=True, slots=True)
class TensorRecord:
    name: str
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("tensor record name cannot be empty")
        if any(dimension < 0 for dimension in self.shape):
            raise ValueError("tensor record dimensions cannot be negative")
        if not self.dtype.startswith("torch."):
            raise ValueError("tensor record dtype must use the torch namespace")

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype}


@dataclass(frozen=True, slots=True)
class HeritableManifest:
    """Manifiesto auditable de un estado heredable, separado del fenotipo."""

    structural_dna_sha256: str
    skill_abi_sha256: str
    state_sha256: str
    tensors: tuple[TensorRecord, ...]
    schema: str = HERITABLE_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != HERITABLE_MANIFEST_SCHEMA:
            raise ValueError(f"unsupported heritable manifest schema: {self.schema}")
        for name, digest in (
            ("StructuralDNA", self.structural_dna_sha256),
            ("skill ABI", self.skill_abi_sha256),
            ("state", self.state_sha256),
        ):
            if not _is_sha256(digest):
                raise ValueError(f"{name} hash must be lowercase SHA-256")
        names = tuple(record.name for record in self.tensors)
        if names != tuple(sorted(names)) or len(set(names)) != len(names):
            raise ValueError("tensor records must be unique and sorted")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "structural_dna_sha256": self.structural_dna_sha256,
            "skill_abi_sha256": self.skill_abi_sha256,
            "state_sha256": self.state_sha256,
            "tensors": [record.to_dict() for record in self.tensors],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> HeritableManifest:
        expected = {
            "schema",
            "structural_dna_sha256",
            "skill_abi_sha256",
            "state_sha256",
            "tensors",
        }
        actual = set(payload)
        if actual != expected:
            raise ValueError(
                "heritable manifest keys mismatch; "
                f"missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
            )
        raw_records = _list(payload["tensors"], "tensors")
        records: list[TensorRecord] = []
        for raw_record in raw_records:
            record = _mapping(raw_record, "tensor record")
            if set(record) != {"name", "shape", "dtype"}:
                raise ValueError("tensor record keys mismatch")
            raw_shape = _list(record["shape"], "shape")
            shape = tuple(_int(item, "shape item") for item in raw_shape)
            records.append(
                TensorRecord(
                    name=_string(record["name"], "name"),
                    shape=shape,
                    dtype=_string(record["dtype"], "dtype"),
                )
            )
        return cls(
            schema=_string(payload["schema"], "schema"),
            structural_dna_sha256=_string(
                payload["structural_dna_sha256"], "structural_dna_sha256"
            ),
            skill_abi_sha256=_string(payload["skill_abi_sha256"], "skill_abi_sha256"),
            state_sha256=_string(payload["state_sha256"], "state_sha256"),
            tensors=tuple(records),
        )


@dataclass(frozen=True, slots=True)
class GenomeExpression:
    """Traza diferenciable de una implantacion individual."""

    kind: SkillKind
    raw_delta: Tensor
    modulated_delta: Tensor
    expressed_delta: Tensor
    gain: Tensor
    read_weights: Tensor | None = None
    next_memory: EpisodicMemoryState | None = None

    def __post_init__(self) -> None:
        if (
            self.raw_delta.shape != self.modulated_delta.shape
            or self.raw_delta.shape != self.expressed_delta.shape
        ):
            raise ValueError("all expression deltas must have identical shapes")
        if self.gain.numel() != 1 or not bool(torch.isfinite(self.gain).all()):
            raise ValueError("expression gain must be one finite scalar")
        if not bool(torch.isfinite(self.modulated_delta).all()):
            raise ValueError("modulated skill delta must be finite")
        if not bool(torch.isfinite(self.expressed_delta).all()):
            raise ValueError("expressed skill delta must be finite")


class LearnedGenome(nn.Module):
    """Unica parte heredable: no contiene adapters ni cabezas de salida."""

    def __init__(
        self,
        dna: StructuralDNA | None = None,
    ) -> None:
        super().__init__()
        self.dna = StructuralDNA.reference() if dna is None else dna
        self.library = SkillLibrary(self.dna.abi)
        skill_count = len(SkillKind)
        self.genes = nn.Parameter(torch.empty(skill_count, self.dna.gene_dimension))
        self.prototypes = nn.Parameter(torch.empty(self.dna.memory_prototypes, MODEL_DIMENSION))
        self.regulation = nn.Parameter(torch.zeros(skill_count))
        self.gene_affine = nn.Linear(self.dna.gene_dimension, 2 * MODEL_DIMENSION)
        nn.init.normal_(self.genes, mean=0.0, std=0.02)
        nn.init.normal_(self.prototypes, mean=0.0, std=0.02)

    def express(
        self,
        kind: SkillKind,
        batch: PrimitiveBatch,
        memory_state: EpisodicMemoryState | None = None,
    ) -> GenomeExpression:
        self.dna.assert_plan((kind,), batch)
        result = self.library.forward(kind, batch, self.prototypes, memory_state)
        index = tuple(SkillKind).index(kind)
        gain = torch.tanh(self.regulation[index])

        if kind is SkillKind.IDENTITY:
            modulated = torch.zeros_like(result.delta)
        else:
            conditioning = self.gene_affine(self.genes[index])
            raw_scale, raw_shift = conditioning.chunk(2, dim=-1)
            scale = 1.0 + 0.1 * torch.tanh(raw_scale)
            shift = 0.1 * torch.tanh(raw_shift)
            modulated = result.delta * scale[None, None, :] + shift[None, None, :]
            modulated = mask_delta(modulated, batch)
        expressed = mask_delta(gain * modulated, batch)
        return GenomeExpression(
            kind=kind,
            raw_delta=result.delta,
            modulated_delta=modulated,
            expressed_delta=expressed,
            gain=gain,
            read_weights=result.read_weights,
            next_memory=result.next_memory,
        )

    def heritable_state_dict(self) -> dict[str, Tensor]:
        """Copia detached del estado que puede cruzar generaciones."""

        return {name: tensor.detach().clone() for name, tensor in self.state_dict().items()}

    def heritable_manifest(self) -> HeritableManifest:
        return _manifest_for_state(self.dna, self.heritable_state_dict())

    def export_heritable(self) -> tuple[dict[str, Tensor], HeritableManifest]:
        """Captura estado y manifiesto desde el mismo snapshot logico."""

        state = self.heritable_state_dict()
        return state, _manifest_for_state(self.dna, state)

    def load_heritable(
        self,
        state: Mapping[str, Tensor],
        manifest: HeritableManifest,
    ) -> None:
        """Restaura solo si ADN, ABI, nombres, formas, dtypes y bytes coinciden."""

        if manifest.structural_dna_sha256 != self.dna.sha256():
            raise ValueError("heritable checkpoint StructuralDNA mismatch")
        if manifest.skill_abi_sha256 != self.dna.abi.sha256():
            raise ValueError("heritable checkpoint skill ABI mismatch")
        observed = _manifest_for_state(self.dna, state)
        if observed != manifest:
            raise ValueError("heritable checkpoint manifest mismatch")
        expected_records = _manifest_for_state(self.dna, self.heritable_state_dict()).tensors
        if manifest.tensors != expected_records:
            raise ValueError("heritable checkpoint tensor schema mismatch")
        self.load_state_dict(dict(state), strict=True)


def _manifest_for_state(dna: StructuralDNA, state: Mapping[str, Tensor]) -> HeritableManifest:
    records: list[TensorRecord] = []
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        if not isinstance(tensor, Tensor):
            raise TypeError(f"heritable state {name} must be a tensor")
        cpu = tensor.detach().cpu().contiguous()
        if not bool(torch.isfinite(cpu).all()):
            raise ValueError(f"heritable state {name} must be finite")
        record = TensorRecord(name, tuple(cpu.shape), str(cpu.dtype))
        records.append(record)
        header = f"{name}\0{record.dtype}\0{','.join(map(str, record.shape))}\0"
        digest.update(header.encode("utf-8"))
        digest.update(cpu.view(torch.uint8).numpy().tobytes())
    return HeritableManifest(
        structural_dna_sha256=dna.sha256(),
        skill_abi_sha256=dna.abi.sha256(),
        state_sha256=digest.hexdigest(),
        tensors=tuple(records),
    )


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return cast(dict[str, object], value)


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list")
    return cast(list[object], value)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value
