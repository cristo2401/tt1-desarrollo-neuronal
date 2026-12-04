"""ADN estructural inmutable y verificable para Phase 5-SOL.1."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

from neurodev_phase5sol.primitives import PrimitiveBatch, PrimitiveLayout

from .contracts import SkillABI, SkillKind, batch_layout, validate_skill_batch

STRUCTURAL_DNA_SCHEMA: Final = "phase5-sol1-structural-dna-v1"


@dataclass(frozen=True, slots=True)
class StructuralDNA:
    """Capacidades heredables permitidas, sin identidad del entorno observado."""

    abi: SkillABI
    allowed_skills: tuple[SkillKind, ...]
    maximum_implants: int
    memory_prototypes: int
    gene_dimension: int
    require_causal_sequence: bool = False
    schema: str = STRUCTURAL_DNA_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != STRUCTURAL_DNA_SCHEMA:
            raise ValueError(f"unsupported StructuralDNA schema: {self.schema}")
        if not self.allowed_skills:
            raise ValueError("StructuralDNA must permit at least one skill")
        if len(set(self.allowed_skills)) != len(self.allowed_skills):
            raise ValueError("allowed skills must be unique")
        canonical = tuple(kind for kind in SkillKind if kind in self.allowed_skills)
        if self.allowed_skills != canonical:
            raise ValueError("allowed skills must follow canonical ABI order")
        if not 1 <= self.maximum_implants <= len(self.allowed_skills):
            raise ValueError("maximum implants must fit the resident allowed bank")
        if self.memory_prototypes < 1:
            raise ValueError("at least one inherited memory prototype is required")
        if self.gene_dimension < 1:
            raise ValueError("gene dimension must be positive")
        for kind in self.allowed_skills:
            self.abi.descriptor(kind)

    @classmethod
    def reference(cls) -> StructuralDNA:
        return cls(
            abi=SkillABI.reference(),
            allowed_skills=tuple(SkillKind),
            maximum_implants=len(SkillKind),
            memory_prototypes=8,
            gene_dimension=16,
        )

    def assert_plan(self, skills: Sequence[SkillKind], batch: PrimitiveBatch) -> None:
        """Falla cerrado ante una implantacion ilegal o semanticamente incompatible."""

        selected = tuple(skills)
        if len(selected) > self.maximum_implants:
            raise ValueError("implantation plan exceeds StructuralDNA capacity")
        if len(set(selected)) != len(selected):
            raise ValueError("an implantation plan cannot repeat a resident skill")
        layout = batch_layout(batch)
        for kind in selected:
            if kind not in self.allowed_skills:
                raise ValueError(f"{kind.value} is not permitted by StructuralDNA")
            validate_skill_batch(self.abi, kind, batch)
            descriptor = self.abi.descriptor(kind)
            if (
                self.require_causal_sequence
                and layout is PrimitiveLayout.SEQUENCE
                and not descriptor.causal
            ):
                raise ValueError(f"{kind.value} violates the causal sequence requirement")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "abi": self.abi.to_dict(),
            "allowed_skills": [kind.value for kind in self.allowed_skills],
            "maximum_implants": self.maximum_implants,
            "memory_prototypes": self.memory_prototypes,
            "gene_dimension": self.gene_dimension,
            "require_causal_sequence": self.require_causal_sequence,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> StructuralDNA:
        expected = {
            "schema",
            "abi",
            "allowed_skills",
            "maximum_implants",
            "memory_prototypes",
            "gene_dimension",
            "require_causal_sequence",
        }
        actual = set(payload)
        if actual != expected:
            raise ValueError(
                "StructuralDNA keys mismatch; "
                f"missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
            )
        raw_skills = _list(payload["allowed_skills"], "allowed_skills")
        if not all(isinstance(item, str) for item in raw_skills):
            raise TypeError("allowed_skills must contain strings")
        return cls(
            schema=_string(payload["schema"], "schema"),
            abi=SkillABI.from_dict(_mapping(payload["abi"], "abi")),
            allowed_skills=tuple(SkillKind(_string(item, "allowed skill")) for item in raw_skills),
            maximum_implants=_int(payload["maximum_implants"], "maximum_implants"),
            memory_prototypes=_int(payload["memory_prototypes"], "memory_prototypes"),
            gene_dimension=_int(payload["gene_dimension"], "gene_dimension"),
            require_causal_sequence=_bool(
                payload["require_causal_sequence"], "require_causal_sequence"
            ),
        )

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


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


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean")
    return value
