"""Evolvable, declarative genotype-to-phenotype programs for SOL.1.

The physical tensor ABI and resident supernet stay immutable inside an experiment.  This
module evolves only the regulatory program that selects and orders already resident skills.
Every commit requires paired evidence against the current parent and preserves a Pareto
archive instead of silently collapsing accuracy, retention, damage, and resources.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from neurodev_phase5sol.primitives import PrimitiveLayout

from .contracts import SkillABI, SkillKind

REGULATORY_DNA_SCHEMA: Final = "phase5-sol1-regulatory-dna-v1"
DNA_EVIDENCE_SCHEMA: Final = "phase5-sol1-regulatory-dna-evidence-v1"


class MutationKind(StrEnum):
    ENABLE_SKILL = "ENABLE_SKILL"
    DISABLE_SKILL = "DISABLE_SKILL"
    MOVE_EARLIER = "MOVE_EARLIER"
    MOVE_LATER = "MOVE_LATER"
    INCREASE_CAPACITY = "INCREASE_CAPACITY"
    DECREASE_CAPACITY = "DECREASE_CAPACITY"


@dataclass(frozen=True, slots=True)
class LayoutProgram:
    layout: PrimitiveLayout
    skills: tuple[SkillKind, ...]

    def __post_init__(self) -> None:
        if len(set(self.skills)) != len(self.skills):
            raise ValueError("a layout program cannot repeat a skill")

    def to_dict(self) -> dict[str, object]:
        return {"layout": self.layout.name, "skills": [skill.value for skill in self.skills]}


@dataclass(frozen=True, slots=True)
class RegulatoryDNA:
    """A shape-preserving developmental program, never a dynamically allocated network."""

    abi_sha256: str
    programs: tuple[LayoutProgram, ...]
    maximum_implants: int
    maturity_evidence: int = 2
    prune_evidence: int = 3
    maximum_churn_per_life: int = 16
    schema: str = REGULATORY_DNA_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != REGULATORY_DNA_SCHEMA:
            raise ValueError("unsupported regulatory DNA schema")
        _require_sha256(self.abi_sha256, "ABI")
        expected_layouts = tuple(PrimitiveLayout)
        if tuple(program.layout for program in self.programs) != expected_layouts:
            raise ValueError("layout programs must cover every layout in canonical order")
        if not 1 <= self.maximum_implants <= len(SkillKind):
            raise ValueError("maximum implants must fit the resident skill bank")
        if min(self.maturity_evidence, self.prune_evidence, self.maximum_churn_per_life) < 1:
            raise ValueError("regulatory persistence and churn limits must be positive")
        if self.prune_evidence < self.maturity_evidence:
            raise ValueError("pruning cannot require less evidence than maturity")
        for program in self.programs:
            if len(program.skills) > self.maximum_implants:
                raise ValueError("layout program exceeds maximum implants")

    @classmethod
    def reference(cls, abi: SkillABI | None = None) -> RegulatoryDNA:
        resolved = SkillABI.reference() if abi is None else abi
        return cls(
            abi_sha256=resolved.sha256(),
            programs=(
                LayoutProgram(
                    PrimitiveLayout.SET,
                    (SkillKind.BOTTLENECK_RESIDUAL, SkillKind.GLOBAL_ATTENTION),
                ),
                LayoutProgram(
                    PrimitiveLayout.SEQUENCE,
                    (
                        SkillKind.CAUSAL_CONV1D,
                        SkillKind.CAUSAL_ATTENTION,
                        SkillKind.GATED_MEMORY,
                    ),
                ),
                LayoutProgram(
                    PrimitiveLayout.GRID,
                    (SkillKind.GRID_CONV2D, SkillKind.BOTTLENECK_RESIDUAL),
                ),
            ),
            maximum_implants=3,
        )

    def validate(self, abi: SkillABI) -> None:
        if abi.sha256() != self.abi_sha256:
            raise ValueError("regulatory DNA was built for a different physical ABI")
        for program in self.programs:
            for skill in program.skills:
                if program.layout not in abi.descriptor(skill).allowed_layouts:
                    raise ValueError(
                        f"{skill.value} is incompatible with {program.layout.name}"
                    )

    def program(self, layout: PrimitiveLayout) -> LayoutProgram:
        return self.programs[tuple(PrimitiveLayout).index(layout)]

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "abi_sha256": self.abi_sha256,
            "programs": [program.to_dict() for program in self.programs],
            "maximum_implants": self.maximum_implants,
            "maturity_evidence": self.maturity_evidence,
            "prune_evidence": self.prune_evidence,
            "maximum_churn_per_life": self.maximum_churn_per_life,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> RegulatoryDNA:
        expected = {
            "schema",
            "abi_sha256",
            "programs",
            "maximum_implants",
            "maturity_evidence",
            "prune_evidence",
            "maximum_churn_per_life",
        }
        if set(payload) != expected:
            raise ValueError("regulatory DNA keys mismatch")
        raw_programs = payload["programs"]
        if not isinstance(raw_programs, list):
            raise TypeError("programs must be a list")
        programs: list[LayoutProgram] = []
        for item in raw_programs:
            if not isinstance(item, dict) or set(item) != {"layout", "skills"}:
                raise TypeError("invalid layout program")
            layout = item["layout"]
            skills = item["skills"]
            if not isinstance(layout, str) or not isinstance(skills, list):
                raise TypeError("invalid layout program values")
            if not all(isinstance(skill, str) for skill in skills):
                raise TypeError("program skills must be strings")
            programs.append(
                LayoutProgram(
                    PrimitiveLayout[layout],
                    tuple(SkillKind(skill) for skill in skills),
                )
            )
        raw_schema = payload["schema"]
        raw_abi_sha256 = payload["abi_sha256"]
        raw_maximum_implants = payload["maximum_implants"]
        raw_maturity_evidence = payload["maturity_evidence"]
        raw_prune_evidence = payload["prune_evidence"]
        raw_maximum_churn = payload["maximum_churn_per_life"]
        if not isinstance(raw_schema, str) or not isinstance(raw_abi_sha256, str):
            raise TypeError("regulatory DNA schema/hashes must be strings")
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in (
                raw_maximum_implants,
                raw_maturity_evidence,
                raw_prune_evidence,
                raw_maximum_churn,
            )
        ):
            raise TypeError("regulatory DNA limits must be integers")
        assert isinstance(raw_maximum_implants, int)
        assert isinstance(raw_maturity_evidence, int)
        assert isinstance(raw_prune_evidence, int)
        assert isinstance(raw_maximum_churn, int)
        return cls(
            schema=raw_schema,
            abi_sha256=raw_abi_sha256,
            programs=tuple(programs),
            maximum_implants=raw_maximum_implants,
            maturity_evidence=raw_maturity_evidence,
            prune_evidence=raw_prune_evidence,
            maximum_churn_per_life=raw_maximum_churn,
        )

    def sha256(self) -> str:
        return _json_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class DNAMutation:
    parent_sha256: str
    candidate: RegulatoryDNA
    kind: MutationKind
    layout: PrimitiveLayout | None
    skill: SkillKind | None

    def __post_init__(self) -> None:
        _require_sha256(self.parent_sha256, "parent")
        if self.candidate.sha256() == self.parent_sha256:
            raise ValueError("a DNA mutation must change the parent")

    @property
    def mutation_sha256(self) -> str:
        return _json_sha256(
            {
                "parent_sha256": self.parent_sha256,
                "candidate_sha256": self.candidate.sha256(),
                "kind": self.kind.value,
                "layout": None if self.layout is None else self.layout.name,
                "skill": None if self.skill is None else self.skill.value,
            }
        )


def enumerate_single_mutations(
    parent: RegulatoryDNA,
    abi: SkillABI | None = None,
) -> tuple[DNAMutation, ...]:
    """Enumerate a closed, result-independent one-edit neighborhood."""

    resolved = SkillABI.reference() if abi is None else abi
    parent.validate(resolved)
    mutations: list[DNAMutation] = []
    for layout_program in parent.programs:
        compatible = tuple(
            skill
            for skill in SkillKind
            if skill is not SkillKind.IDENTITY
            and layout_program.layout in resolved.descriptor(skill).allowed_layouts
        )
        for skill in compatible:
            skills = list(layout_program.skills)
            if skill in skills:
                if len(skills) == 1:
                    continue
                skills.remove(skill)
                kind = MutationKind.DISABLE_SKILL
            else:
                if len(skills) >= parent.maximum_implants:
                    continue
                skills.append(skill)
                kind = MutationKind.ENABLE_SKILL
            candidate = _replace_program(parent, layout_program.layout, tuple(skills))
            mutations.append(
                DNAMutation(parent.sha256(), candidate, kind, layout_program.layout, skill)
            )
        for index, ordered_skill in enumerate(layout_program.skills):
            if index > 0:
                moved = list(layout_program.skills)
                moved[index - 1], moved[index] = moved[index], moved[index - 1]
                mutations.append(
                    DNAMutation(
                        parent.sha256(),
                        _replace_program(parent, layout_program.layout, tuple(moved)),
                        MutationKind.MOVE_EARLIER,
                        layout_program.layout,
                        ordered_skill,
                    )
                )
            if index + 1 < len(layout_program.skills):
                moved = list(layout_program.skills)
                moved[index], moved[index + 1] = moved[index + 1], moved[index]
                mutations.append(
                    DNAMutation(
                        parent.sha256(),
                        _replace_program(parent, layout_program.layout, tuple(moved)),
                        MutationKind.MOVE_LATER,
                        layout_program.layout,
                        ordered_skill,
                    )
                )
    longest = max(len(program.skills) for program in parent.programs)
    if parent.maximum_implants < len(SkillKind):
        mutations.append(
            DNAMutation(
                parent.sha256(),
                _replace_capacity(parent, parent.maximum_implants + 1),
                MutationKind.INCREASE_CAPACITY,
                None,
                None,
            )
        )
    if parent.maximum_implants > max(1, longest):
        mutations.append(
            DNAMutation(
                parent.sha256(),
                _replace_capacity(parent, parent.maximum_implants - 1),
                MutationKind.DECREASE_CAPACITY,
                None,
                None,
            )
        )
    unique = {mutation.candidate.sha256(): mutation for mutation in mutations}
    return tuple(unique[key] for key in sorted(unique))


@dataclass(frozen=True, slots=True)
class PairedDNAEvidence:
    parent_sha256: str
    candidate_sha256: str
    pair_sha256: str
    adaptation_delta: float
    retention_delta: float
    maximum_damage: float
    resident_parameter_delta: int
    training_mac_delta: float
    constraints_feasible: bool
    schema: str = DNA_EVIDENCE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != DNA_EVIDENCE_SCHEMA:
            raise ValueError("unsupported DNA evidence schema")
        for value, name in (
            (self.parent_sha256, "parent"),
            (self.candidate_sha256, "candidate"),
            (self.pair_sha256, "pair"),
        ):
            _require_sha256(value, name)
        numbers = (
            self.adaptation_delta,
            self.retention_delta,
            self.maximum_damage,
            self.training_mac_delta,
        )
        if not all(math.isfinite(value) for value in numbers):
            raise ValueError("DNA evidence must be finite")
        if self.maximum_damage < 0.0:
            raise ValueError("maximum damage cannot be negative")


@dataclass(frozen=True, slots=True)
class BehavioralSignature:
    active_skills: int
    attention_skills: int
    convolution_skills: int
    memory_enabled: bool
    maximum_depth: int

    def key(self) -> str:
        return (
            f"a{self.active_skills}-attn{self.attention_skills}-conv{self.convolution_skills}-"
            f"mem{int(self.memory_enabled)}-d{self.maximum_depth}"
        )


def behavioral_signature(program: RegulatoryDNA) -> BehavioralSignature:
    selected = [skill for layout in program.programs for skill in layout.skills]
    return BehavioralSignature(
        active_skills=len(set(selected)),
        attention_skills=sum(
            skill in {SkillKind.GLOBAL_ATTENTION, SkillKind.CAUSAL_ATTENTION}
            for skill in selected
        ),
        convolution_skills=sum(
            skill in {SkillKind.CAUSAL_CONV1D, SkillKind.GRID_CONV2D} for skill in selected
        ),
        memory_enabled=SkillKind.GATED_MEMORY in selected,
        maximum_depth=max(len(item.skills) for item in program.programs),
    )


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    program: RegulatoryDNA
    evidence: PairedDNAEvidence


class ParetoDNAArchive:
    """Bounded-by-dominance quality-diversity archive over structural signatures."""

    def __init__(self) -> None:
        self._cells: dict[str, list[ArchiveEntry]] = {}

    def offer(self, entry: ArchiveEntry) -> bool:
        if entry.program.sha256() != entry.evidence.candidate_sha256:
            raise ValueError("archive entry program/evidence mismatch")
        key = behavioral_signature(entry.program).key()
        cell = self._cells.setdefault(key, [])
        if any(existing.evidence.pair_sha256 == entry.evidence.pair_sha256 for existing in cell):
            return False
        if any(_dominates(existing.evidence, entry.evidence) for existing in cell):
            return False
        self._cells[key] = [
            existing
            for existing in cell
            if not _dominates(entry.evidence, existing.evidence)
        ]
        self._cells[key].append(entry)
        self._cells[key].sort(
            key=lambda item: (item.program.sha256(), item.evidence.pair_sha256)
        )
        return True

    def entries(self) -> tuple[ArchiveEntry, ...]:
        return tuple(
            entry for key in sorted(self._cells) for entry in self._cells[key]
        )


@dataclass(frozen=True, slots=True)
class DNACommitAudit:
    accepted: bool
    reason: str
    parent_sha256: str
    candidate_sha256: str
    mutation_sha256: str
    pair_sha256: str
    archive_accepted: bool
    audit_sha256: str


class RegulatoryDNAEngine:
    def __init__(
        self,
        initial: RegulatoryDNA,
        *,
        minimum_adaptation_delta: float = 0.0,
        retention_noninferiority: float = 0.02,
        maximum_damage: float = 0.25,
    ) -> None:
        initial.validate(SkillABI.reference())
        if retention_noninferiority < 0.0 or maximum_damage < 0.0:
            raise ValueError("DNA safety thresholds cannot be negative")
        self.current = initial
        self.minimum_adaptation_delta = minimum_adaptation_delta
        self.retention_noninferiority = retention_noninferiority
        self.maximum_damage = maximum_damage
        self.archive = ParetoDNAArchive()
        self.audits: list[DNACommitAudit] = []

    def commit(
        self,
        mutation: DNAMutation,
        evidence: PairedDNAEvidence,
    ) -> DNACommitAudit:
        if mutation.parent_sha256 != self.current.sha256():
            raise ValueError("mutation is not based on the current regulatory DNA")
        if evidence.parent_sha256 != mutation.parent_sha256:
            raise ValueError("evidence parent does not match mutation")
        if evidence.candidate_sha256 != mutation.candidate.sha256():
            raise ValueError("evidence candidate does not match mutation")
        reasons: list[str] = []
        if not evidence.constraints_feasible:
            reasons.append("CONSTRAINT_BREACH")
        if evidence.adaptation_delta <= self.minimum_adaptation_delta:
            reasons.append("NO_POSITIVE_ADAPTATION")
        if evidence.retention_delta < -self.retention_noninferiority:
            reasons.append("RETENTION_INFERIOR")
        if evidence.maximum_damage > self.maximum_damage:
            reasons.append("DAMAGE_LIMIT")
        accepted = not reasons
        archive_accepted = False
        if accepted:
            self.current = mutation.candidate
            archive_accepted = self.archive.offer(ArchiveEntry(self.current, evidence))
        reason = "COMMITTED" if accepted else "+".join(reasons)
        payload = {
            "accepted": accepted,
            "reason": reason,
            "parent_sha256": mutation.parent_sha256,
            "candidate_sha256": mutation.candidate.sha256(),
            "mutation_sha256": mutation.mutation_sha256,
            "pair_sha256": evidence.pair_sha256,
            "archive_accepted": archive_accepted,
        }
        audit = DNACommitAudit(
            accepted=accepted,
            reason=reason,
            parent_sha256=mutation.parent_sha256,
            candidate_sha256=mutation.candidate.sha256(),
            mutation_sha256=mutation.mutation_sha256,
            pair_sha256=evidence.pair_sha256,
            archive_accepted=archive_accepted,
            audit_sha256=_json_sha256(payload),
        )
        self.audits.append(audit)
        return audit


def _replace_program(
    parent: RegulatoryDNA,
    layout: PrimitiveLayout,
    skills: tuple[SkillKind, ...],
) -> RegulatoryDNA:
    programs = tuple(
        LayoutProgram(item.layout, skills if item.layout is layout else item.skills)
        for item in parent.programs
    )
    candidate = RegulatoryDNA(
        abi_sha256=parent.abi_sha256,
        programs=programs,
        maximum_implants=parent.maximum_implants,
        maturity_evidence=parent.maturity_evidence,
        prune_evidence=parent.prune_evidence,
        maximum_churn_per_life=parent.maximum_churn_per_life,
    )
    candidate.validate(SkillABI.reference())
    return candidate


def _replace_capacity(parent: RegulatoryDNA, maximum_implants: int) -> RegulatoryDNA:
    return RegulatoryDNA(
        abi_sha256=parent.abi_sha256,
        programs=parent.programs,
        maximum_implants=maximum_implants,
        maturity_evidence=parent.maturity_evidence,
        prune_evidence=parent.prune_evidence,
        maximum_churn_per_life=parent.maximum_churn_per_life,
    )


def _dominates(left: PairedDNAEvidence, right: PairedDNAEvidence) -> bool:
    left_objectives = (
        left.adaptation_delta,
        left.retention_delta,
        -left.maximum_damage,
        -float(left.resident_parameter_delta),
        -left.training_mac_delta,
    )
    right_objectives = (
        right.adaptation_delta,
        right.retention_delta,
        -right.maximum_damage,
        -float(right.resident_parameter_delta),
        -right.training_mac_delta,
    )
    return all(a >= b for a, b in zip(left_objectives, right_objectives, strict=True)) and any(
        a > b for a, b in zip(left_objectives, right_objectives, strict=True)
    )


def _json_sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _require_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a lowercase SHA-256")
