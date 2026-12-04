from __future__ import annotations

import hashlib

import pytest
from neurodev_phase5sol.primitives import PrimitiveLayout

from neurodev_phase5sol1.contracts import SkillABI, SkillKind
from neurodev_phase5sol1.regulatory_dna import (
    ArchiveEntry,
    MutationKind,
    PairedDNAEvidence,
    ParetoDNAArchive,
    RegulatoryDNA,
    RegulatoryDNAEngine,
    behavioral_signature,
    enumerate_single_mutations,
)


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _evidence(
    parent: RegulatoryDNA,
    candidate: RegulatoryDNA,
    *,
    adaptation: float = 0.1,
    retention: float = 0.0,
    damage: float = 0.1,
    parameters: int = 0,
    macs: float = 0.0,
    feasible: bool = True,
) -> PairedDNAEvidence:
    return PairedDNAEvidence(
        parent_sha256=parent.sha256(),
        candidate_sha256=candidate.sha256(),
        pair_sha256=_hash(
            f"{candidate.sha256()}:{adaptation}:{retention}:{damage}:{parameters}:{macs}:{feasible}"
        ),
        adaptation_delta=adaptation,
        retention_delta=retention,
        maximum_damage=damage,
        resident_parameter_delta=parameters,
        training_mac_delta=macs,
        constraints_feasible=feasible,
    )


def test_reference_roundtrip_and_abi_validation() -> None:
    dna = RegulatoryDNA.reference()
    assert RegulatoryDNA.from_dict(dna.to_dict()) == dna
    dna.validate(SkillABI.reference())
    assert dna.program(PrimitiveLayout.SET).skills == (
        SkillKind.BOTTLENECK_RESIDUAL,
        SkillKind.GLOBAL_ATTENTION,
    )


def test_single_mutation_catalog_is_deterministic_unique_and_compatible() -> None:
    parent = RegulatoryDNA.reference()
    first = enumerate_single_mutations(parent)
    second = enumerate_single_mutations(parent)
    assert [item.mutation_sha256 for item in first] == [item.mutation_sha256 for item in second]
    assert len({item.candidate.sha256() for item in first}) == len(first)
    observed_kinds = {item.kind for item in first}
    assert observed_kinds >= {
        MutationKind.ENABLE_SKILL,
        MutationKind.DISABLE_SKILL,
        MutationKind.INCREASE_CAPACITY,
    }
    assert observed_kinds & {MutationKind.MOVE_EARLIER, MutationKind.MOVE_LATER}
    for mutation in first:
        mutation.candidate.validate(SkillABI.reference())


def test_commit_requires_positive_safe_paired_evidence() -> None:
    parent = RegulatoryDNA.reference()
    mutation = enumerate_single_mutations(parent)[0]
    engine = RegulatoryDNAEngine(parent)
    rejected = engine.commit(
        mutation,
        _evidence(parent, mutation.candidate, adaptation=-0.01),
    )
    assert rejected.accepted is False
    assert engine.current == parent

    accepted = engine.commit(mutation, _evidence(parent, mutation.candidate))
    assert accepted.accepted is True
    assert accepted.archive_accepted is True
    assert engine.current == mutation.candidate
    assert len(accepted.audit_sha256) == 64


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"feasible": False}, "CONSTRAINT_BREACH"),
        ({"retention": -0.03}, "RETENTION_INFERIOR"),
        ({"damage": 0.3}, "DAMAGE_LIMIT"),
    ],
)
def test_commit_fails_closed_on_each_orthogonal_gate(
    overrides: dict[str, object], reason: str
) -> None:
    parent = RegulatoryDNA.reference()
    mutation = enumerate_single_mutations(parent)[0]
    evidence = _evidence(parent, mutation.candidate, **overrides)  # type: ignore[arg-type]
    audit = RegulatoryDNAEngine(parent).commit(mutation, evidence)
    assert audit.accepted is False
    assert reason in audit.reason


def test_pareto_archive_keeps_tradeoffs_and_rejects_dominated_candidate() -> None:
    parent = RegulatoryDNA.reference()
    candidate = enumerate_single_mutations(parent)[0].candidate
    archive = ParetoDNAArchive()
    strong_accuracy = ArchiveEntry(
        candidate,
        _evidence(parent, candidate, adaptation=0.2, retention=0.0, macs=10.0),
    )
    efficient = ArchiveEntry(
        candidate,
        _evidence(parent, candidate, adaptation=0.1, retention=0.0, macs=1.0),
    )
    dominated = ArchiveEntry(
        candidate,
        _evidence(parent, candidate, adaptation=0.05, retention=-0.01, macs=20.0),
    )
    assert archive.offer(strong_accuracy)
    assert archive.offer(efficient)
    assert not archive.offer(dominated)
    assert len(archive.entries()) == 2


def test_behavior_signature_contains_structure_but_no_environment_identity() -> None:
    signature = behavioral_signature(RegulatoryDNA.reference())
    assert signature.attention_skills == 2
    assert signature.convolution_skills == 2
    assert signature.memory_enabled is True
    assert "task" not in signature.key().lower()


def test_mismatched_evidence_cannot_commit() -> None:
    parent = RegulatoryDNA.reference()
    mutations = enumerate_single_mutations(parent)
    engine = RegulatoryDNAEngine(parent)
    with pytest.raises(ValueError, match="candidate"):
        engine.commit(
            mutations[0],
            _evidence(parent, mutations[1].candidate),
        )
