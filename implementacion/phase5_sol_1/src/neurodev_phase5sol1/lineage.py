"""Aprendizaje auditable entre vidas para Phase 5-SOL.1.

Un bundle de linaje contiene solo estado heredable.  Cada vida receptora aporta
un fenotipo, optimizadores y memoria episodica recien creados; la importacion no
puede escribirlos.  Las semillas de inicializacion, curriculum, orden y
evaluacion se derivan en dominios separados para evitar acoplamientos ocultos.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import TracebackType
from typing import Any, Final, Literal, Self, cast

import torch
from torch import Tensor, nn

from .contracts import EpisodicMemoryState, SkillABI
from .controller import (
    CausalContextualBandit,
    DetachedObservation,
    DiscreteCQLController,
    OptionKind,
    OptionTransition,
)
from .genome import LearnedGenome
from .meta_controller import (
    PPO_HERITABLE_SCHEMA,
    MaskedRecurrentPPO,
)
from .regulatory_dna import RegulatoryDNA
from .transactions import (
    RNGSnapshot,
    capture_rng_state,
    deep_clone_state,
    restore_rng_state,
    state_sha256,
)

LINEAGE_SCHEMA: Final = "phase5-sol1-lineage-v3"
LEGACY_LINEAGE_SCHEMA: Final = "phase5-sol1-lineage-v1"
LEGACY_LINEAGE_SCHEMA_V2: Final = "phase5-sol1-lineage-v2"
REPLAY_SCHEMA: Final = "phase5-sol1-lineage-replay-v1"
SEED_SCHEMA: Final = "phase5-sol1-life-seeds-v1"
REGULATORY_HOLDER_SCHEMA: Final = "phase5-sol1-regulatory-holder-v1"


class LineageCondition(StrEnum):
    RESET = "RESET"
    FULL = "FULL"
    CONTROLLER_ONLY = "CONTROLLER_ONLY"
    GENOME_ONLY = "GENOME_ONLY"
    REGULATORY_DNA_ONLY = "REGULATORY_DNA_ONLY"


class GenomeComponent(StrEnum):
    SKILL_WEIGHTS = "SKILL_WEIGHTS"
    PROTOTYPES = "PROTOTYPES"
    GENES = "GENES"
    REGULATION = "REGULATION"


class SeedStream(StrEnum):
    INITIALIZATION = "INITIALIZATION"
    CURRICULUM = "CURRICULUM"
    ORDER = "ORDER"
    POLICY_EVALUATION = "POLICY_EVALUATION"


@dataclass(frozen=True, slots=True)
class InheritancePolicy:
    skill_weights: bool = False
    prototypes: bool = False
    genes: bool = False
    regulation: bool = False
    bandit: bool = False
    cql: bool = False
    replay: bool = False
    regulatory_dna: bool = False
    ppo: bool = False

    @classmethod
    def for_condition(cls, condition: LineageCondition) -> InheritancePolicy:
        if condition is LineageCondition.RESET:
            return cls()
        if condition is LineageCondition.FULL:
            return cls(True, True, True, True, True, True, True, True, True)
        if condition is LineageCondition.CONTROLLER_ONLY:
            return cls(bandit=True, cql=True, replay=True, ppo=True)
        if condition is LineageCondition.GENOME_ONLY:
            return cls(True, True, True, True)
        if condition is LineageCondition.REGULATORY_DNA_ONLY:
            return cls(regulatory_dna=True)
        raise AssertionError("unreachable lineage condition")

    @property
    def genome_components(self) -> tuple[GenomeComponent, ...]:
        enabled = {
            GenomeComponent.SKILL_WEIGHTS: self.skill_weights,
            GenomeComponent.PROTOTYPES: self.prototypes,
            GenomeComponent.GENES: self.genes,
            GenomeComponent.REGULATION: self.regulation,
        }
        return tuple(component for component in GenomeComponent if enabled[component])

    @property
    def selected_names(self) -> tuple[str, ...]:
        names = [component.value for component in self.genome_components]
        names.extend(
            name
            for name, enabled in (
                ("BANDIT", self.bandit),
                ("CQL", self.cql),
                ("REPLAY", self.replay),
                ("REGULATORY_DNA", self.regulatory_dna),
                ("PPO", self.ppo),
            )
            if enabled
        )
        return tuple(names)


@dataclass(frozen=True, slots=True)
class LifeSeeds:
    """Semillas deterministas con separacion criptografica de dominios."""

    source_seed: int
    life_index: int
    initialization: int
    curriculum: int
    order: int
    policy_evaluation: int
    schema: str = SEED_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SEED_SCHEMA or self.source_seed < 0 or self.life_index < 0:
            raise ValueError("invalid life seed plan")
        derived = (
            self.initialization,
            self.curriculum,
            self.order,
            self.policy_evaluation,
        )
        if any(seed < 0 or seed >= 2**63 for seed in derived):
            raise ValueError("derived seeds must lie in [0, 2**63)")
        if len(set(derived)) != len(derived):
            raise ValueError("life seed streams must be distinct")

    @classmethod
    def derive(cls, source_seed: int, life_index: int) -> LifeSeeds:
        if source_seed < 0 or life_index < 0:
            raise ValueError("source seed and life index must be non-negative")
        values = {stream: _domain_seed(source_seed, life_index, stream) for stream in SeedStream}
        return cls(
            source_seed=source_seed,
            life_index=life_index,
            initialization=values[SeedStream.INITIALIZATION],
            curriculum=values[SeedStream.CURRICULUM],
            order=values[SeedStream.ORDER],
            policy_evaluation=values[SeedStream.POLICY_EVALUATION],
        )

    def seed(self, stream: SeedStream) -> int:
        return {
            SeedStream.INITIALIZATION: self.initialization,
            SeedStream.CURRICULUM: self.curriculum,
            SeedStream.ORDER: self.order,
            SeedStream.POLICY_EVALUATION: self.policy_evaluation,
        }[stream]

    def generator(self, stream: SeedStream, *, device: str = "cpu") -> torch.Generator:
        return torch.Generator(device=device).manual_seed(self.seed(stream))

    def to_dict(self) -> dict[str, int | str]:
        return {
            "schema": self.schema,
            "source_seed": self.source_seed,
            "life_index": self.life_index,
            "initialization": self.initialization,
            "curriculum": self.curriculum,
            "order": self.order,
            "policy_evaluation": self.policy_evaluation,
        }

    def sha256(self) -> str:
        return state_sha256(self.to_dict())


def _domain_seed(source_seed: int, life_index: int, stream: SeedStream) -> int:
    payload = f"{SEED_SCHEMA}|{source_seed}|{life_index}|{stream.value}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def transition_sha256(transition: OptionTransition) -> str:
    return state_sha256(_transition_to_state(transition))


class DeduplicatedReplay:
    """Replay portable que hace idempotente la herencia entre vidas."""

    def __init__(self, transitions: Sequence[OptionTransition] = ()) -> None:
        self._entries: dict[str, OptionTransition] = {}
        self.extend(transitions)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def transitions(self) -> tuple[OptionTransition, ...]:
        return tuple(self._entries.values())

    @property
    def digests(self) -> tuple[str, ...]:
        return tuple(self._entries)

    def add(self, transition: OptionTransition) -> bool:
        digest = transition_sha256(transition)
        if digest in self._entries:
            return False
        self._entries[digest] = _transition_from_state(_transition_to_state(transition))
        return True

    def extend(self, transitions: Sequence[OptionTransition]) -> int:
        return sum(int(self.add(transition)) for transition in transitions)

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": REPLAY_SCHEMA,
            "entries": [
                {
                    "sha256": digest,
                    "transition": _transition_to_state(transition),
                }
                for digest, transition in self._entries.items()
            ],
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if set(state) != {"schema", "entries"} or state["schema"] != REPLAY_SCHEMA:
            raise ValueError("unsupported lineage replay state")
        raw_entries = state["entries"]
        if not isinstance(raw_entries, list):
            raise TypeError("lineage replay entries must be a list")
        prepared: dict[str, OptionTransition] = {}
        for raw_entry in raw_entries:
            entry = _string_mapping(raw_entry, "replay entry")
            if set(entry) != {"sha256", "transition"}:
                raise ValueError("lineage replay entry keys mismatch")
            digest = _string(entry["sha256"], "transition sha256")
            _validate_sha256(digest, "transition sha256")
            transition = _transition_from_state(_string_mapping(entry["transition"], "transition"))
            if transition_sha256(transition) != digest:
                raise ValueError("lineage replay transition hash mismatch")
            if digest in prepared:
                raise ValueError("lineage replay contains duplicate transitions")
            prepared[digest] = transition
        self._entries = prepared

    def merge_state_dict(self, state: Mapping[str, object]) -> int:
        inherited = DeduplicatedReplay()
        inherited.load_state_dict(state)
        return self.extend(inherited.transitions)

    def sha256(self) -> str:
        return state_sha256(self.state_dict())


class RegulatoryDNAHolder:
    """Holder declarativo; nunca registra ni modifica modulos fisicos."""

    def __init__(self, current: RegulatoryDNA) -> None:
        current.validate(SkillABI.reference())
        self.current = RegulatoryDNA.from_dict(current.to_dict())

    def state_dict(self) -> dict[str, object]:
        return {
            "schema": REGULATORY_HOLDER_SCHEMA,
            "regulatory_dna": self.current.to_dict(),
            "regulatory_dna_sha256": self.current.sha256(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        expected = {"schema", "regulatory_dna", "regulatory_dna_sha256"}
        if set(state) != expected or state["schema"] != REGULATORY_HOLDER_SCHEMA:
            raise ValueError("unsupported regulatory DNA holder state")
        payload = dict(_string_mapping(state["regulatory_dna"], "regulatory DNA"))
        prepared = RegulatoryDNA.from_dict(payload)
        prepared.validate(SkillABI.reference())
        expected_sha256 = _string(state["regulatory_dna_sha256"], "regulatory DNA sha256")
        _validate_sha256(expected_sha256, "regulatory DNA sha256")
        if prepared.sha256() != expected_sha256:
            raise ValueError("regulatory DNA holder hash mismatch")
        self.current = prepared

    def sha256(self) -> str:
        return self.current.sha256()


class LineageMigrationRequired(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class LineageBundle:
    source_life_index: int
    parent_payload_sha256: str | None
    structural_dna_sha256: str
    skill_abi_sha256: str
    genome_components: dict[GenomeComponent, dict[str, Tensor]]
    bandit_state: dict[str, Any] | None
    cql_state: dict[str, Any] | None
    replay_state: dict[str, object] | None
    regulatory_dna_state: dict[str, object] | None
    regulatory_dna_sha256: str | None
    ppo_state: dict[str, object] | None
    ppo_sha256: str | None
    payload_sha256: str
    schema: str = LINEAGE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != LINEAGE_SCHEMA or self.source_life_index < 0:
            raise ValueError("invalid lineage bundle header")
        _validate_sha256(self.structural_dna_sha256, "StructuralDNA sha256")
        _validate_sha256(self.skill_abi_sha256, "skill ABI sha256")
        _validate_sha256(self.payload_sha256, "lineage payload sha256")
        if self.parent_payload_sha256 is not None:
            _validate_sha256(self.parent_payload_sha256, "parent lineage sha256")
            if self.source_life_index == 0:
                raise ValueError("the first life cannot declare a parent lineage")
        if set(self.genome_components) != set(GenomeComponent):
            raise ValueError("lineage bundle must contain every genome component")
        if any(not component for component in self.genome_components.values()):
            raise ValueError("lineage genome components cannot be empty")
        if self.bandit_state is not None:
            _validate_controller_tensors(self.bandit_state)
        if self.cql_state is not None:
            _validate_controller_tensors(
                self.cql_state,
                allowed_infinite_paths=frozenset({"observation_min", "observation_max"}),
            )
        if self.replay_state is not None:
            replay = DeduplicatedReplay()
            replay.load_state_dict(self.replay_state)
        if (self.regulatory_dna_state is None) != (self.regulatory_dna_sha256 is None):
            raise ValueError("regulatory DNA state and hash must be present together")
        if self.regulatory_dna_state is not None:
            assert self.regulatory_dna_sha256 is not None
            _validate_sha256(self.regulatory_dna_sha256, "regulatory DNA sha256")
            regulatory_dna = RegulatoryDNA.from_dict(self.regulatory_dna_state)
            if regulatory_dna.abi_sha256 != self.skill_abi_sha256:
                raise ValueError("regulatory DNA ABI differs from lineage skill ABI")
            regulatory_dna.validate(SkillABI.reference())
            if regulatory_dna.sha256() != self.regulatory_dna_sha256:
                raise ValueError("regulatory DNA hash mismatch")
        if (self.ppo_state is None) != (self.ppo_sha256 is None):
            raise ValueError("PPO state and hash must be present together")
        if self.ppo_state is not None:
            assert self.ppo_sha256 is not None
            _validate_sha256(self.ppo_sha256, "PPO sha256")
            _validate_heritable_ppo_state(self.ppo_state)
            if state_sha256(self.ppo_state) != self.ppo_sha256:
                raise ValueError("PPO hash mismatch")
        self.validate_hash()

    @classmethod
    def create(
        cls,
        *,
        source_life_index: int,
        parent_payload_sha256: str | None,
        structural_dna_sha256: str,
        skill_abi_sha256: str,
        genome_components: Mapping[GenomeComponent, Mapping[str, Tensor]],
        bandit_state: Mapping[str, Any] | None,
        cql_state: Mapping[str, Any] | None,
        replay_state: Mapping[str, object] | None,
        regulatory_dna: RegulatoryDNA | None,
        ppo_state: Mapping[str, object] | None,
    ) -> LineageBundle:
        components = {
            name: {key: _finite_heritable_tensor(value) for key, value in sorted(tensors.items())}
            for name, tensors in genome_components.items()
        }
        bandit = _portable_clone(bandit_state) if bandit_state is not None else None
        cql = _portable_clone(cql_state) if cql_state is not None else None
        replay = _portable_clone(replay_state) if replay_state is not None else None
        regulatory_state = regulatory_dna.to_dict() if regulatory_dna is not None else None
        regulatory_sha256 = regulatory_dna.sha256() if regulatory_dna is not None else None
        ppo = _portable_clone(ppo_state) if ppo_state is not None else None
        if ppo is not None:
            _validate_heritable_ppo_state(cast(Mapping[str, object], ppo))
        ppo_sha256 = state_sha256(ppo) if ppo is not None else None
        payload = _lineage_payload(
            source_life_index,
            parent_payload_sha256,
            structural_dna_sha256,
            skill_abi_sha256,
            components,
            cast(dict[str, Any] | None, bandit),
            cast(dict[str, Any] | None, cql),
            cast(dict[str, object] | None, replay),
            regulatory_state,
            regulatory_sha256,
            cast(dict[str, object] | None, ppo),
            ppo_sha256,
        )
        return cls(
            source_life_index=source_life_index,
            parent_payload_sha256=parent_payload_sha256,
            structural_dna_sha256=structural_dna_sha256,
            skill_abi_sha256=skill_abi_sha256,
            genome_components=components,
            bandit_state=cast(dict[str, Any] | None, bandit),
            cql_state=cast(dict[str, Any] | None, cql),
            replay_state=cast(dict[str, object] | None, replay),
            regulatory_dna_state=regulatory_state,
            regulatory_dna_sha256=regulatory_sha256,
            ppo_state=cast(dict[str, object] | None, ppo),
            ppo_sha256=ppo_sha256,
            payload_sha256=state_sha256(payload),
        )

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> LineageBundle:
        if state.get("schema") in {LEGACY_LINEAGE_SCHEMA, LEGACY_LINEAGE_SCHEMA_V2}:
            legacy = state.get("schema")
            raise LineageMigrationRequired(
                f"{legacy} has no canonical PPO field; re-export the donor as lineage v3"
            )
        expected = {
            "schema",
            "source_life_index",
            "parent_payload_sha256",
            "structural_dna_sha256",
            "skill_abi_sha256",
            "genome_components",
            "bandit_state",
            "cql_state",
            "replay_state",
            "regulatory_dna_state",
            "regulatory_dna_sha256",
            "ppo_state",
            "ppo_sha256",
            "payload_sha256",
        }
        if set(state) != expected:
            raise ValueError("lineage bundle keys mismatch")
        raw_components = _string_mapping(state["genome_components"], "genome components")
        components: dict[GenomeComponent, dict[str, Tensor]] = {}
        for raw_name, raw_tensors in raw_components.items():
            component = GenomeComponent(raw_name)
            tensors = _string_mapping(raw_tensors, f"{raw_name} tensors")
            if not all(isinstance(value, Tensor) for value in tensors.values()):
                raise TypeError("genome component values must be tensors")
            components[component] = {
                key: _portable_tensor(cast(Tensor, value)) for key, value in tensors.items()
            }
        return cls.create(
            source_life_index=_int(state["source_life_index"], "source life index"),
            parent_payload_sha256=_optional_sha256(
                state["parent_payload_sha256"], "parent lineage sha256"
            ),
            structural_dna_sha256=_string(state["structural_dna_sha256"], "StructuralDNA sha256"),
            skill_abi_sha256=_string(state["skill_abi_sha256"], "skill ABI sha256"),
            genome_components=components,
            bandit_state=_optional_mapping(state["bandit_state"], "bandit state"),
            cql_state=_optional_mapping(state["cql_state"], "CQL state"),
            replay_state=cast(
                Mapping[str, object] | None,
                _optional_mapping(state["replay_state"], "replay state"),
            ),
            regulatory_dna=_optional_regulatory_dna(
                state["regulatory_dna_state"],
                state["regulatory_dna_sha256"],
            ),
            ppo_state=_optional_hashed_ppo_state(state["ppo_state"], state["ppo_sha256"]),
        )._assert_stored_hash(_string(state["payload_sha256"], "payload sha256"))

    def _assert_stored_hash(self, stored: str) -> LineageBundle:
        if self.payload_sha256 != stored:
            raise ValueError("lineage bundle payload hash mismatch")
        return self

    def validate_hash(self) -> None:
        expected = state_sha256(
            _lineage_payload(
                self.source_life_index,
                self.parent_payload_sha256,
                self.structural_dna_sha256,
                self.skill_abi_sha256,
                self.genome_components,
                self.bandit_state,
                self.cql_state,
                self.replay_state,
                self.regulatory_dna_state,
                self.regulatory_dna_sha256,
                self.ppo_state,
                self.ppo_sha256,
            )
        )
        if expected != self.payload_sha256:
            raise ValueError("lineage bundle payload hash mismatch")

    def state_dict(self) -> dict[str, object]:
        self.validate_hash()
        return {
            "schema": self.schema,
            "source_life_index": self.source_life_index,
            "parent_payload_sha256": self.parent_payload_sha256,
            "structural_dna_sha256": self.structural_dna_sha256,
            "skill_abi_sha256": self.skill_abi_sha256,
            "genome_components": {
                name.value: _portable_clone(tensors)
                for name, tensors in self.genome_components.items()
            },
            "bandit_state": _portable_clone(self.bandit_state),
            "cql_state": _portable_clone(self.cql_state),
            "replay_state": _portable_clone(self.replay_state),
            "regulatory_dna_state": _portable_clone(self.regulatory_dna_state),
            "regulatory_dna_sha256": self.regulatory_dna_sha256,
            "ppo_state": _portable_clone(self.ppo_state),
            "ppo_sha256": self.ppo_sha256,
            "payload_sha256": self.payload_sha256,
        }

    def component_sha256(self, component: GenomeComponent) -> str:
        return state_sha256(self.genome_components[component])


def export_lineage(
    genome: LearnedGenome,
    *,
    source_life_index: int,
    parent_payload_sha256: str | None = None,
    bandit: CausalContextualBandit | None = None,
    cql: DiscreteCQLController | None = None,
    replay: DeduplicatedReplay | None = None,
    regulatory_dna: RegulatoryDNA | RegulatoryDNAHolder | None = None,
    ppo: MaskedRecurrentPPO | None = None,
) -> LineageBundle:
    regulatory = (
        regulatory_dna.current
        if isinstance(regulatory_dna, RegulatoryDNAHolder)
        else regulatory_dna
    )
    return LineageBundle.create(
        source_life_index=source_life_index,
        parent_payload_sha256=parent_payload_sha256,
        structural_dna_sha256=genome.dna.sha256(),
        skill_abi_sha256=genome.dna.abi.sha256(),
        genome_components=export_genome_components(genome),
        bandit_state=bandit.state_dict() if bandit is not None else None,
        cql_state=cql.state_dict() if cql is not None else None,
        replay_state=replay.state_dict() if replay is not None else None,
        regulatory_dna=regulatory,
        ppo_state=ppo.heritable_state_dict() if ppo is not None else None,
    )


def export_genome_components(
    genome: LearnedGenome,
) -> dict[GenomeComponent, dict[str, Tensor]]:
    return _partition_genome_state(genome.heritable_state_dict())


@dataclass(slots=True)
class FreshLifeTargets:
    """Objetos de una vida nueva; ninguno se toma del bundle heredado."""

    genome: LearnedGenome
    phenotype: nn.Module
    optimizers: tuple[torch.optim.Optimizer, ...]
    episodic_memory: EpisodicMemoryState
    replay: DeduplicatedReplay
    bandit: CausalContextualBandit | None = None
    cql: DiscreteCQLController | None = None
    regulatory_dna: RegulatoryDNAHolder | None = None
    ppo: MaskedRecurrentPPO | None = None

    def __post_init__(self) -> None:
        if not self.optimizers:
            raise ValueError("a fresh life must register its optimizers")
        if len({id(optimizer) for optimizer in self.optimizers}) != len(self.optimizers):
            raise ValueError("fresh-life optimizers must be unique")
        if any(optimizer.state for optimizer in self.optimizers):
            raise ValueError("fresh-life optimizers cannot contain inherited slots")
        if bool(torch.count_nonzero(self.episodic_memory.values)):
            raise ValueError("episodic memory must start reset in every life")
        if len(self.replay) != 0:
            raise ValueError("the receiving replay must start empty")
        genome_parameters = {id(parameter) for parameter in self.genome.parameters()}
        phenotype_parameters = {id(parameter) for parameter in self.phenotype.parameters()}
        if genome_parameters & phenotype_parameters:
            raise ValueError("fresh phenotype parameters cannot alias the inherited genome")
        modules: list[nn.Module] = [self.genome, self.phenotype]
        if self.cql is not None:
            modules.append(self.cql)
        if any(
            parameter.grad is not None for module in modules for parameter in module.parameters()
        ):
            raise ValueError("fresh-life parameters cannot contain inherited gradients")
        if self.regulatory_dna is not None:
            self.regulatory_dna.current.validate(self.genome.dna.abi)
        if self.ppo is not None:
            self.ppo.assert_fresh_for_life()
            ppo_parameters = {id(parameter) for parameter in self.ppo.parameters()}
            if ppo_parameters & (genome_parameters | phenotype_parameters):
                raise ValueError("fresh PPO parameters cannot alias genome or phenotype")


@dataclass(frozen=True, slots=True)
class LineageImportReceipt:
    condition: str
    inherited_components: tuple[str, ...]
    bundle_sha256: str
    before_sha256: dict[str, str]
    after_sha256: dict[str, str]
    fresh_state_unchanged: bool
    replay_size: int
    receipt_sha256: str


class LineageImportError(RuntimeError):
    pass


def import_lineage(
    bundle: LineageBundle,
    targets: FreshLifeTargets,
    condition: LineageCondition | InheritancePolicy,
) -> LineageImportReceipt:
    """Importa componentes seleccionados y revierte cualquier mutacion parcial."""

    bundle.validate_hash()
    policy = (
        InheritancePolicy.for_condition(condition)
        if isinstance(condition, LineageCondition)
        else condition
    )
    condition_name = condition.value if isinstance(condition, LineageCondition) else "CUSTOM"
    if bundle.structural_dna_sha256 != targets.genome.dna.sha256():
        raise ValueError("lineage StructuralDNA mismatch")
    if bundle.skill_abi_sha256 != targets.genome.dna.abi.sha256():
        raise ValueError("lineage skill ABI mismatch")
    _require_controller_states(bundle, targets, policy)

    genome_before = _portable_clone(targets.genome.state_dict())
    bandit_before = (
        _portable_clone(targets.bandit.state_dict()) if targets.bandit is not None else None
    )
    cql_before = _portable_clone(targets.cql.state_dict()) if targets.cql is not None else None
    regulatory_before = (
        _portable_clone(targets.regulatory_dna.state_dict())
        if targets.regulatory_dna is not None
        else None
    )
    ppo_before = _portable_clone(targets.ppo.state_dict()) if targets.ppo is not None else None
    replay_before = targets.replay.state_dict()
    fresh_before = _fresh_snapshot(targets)
    before_hashes = _target_component_hashes(targets)

    prepared_genome = _prepare_genome_state(targets.genome, bundle, policy)
    prepared_replay: DeduplicatedReplay | None = None
    if policy.replay:
        prepared_replay = DeduplicatedReplay()
        assert bundle.replay_state is not None
        prepared_replay.load_state_dict(bundle.replay_state)

    try:
        if policy.genome_components:
            targets.genome.load_state_dict(prepared_genome, strict=True)
        if policy.bandit:
            assert targets.bandit is not None and bundle.bandit_state is not None
            targets.bandit.load_state_dict(_portable_clone(bundle.bandit_state))
        if policy.cql:
            assert targets.cql is not None and bundle.cql_state is not None
            targets.cql.load_state_dict(_portable_clone(bundle.cql_state), strict=True)
        if prepared_replay is not None:
            targets.replay.load_state_dict(prepared_replay.state_dict())
        if policy.regulatory_dna:
            assert (
                targets.regulatory_dna is not None
                and bundle.regulatory_dna_state is not None
                and bundle.regulatory_dna_sha256 is not None
            )
            targets.regulatory_dna.load_state_dict(
                {
                    "schema": REGULATORY_HOLDER_SCHEMA,
                    "regulatory_dna": _portable_clone(bundle.regulatory_dna_state),
                    "regulatory_dna_sha256": bundle.regulatory_dna_sha256,
                }
            )
        if policy.ppo:
            assert targets.ppo is not None and bundle.ppo_state is not None
            targets.ppo.load_heritable_state_dict(bundle.ppo_state)
        _assert_selected_exact(bundle, targets, policy)
        if _fresh_snapshot(targets).sha256 != fresh_before.sha256:
            raise LineageImportError("lineage import mutated fresh per-life state")
    except Exception:
        if policy.genome_components:
            targets.genome.load_state_dict(genome_before, strict=True)
        if targets.bandit is not None and bandit_before is not None:
            targets.bandit.load_state_dict(cast(Mapping[str, Any], bandit_before))
        if targets.cql is not None and cql_before is not None:
            targets.cql.load_state_dict(cast(Mapping[str, Any], cql_before), strict=True)
        if targets.regulatory_dna is not None and regulatory_before is not None:
            targets.regulatory_dna.load_state_dict(cast(Mapping[str, object], regulatory_before))
        if targets.ppo is not None and ppo_before is not None:
            targets.ppo.load_state_dict(cast(Mapping[str, object], ppo_before))
        targets.replay.load_state_dict(replay_before)
        _restore_fresh(targets, fresh_before)
        raise

    after_hashes = _target_component_hashes(targets)
    receipt_payload = {
        "condition": condition_name,
        "inherited_components": policy.selected_names,
        "bundle_sha256": bundle.payload_sha256,
        "before_sha256": before_hashes,
        "after_sha256": after_hashes,
        "fresh_state_unchanged": True,
        "replay_size": len(targets.replay),
    }
    return LineageImportReceipt(
        condition=condition_name,
        inherited_components=policy.selected_names,
        bundle_sha256=bundle.payload_sha256,
        before_sha256=before_hashes,
        after_sha256=after_hashes,
        fresh_state_unchanged=True,
        replay_size=len(targets.replay),
        receipt_sha256=state_sha256(receipt_payload),
    )


class FrozenLineageMutationError(RuntimeError):
    pass


class FrozenPolicyEvaluation:
    """Contexto de inferencia que restaura RNG y rechaza cualquier aprendizaje."""

    def __init__(self, targets: FreshLifeTargets) -> None:
        self.targets = targets
        self._snapshot: _RuntimeSnapshot | None = None
        self._inference: Any = None
        self._training: dict[int, bool] = {}
        self._requires_grad: dict[int, bool] = {}

    def __enter__(self) -> Self:
        if self._snapshot is not None:
            raise RuntimeError("frozen policy evaluation cannot be re-entered")
        self._snapshot = _runtime_snapshot(self.targets)
        roots = _runtime_modules(self.targets)
        modules = _all_modules(roots)
        self._training = {id(module): module.training for module in modules}
        parameters = _runtime_parameters(roots)
        self._requires_grad = {id(parameter): parameter.requires_grad for parameter in parameters}
        for module in roots:
            module.eval()
        for parameter in parameters:
            parameter.requires_grad_(False)
        self._inference = torch.inference_mode()
        self._inference.__enter__()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        del traceback
        if self._snapshot is None or self._inference is None:
            raise RuntimeError("frozen policy evaluation was not entered")
        self._inference.__exit__(exception_type, exception, None)
        mutated = _runtime_sha256(self.targets) != self._snapshot.sha256
        if mutated:
            _restore_runtime(self.targets, self._snapshot)
        else:
            restore_rng_state(self._snapshot.rng)
        roots = _runtime_modules(self.targets)
        for module in _all_modules(roots):
            module.training = self._training[id(module)]
        for parameter in _runtime_parameters(roots):
            parameter.requires_grad_(self._requires_grad[id(parameter)])
        self._snapshot = None
        self._inference = None
        if mutated and exception is None:
            raise FrozenLineageMutationError(
                "frozen policy evaluation attempted to mutate lineage state"
            )
        return False


@dataclass(frozen=True, slots=True)
class _FreshSnapshot:
    phenotype_state: dict[str, Any]
    optimizer_states: tuple[dict[str, Any], ...]
    memory_values: Tensor
    ppo_optimizer_state: dict[str, Any] | None
    ppo_recurrent_state: Tensor | None
    sha256: str


@dataclass(frozen=True, slots=True)
class _RuntimeSnapshot:
    genome_state: dict[str, Any]
    phenotype_state: dict[str, Any]
    optimizer_states: tuple[dict[str, Any], ...]
    memory_values: Tensor
    replay_state: dict[str, object]
    bandit_state: dict[str, Any] | None
    cql_state: dict[str, Any] | None
    regulatory_dna_state: dict[str, object] | None
    ppo_state: dict[str, object] | None
    ppo_recurrent_state: Tensor | None
    parameter_gradients: tuple[Tensor | None, ...]
    rng: RNGSnapshot
    sha256: str


def _fresh_snapshot(targets: FreshLifeTargets) -> _FreshSnapshot:
    phenotype = cast(dict[str, Any], _portable_clone(targets.phenotype.state_dict()))
    optimizers = tuple(
        cast(dict[str, Any], _portable_clone(optimizer.state_dict()))
        for optimizer in targets.optimizers
    )
    memory = _portable_tensor(targets.episodic_memory.values)
    ppo_optimizer = (
        cast(dict[str, Any], _portable_clone(targets.ppo.optimizer.state_dict()))
        if targets.ppo is not None
        else None
    )
    ppo_recurrent = (
        None
        if targets.ppo is None or targets.ppo.recurrent_state is None
        else _portable_tensor(targets.ppo.recurrent_state)
    )
    payload = {
        "phenotype": phenotype,
        "optimizers": optimizers,
        "memory": memory,
        "ppo_optimizer": ppo_optimizer,
        "ppo_recurrent": ppo_recurrent,
    }
    return _FreshSnapshot(
        phenotype,
        optimizers,
        memory,
        ppo_optimizer,
        ppo_recurrent,
        state_sha256(payload),
    )


def _restore_fresh(targets: FreshLifeTargets, snapshot: _FreshSnapshot) -> None:
    targets.phenotype.load_state_dict(_portable_clone(snapshot.phenotype_state), strict=True)
    for optimizer, state in zip(targets.optimizers, snapshot.optimizer_states, strict=True):
        optimizer.load_state_dict(_portable_clone(state))
    with torch.no_grad():
        targets.episodic_memory.values.copy_(
            snapshot.memory_values.to(targets.episodic_memory.values)
        )
    if targets.ppo is not None and snapshot.ppo_optimizer_state is not None:
        targets.ppo.optimizer.load_state_dict(
            cast(dict[str, Any], _portable_clone(snapshot.ppo_optimizer_state))
        )
        targets.ppo.restore_recurrent_state(snapshot.ppo_recurrent_state)


def _runtime_snapshot(targets: FreshLifeTargets) -> _RuntimeSnapshot:
    genome = cast(dict[str, Any], _portable_clone(targets.genome.state_dict()))
    fresh = _fresh_snapshot(targets)
    replay = targets.replay.state_dict()
    bandit = (
        cast(dict[str, Any], _portable_clone(targets.bandit.state_dict()))
        if targets.bandit is not None
        else None
    )
    cql = (
        cast(dict[str, Any], _portable_clone(targets.cql.state_dict()))
        if targets.cql is not None
        else None
    )
    regulatory = targets.regulatory_dna.state_dict() if targets.regulatory_dna is not None else None
    ppo = (
        cast(dict[str, object], _portable_clone(targets.ppo.state_dict()))
        if targets.ppo is not None
        else None
    )
    ppo_recurrent = (
        None
        if targets.ppo is None or targets.ppo.recurrent_state is None
        else _portable_tensor(targets.ppo.recurrent_state)
    )
    gradients = _parameter_gradients(targets)
    rng = capture_rng_state()
    digest = _runtime_sha256(targets)
    return _RuntimeSnapshot(
        genome,
        fresh.phenotype_state,
        fresh.optimizer_states,
        fresh.memory_values,
        replay,
        bandit,
        cql,
        regulatory,
        ppo,
        ppo_recurrent,
        gradients,
        rng,
        digest,
    )


def _runtime_sha256(targets: FreshLifeTargets) -> str:
    return state_sha256(
        {
            "genome": targets.genome.state_dict(),
            "phenotype": targets.phenotype.state_dict(),
            "optimizers": tuple(optimizer.state_dict() for optimizer in targets.optimizers),
            "memory": targets.episodic_memory.values,
            "replay": targets.replay.state_dict(),
            "bandit": targets.bandit.state_dict() if targets.bandit is not None else None,
            "cql": targets.cql.state_dict() if targets.cql is not None else None,
            "regulatory_dna": (
                targets.regulatory_dna.state_dict() if targets.regulatory_dna is not None else None
            ),
            "ppo": targets.ppo.state_dict() if targets.ppo is not None else None,
            "ppo_recurrent": (targets.ppo.recurrent_state if targets.ppo is not None else None),
            "parameter_gradients": _parameter_gradients(targets),
        }
    )


def _restore_runtime(targets: FreshLifeTargets, snapshot: _RuntimeSnapshot) -> None:
    targets.genome.load_state_dict(_portable_clone(snapshot.genome_state), strict=True)
    fresh = _FreshSnapshot(
        snapshot.phenotype_state,
        snapshot.optimizer_states,
        snapshot.memory_values,
        None,
        None,
        "",
    )
    _restore_fresh(targets, fresh)
    targets.replay.load_state_dict(snapshot.replay_state)
    if targets.bandit is not None and snapshot.bandit_state is not None:
        targets.bandit.load_state_dict(snapshot.bandit_state)
    if targets.cql is not None and snapshot.cql_state is not None:
        targets.cql.load_state_dict(snapshot.cql_state, strict=True)
    if targets.regulatory_dna is not None and snapshot.regulatory_dna_state is not None:
        targets.regulatory_dna.load_state_dict(snapshot.regulatory_dna_state)
    if targets.ppo is not None and snapshot.ppo_state is not None:
        targets.ppo.load_state_dict(snapshot.ppo_state)
        targets.ppo.restore_recurrent_state(snapshot.ppo_recurrent_state)
    parameters = _runtime_parameters(_runtime_modules(targets))
    if len(parameters) != len(snapshot.parameter_gradients):
        raise RuntimeError("runtime parameter registry changed during frozen evaluation")
    for parameter, gradient in zip(parameters, snapshot.parameter_gradients, strict=True):
        parameter.grad = None if gradient is None else gradient.to(parameter).clone()
    restore_rng_state(snapshot.rng)


def _runtime_modules(targets: FreshLifeTargets) -> tuple[nn.Module, ...]:
    modules: list[nn.Module] = [targets.genome, targets.phenotype]
    if targets.cql is not None:
        modules.append(targets.cql)
    if targets.ppo is not None:
        modules.append(targets.ppo.model)
    return tuple(modules)


def _runtime_parameters(modules: Sequence[nn.Module]) -> tuple[nn.Parameter, ...]:
    seen: set[int] = set()
    parameters: list[nn.Parameter] = []
    for module in modules:
        for parameter in module.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                parameters.append(parameter)
    return tuple(parameters)


def _all_modules(roots: Sequence[nn.Module]) -> tuple[nn.Module, ...]:
    seen: set[int] = set()
    modules: list[nn.Module] = []
    for root in roots:
        for module in root.modules():
            if id(module) not in seen:
                seen.add(id(module))
                modules.append(module)
    return tuple(modules)


def _parameter_gradients(targets: FreshLifeTargets) -> tuple[Tensor | None, ...]:
    return tuple(
        None if parameter.grad is None else _portable_tensor(parameter.grad)
        for parameter in _runtime_parameters(_runtime_modules(targets))
    )


def _require_controller_states(
    bundle: LineageBundle,
    targets: FreshLifeTargets,
    policy: InheritancePolicy,
) -> None:
    for selected, source, destination, name in (
        (policy.bandit, bundle.bandit_state, targets.bandit, "bandit"),
        (policy.cql, bundle.cql_state, targets.cql, "CQL"),
        (policy.replay, bundle.replay_state, targets.replay, "replay"),
    ):
        if selected and (source is None or destination is None):
            raise ValueError(f"selected lineage {name} state is unavailable")
    if policy.bandit:
        assert bundle.bandit_state is not None and targets.bandit is not None
        probe = copy.deepcopy(targets.bandit)
        probe.load_state_dict(_portable_clone(bundle.bandit_state))
    if policy.cql:
        assert bundle.cql_state is not None and targets.cql is not None
        probe_cql = copy.deepcopy(targets.cql)
        probe_cql.load_state_dict(_portable_clone(bundle.cql_state), strict=True)
    if policy.replay:
        assert bundle.replay_state is not None
        probe_replay = DeduplicatedReplay()
        probe_replay.load_state_dict(bundle.replay_state)
    if policy.regulatory_dna:
        if (
            bundle.regulatory_dna_state is None
            or bundle.regulatory_dna_sha256 is None
            or targets.regulatory_dna is None
        ):
            raise ValueError("selected lineage regulatory DNA state is unavailable")
        prepared_dna = RegulatoryDNA.from_dict(bundle.regulatory_dna_state)
        prepared_dna.validate(targets.genome.dna.abi)
        if prepared_dna.sha256() != bundle.regulatory_dna_sha256:
            raise ValueError("selected lineage regulatory DNA hash mismatch")
    if policy.ppo:
        if bundle.ppo_state is None or bundle.ppo_sha256 is None or targets.ppo is None:
            raise ValueError("selected lineage PPO state is unavailable")
        probe_ppo = copy.deepcopy(targets.ppo)
        probe_ppo.load_heritable_state_dict(bundle.ppo_state)
        if probe_ppo.heritable_sha256() != bundle.ppo_sha256:
            raise ValueError("selected lineage PPO hash mismatch")


def _prepare_genome_state(
    genome: LearnedGenome,
    bundle: LineageBundle,
    policy: InheritancePolicy,
) -> dict[str, Tensor]:
    current = genome.heritable_state_dict()
    target_components = _partition_genome_state(current)
    prepared = {name: tensor.detach().clone() for name, tensor in current.items()}
    for component in policy.genome_components:
        source = bundle.genome_components[component]
        target = target_components[component]
        if set(source) != set(target):
            raise ValueError(f"lineage {component.value} tensor registry mismatch")
        for name, source_tensor in source.items():
            target_tensor = target[name]
            if (
                source_tensor.shape != target_tensor.shape
                or source_tensor.dtype != target_tensor.dtype
            ):
                raise ValueError(f"lineage tensor shape/dtype mismatch: {name}")
            prepared[name] = source_tensor.to(target_tensor.device).detach().clone()
    return prepared


def _partition_genome_state(
    state: Mapping[str, Tensor],
) -> dict[GenomeComponent, dict[str, Tensor]]:
    components: dict[GenomeComponent, dict[str, Tensor]] = {
        component: {} for component in GenomeComponent
    }
    for name, tensor in state.items():
        if name.startswith("library."):
            component = GenomeComponent.SKILL_WEIGHTS
        elif name == "prototypes":
            component = GenomeComponent.PROTOTYPES
        elif name == "genes" or name.startswith("gene_affine."):
            component = GenomeComponent.GENES
        elif name == "regulation":
            component = GenomeComponent.REGULATION
        else:
            raise ValueError(f"unregistered heritable genome tensor: {name}")
        components[component][name] = _finite_heritable_tensor(tensor)
    if any(not tensors for tensors in components.values()):
        raise ValueError("genome component registry is incomplete")
    return components


def _assert_selected_exact(
    bundle: LineageBundle,
    targets: FreshLifeTargets,
    policy: InheritancePolicy,
) -> None:
    observed = _target_component_hashes(targets)
    for component in policy.genome_components:
        if observed[component.value] != bundle.component_sha256(component):
            raise LineageImportError(f"{component.value} import was not exact")
    if policy.bandit:
        assert bundle.bandit_state is not None
        if observed["BANDIT"] != state_sha256(bundle.bandit_state):
            raise LineageImportError("bandit import was not exact")
    if policy.cql:
        assert bundle.cql_state is not None
        if observed["CQL"] != state_sha256(bundle.cql_state):
            raise LineageImportError("CQL import was not exact")
    if policy.replay:
        assert bundle.replay_state is not None
        if observed["REPLAY"] != state_sha256(bundle.replay_state):
            raise LineageImportError("replay import was not exact")
    if policy.regulatory_dna:
        assert bundle.regulatory_dna_sha256 is not None
        if observed["REGULATORY_DNA"] != bundle.regulatory_dna_sha256:
            raise LineageImportError("regulatory DNA import was not exact")
    if policy.ppo:
        assert bundle.ppo_sha256 is not None
        if observed["PPO"] != bundle.ppo_sha256:
            raise LineageImportError("PPO import was not exact")


def _target_component_hashes(targets: FreshLifeTargets) -> dict[str, str]:
    components = export_genome_components(targets.genome)
    hashes = {component.value: state_sha256(tensors) for component, tensors in components.items()}
    hashes["BANDIT"] = (
        state_sha256(targets.bandit.state_dict()) if targets.bandit is not None else "ABSENT"
    )
    hashes["CQL"] = state_sha256(targets.cql.state_dict()) if targets.cql is not None else "ABSENT"
    hashes["REPLAY"] = targets.replay.sha256()
    hashes["REGULATORY_DNA"] = (
        targets.regulatory_dna.sha256() if targets.regulatory_dna is not None else "ABSENT"
    )
    hashes["PPO"] = targets.ppo.heritable_sha256() if targets.ppo is not None else "ABSENT"
    return hashes


def _lineage_payload(
    source_life_index: int,
    parent_payload_sha256: str | None,
    structural_dna_sha256: str,
    skill_abi_sha256: str,
    genome_components: Mapping[GenomeComponent, Mapping[str, Tensor]],
    bandit_state: Mapping[str, Any] | None,
    cql_state: Mapping[str, Any] | None,
    replay_state: Mapping[str, object] | None,
    regulatory_dna_state: Mapping[str, object] | None,
    regulatory_dna_sha256: str | None,
    ppo_state: Mapping[str, object] | None,
    ppo_sha256: str | None,
) -> dict[str, object]:
    return {
        "schema": LINEAGE_SCHEMA,
        "source_life_index": source_life_index,
        "parent_payload_sha256": parent_payload_sha256,
        "structural_dna_sha256": structural_dna_sha256,
        "skill_abi_sha256": skill_abi_sha256,
        "genome_components": {
            component.value: tensors for component, tensors in genome_components.items()
        },
        "bandit_state": bandit_state,
        "cql_state": cql_state,
        "replay_state": replay_state,
        "regulatory_dna_state": regulatory_dna_state,
        "regulatory_dna_sha256": regulatory_dna_sha256,
        "ppo_state": ppo_state,
        "ppo_sha256": ppo_sha256,
    }


def _transition_to_state(transition: OptionTransition) -> dict[str, object]:
    return {
        "observation": _observation_to_state(transition.observation),
        "action": transition.action.value,
        "reward": transition.reward,
        "next_observation": _observation_to_state(transition.next_observation),
        "terminal": transition.terminal,
        "duration": transition.duration,
        "behavior_propensity": transition.behavior_propensity,
        "legal_actions": _portable_tensor(transition.legal_actions),
        "next_legal_actions": _portable_tensor(transition.next_legal_actions),
        "reward_audit_sha256": transition.reward_audit_sha256,
        "constraint_audit_sha256": transition.constraint_audit_sha256,
        "constraints_feasible": transition.constraints_feasible,
    }


def _transition_from_state(state: Mapping[str, object]) -> OptionTransition:
    expected = {
        "observation",
        "action",
        "reward",
        "next_observation",
        "terminal",
        "duration",
        "behavior_propensity",
        "legal_actions",
        "next_legal_actions",
        "reward_audit_sha256",
        "constraint_audit_sha256",
        "constraints_feasible",
    }
    if set(state) != expected:
        raise ValueError("lineage transition keys mismatch")
    legal = state["legal_actions"]
    next_legal = state["next_legal_actions"]
    if not isinstance(legal, Tensor) or not isinstance(next_legal, Tensor):
        raise TypeError("lineage transition legal masks must be tensors")
    return OptionTransition(
        observation=_observation_from_state(_string_mapping(state["observation"], "observation")),
        action=OptionKind(_string(state["action"], "action")),
        reward=_float(state["reward"], "reward"),
        next_observation=_observation_from_state(
            _string_mapping(state["next_observation"], "next observation")
        ),
        terminal=_bool(state["terminal"], "terminal"),
        duration=_int(state["duration"], "duration"),
        behavior_propensity=_float(state["behavior_propensity"], "behavior propensity"),
        legal_actions=_portable_tensor(legal),
        next_legal_actions=_portable_tensor(next_legal),
        reward_audit_sha256=_string(state["reward_audit_sha256"], "reward audit sha256"),
        constraint_audit_sha256=_string(
            state["constraint_audit_sha256"], "constraint audit sha256"
        ),
        constraints_feasible=_bool(state["constraints_feasible"], "constraints feasible"),
    )


def _observation_to_state(observation: DetachedObservation) -> dict[str, object]:
    return {
        "vector": _portable_tensor(observation.vector),
        "feature_names": list(observation.feature_names),
        "schema_sha256": observation.schema_sha256,
    }


def _observation_from_state(state: Mapping[str, object]) -> DetachedObservation:
    if set(state) != {"vector", "feature_names", "schema_sha256"}:
        raise ValueError("lineage observation keys mismatch")
    vector = state["vector"]
    names = state["feature_names"]
    if not isinstance(vector, Tensor):
        raise TypeError("lineage observation vector must be a tensor")
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise TypeError("lineage observation feature names must be strings")
    return DetachedObservation(
        vector=_portable_tensor(vector),
        feature_names=tuple(cast(list[str], names)),
        schema_sha256=_string(state["schema_sha256"], "observation schema sha256"),
    )


def _portable_tensor(tensor: Tensor) -> Tensor:
    return tensor.detach().cpu().contiguous().clone()


def _finite_heritable_tensor(tensor: Tensor) -> Tensor:
    value = _portable_tensor(tensor)
    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
        raise ValueError("heritable genome tensors must be finite")
    return value


def _portable_clone(value: Any) -> Any:
    if isinstance(value, Tensor):
        return _portable_tensor(value)
    if isinstance(value, Mapping):
        return {key: _portable_clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_portable_clone(item) for item in value)
    if isinstance(value, list):
        return [_portable_clone(item) for item in value]
    return deep_clone_state(value)


def _validate_controller_tensors(
    state: Mapping[str, Any],
    *,
    allowed_infinite_paths: frozenset[str] = frozenset(),
) -> None:
    def visit(value: Any, path: str) -> None:
        if isinstance(value, Tensor) and value.is_floating_point():
            if bool(torch.isnan(value).any()):
                raise ValueError(f"controller tensor contains NaN: {path}")
            if path not in allowed_infinite_paths and not bool(torch.isfinite(value).all()):
                raise ValueError(f"controller tensor must be finite: {path}")
        elif isinstance(value, Mapping):
            for key, item in value.items():
                child = str(key) if not path else f"{path}.{key}"
                visit(item, child)
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                child = str(index) if not path else f"{path}.{index}"
                visit(item, child)

    visit(state, "")


def _validate_sha256(value: str, name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be lowercase SHA-256")


def _string_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be a string-keyed mapping")
    return cast(Mapping[str, object], value)


def _optional_mapping(value: object, name: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    return cast(Mapping[str, Any], _string_mapping(value, name))


def _optional_sha256(value: object, name: str) -> str | None:
    if value is None:
        return None
    digest = _string(value, name)
    _validate_sha256(digest, name)
    return digest


def _optional_regulatory_dna(
    state: object,
    stored_sha256: object,
) -> RegulatoryDNA | None:
    if state is None and stored_sha256 is None:
        return None
    if state is None or stored_sha256 is None:
        raise ValueError("regulatory DNA state and hash must be present together")
    payload = dict(_string_mapping(state, "regulatory DNA"))
    regulatory_dna = RegulatoryDNA.from_dict(payload)
    digest = _string(stored_sha256, "regulatory DNA sha256")
    _validate_sha256(digest, "regulatory DNA sha256")
    if regulatory_dna.sha256() != digest:
        raise ValueError("regulatory DNA hash mismatch")
    return regulatory_dna


def _optional_hashed_ppo_state(
    state: object,
    stored_sha256: object,
) -> Mapping[str, object] | None:
    if state is None and stored_sha256 is None:
        return None
    if state is None or stored_sha256 is None:
        raise ValueError("PPO state and hash must be present together")
    payload = _string_mapping(state, "PPO state")
    _validate_heritable_ppo_state(payload)
    digest = _string(stored_sha256, "PPO sha256")
    _validate_sha256(digest, "PPO sha256")
    if state_sha256(payload) != digest:
        raise ValueError("PPO hash mismatch")
    return payload


def _validate_heritable_ppo_state(state: Mapping[str, object]) -> None:
    expected = {
        "schema",
        "architecture",
        "hyperparameters",
        "model",
        "lagrangian",
        "observation_schema_sha256",
        "observation_support",
        "observation_min",
        "observation_max",
        "update_count",
    }
    if set(state) != expected or state["schema"] != PPO_HERITABLE_SCHEMA:
        raise ValueError("unsupported heritable PPO state")
    _string_mapping(state["architecture"], "PPO architecture")
    _string_mapping(state["hyperparameters"], "PPO hyperparameters")
    _string_mapping(state["model"], "PPO model")
    _string_mapping(state["lagrangian"], "PPO Lagrangian")
    support = _int(state["observation_support"], "PPO observation support")
    update_count = _int(state["update_count"], "PPO update count")
    if support < 0 or update_count < 0:
        raise ValueError("PPO counters cannot be negative")
    observation_min = state["observation_min"]
    observation_max = state["observation_max"]
    if not isinstance(observation_min, Tensor) or not isinstance(observation_max, Tensor):
        raise TypeError("PPO support envelope must contain tensors")
    if observation_min.shape != observation_max.shape or observation_min.ndim != 1:
        raise ValueError("PPO support envelope shape mismatch")
    schema = state["observation_schema_sha256"]
    if support == 0:
        if (
            schema is not None
            or not bool(torch.isposinf(observation_min).all())
            or not bool(torch.isneginf(observation_max).all())
        ):
            raise ValueError("empty PPO support must use canonical sentinels")
    else:
        digest = _string(schema, "PPO observation schema")
        _validate_sha256(digest, "PPO observation schema")
        if not bool(torch.isfinite(observation_min).all()) or not bool(
            torch.isfinite(observation_max).all()
        ):
            raise ValueError("populated PPO support envelope must be finite")
        if bool((observation_min > observation_max).any()):
            raise ValueError("PPO support envelope is inverted")
    _validate_controller_tensors(
        state,
        allowed_infinite_paths=frozenset({"observation_min", "observation_max"}),
    )


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _int(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    return value


def _float(value: object, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be numeric")
    return float(value)


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value
