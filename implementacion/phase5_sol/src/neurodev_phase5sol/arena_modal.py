"""Track mecanistico geometry-aware con pares causales contrabalanceados.

Los splits separan plantillas causales completas, no ejemplos aleatorios. Cada
par positivo/negativo conserva exactamente los marginales por canal o feature;
la etiqueta depende de una relacion espacial, temporal o de binding. Este track
es de descubrimiento y validacion interna: no crea un test confirmatorio.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import torch
from torch import Tensor
from torch.utils.data import Dataset

from neurodev_phase5sol.arena import ArenaCorruptionError, ArenaSplit
from neurodev_phase5sol.model import InterfaceSpec
from neurodev_phase5sol.primitives import PrimitiveLayout, PrimitiveSource

DEFAULT_MODAL_GENERATION_SEED: Final = 5_901_337
DEFAULT_PAIRS_PER_TEMPLATE: Final = 16

_GRID_CHANNELS: Final = 2
_GRID_HEIGHT: Final = 12
_GRID_WIDTH: Final = 12
_TEMPORAL_CHANNELS: Final = 3
_TEMPORAL_LENGTH: Final = 32
_BINDING_TOKENS: Final = 16
_BINDING_FEATURES: Final = 6
_SAMPLE_KEYS: Final = frozenset({"inputs", "target"})


class ModalArenaCorruptionError(ArenaCorruptionError):
    """Divergencia entre una muestra modal y su blueprint ground-truth."""


class ModalFamily(StrEnum):
    GRID_RELATION = "grid_relation"
    TEMPORAL_ORDER = "temporal_order"
    DISTANT_BINDING = "distant_binding"


GRID_RELATION_INTERFACE: Final = InterfaceSpec(
    key="sol_grid_relation",
    input_features=_GRID_CHANNELS * _GRID_HEIGHT * _GRID_WIDTH,
    outputs=2,
    source_type=PrimitiveSource.VISION,
    layout=PrimitiveLayout.GRID,
    channels=_GRID_CHANNELS,
    height=_GRID_HEIGHT,
    width=_GRID_WIDTH,
)
TEMPORAL_ORDER_INTERFACE: Final = InterfaceSpec(
    key="sol_temporal_order",
    input_features=_TEMPORAL_CHANNELS * _TEMPORAL_LENGTH,
    outputs=2,
    source_type=PrimitiveSource.TEMPORAL,
    layout=PrimitiveLayout.SEQUENCE,
    channels=_TEMPORAL_CHANNELS,
    length=_TEMPORAL_LENGTH,
)
DISTANT_BINDING_INTERFACE: Final = InterfaceSpec(
    key="sol_distant_binding",
    input_features=_BINDING_TOKENS * _BINDING_FEATURES,
    outputs=2,
    source_type=PrimitiveSource.LANGUAGE,
    layout=PrimitiveLayout.SET,
    channels=_BINDING_FEATURES,
)

_INTERFACES: Final = {
    ModalFamily.GRID_RELATION: GRID_RELATION_INTERFACE,
    ModalFamily.TEMPORAL_ORDER: TEMPORAL_ORDER_INTERFACE,
    ModalFamily.DISTANT_BINDING: DISTANT_BINDING_INTERFACE,
}
_LOGICAL_SHAPES: Final = {
    ModalFamily.GRID_RELATION: (_GRID_CHANNELS, _GRID_HEIGHT, _GRID_WIDTH),
    ModalFamily.TEMPORAL_ORDER: (_TEMPORAL_LENGTH, _TEMPORAL_CHANNELS),
    ModalFamily.DISTANT_BINDING: (_BINDING_TOKENS, _BINDING_FEATURES),
}
_FLATTEN_ORDERS: Final = {
    ModalFamily.GRID_RELATION: "channels_height_width_c_order",
    ModalFamily.TEMPORAL_ORDER: "time_channels_c_order",
    ModalFamily.DISTANT_BINDING: "tokens_features_c_order",
}


@dataclass(frozen=True, slots=True)
class ModalTemplateSpec:
    """Plantilla causal completa usada como unidad indivisible de split."""

    name: str
    family: ModalFamily
    split: ArenaSplit
    composition: tuple[str, ...]
    rule: str
    reasoning_depth: int
    distractors: int

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError("modal template names must be identifiers")
        if len(self.composition) < 3 or not all(self.composition):
            raise ValueError("modal compositions require at least three named atoms")
        if not self.rule:
            raise ValueError("modal templates require an explicit causal rule")
        if self.reasoning_depth < 2:
            raise ValueError("modal reasoning depth must be at least two")
        if self.distractors != self.reasoning_depth - 2:
            raise ValueError("difficulty must grow one step per incompatible distractor")

    @property
    def interface_spec(self) -> InterfaceSpec:
        return _INTERFACES[self.family]

    @property
    def logical_shape(self) -> tuple[int, ...]:
        return _LOGICAL_SHAPES[self.family]

    @property
    def canonical_template(self) -> str:
        return _canonical_json(
            {
                "schema": "phase5-sol-modal-causal-template-v1",
                "family": self.family.value,
                "composition": self.composition,
                "rule": self.rule,
                "reasoning_depth": self.reasoning_depth,
                "distractors": self.distractors,
                "interface_geometry": _interface_geometry_payload(self.interface_spec),
                "logical_shape": self.logical_shape,
                "flatten_order": _FLATTEN_ORDERS[self.family],
            }
        )

    @property
    def template_hash(self) -> str:
        """Hash causal sin nombre ni split para detectar cualquier fuga de plantilla."""

        return _sha256_text(self.canonical_template)

    @property
    def template_spec_hash(self) -> str:
        return _sha256_text(
            _canonical_json(
                {
                    "schema": "phase5-sol-modal-template-spec-v1",
                    "name": self.name,
                    "split": self.split.value,
                    "template_hash": self.template_hash,
                }
            )
        )

    @property
    def component_atoms(self) -> frozenset[str]:
        return frozenset(self.composition)

    def blueprint(self) -> ModalBlueprint:
        return ModalBlueprint(
            name=self.name,
            family=self.family,
            split=self.split,
            composition=self.composition,
            rule=self.rule,
            reasoning_depth=self.reasoning_depth,
            distractors=self.distractors,
            interface_spec=self.interface_spec,
            logical_shape=self.logical_shape,
            flatten_order=_FLATTEN_ORDERS[self.family],
            canonical_template=self.canonical_template,
            template_hash=self.template_hash,
            template_spec_hash=self.template_spec_hash,
        )


@dataclass(frozen=True, slots=True)
class ModalBlueprint:
    """Ground truth de una plantilla; nunca se concatena a ``inputs``."""

    name: str
    family: ModalFamily
    split: ArenaSplit
    composition: tuple[str, ...]
    rule: str
    reasoning_depth: int
    distractors: int
    interface_spec: InterfaceSpec
    logical_shape: tuple[int, ...]
    flatten_order: str
    canonical_template: str
    template_hash: str
    template_spec_hash: str
    confirmatory_test: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "family": self.family.value,
            "split": self.split.value,
            "composition": self.composition,
            "rule": self.rule,
            "reasoning_depth": self.reasoning_depth,
            "distractors": self.distractors,
            "interface_spec": _interface_payload(self.interface_spec),
            "logical_shape": self.logical_shape,
            "flatten_order": self.flatten_order,
            "canonical_template": self.canonical_template,
            "template_hash": self.template_hash,
            "template_spec_hash": self.template_spec_hash,
            "confirmatory_test": self.confirmatory_test,
        }


@dataclass(frozen=True, slots=True)
class ModalSampleMetadata:
    split: ArenaSplit
    family: ModalFamily
    position: int
    pair_id: str
    pair_member: int
    dataset_spec_hash: str
    template_hash: str
    template_spec_hash: str
    sample_hash: str
    marginal_hash: str
    target: int
    causal_facts: tuple[tuple[str, str], ...]
    blueprint: ModalBlueprint

    def to_dict(self) -> dict[str, object]:
        return {
            "split": self.split.value,
            "family": self.family.value,
            "position": self.position,
            "pair_id": self.pair_id,
            "pair_member": self.pair_member,
            "dataset_spec_hash": self.dataset_spec_hash,
            "template_hash": self.template_hash,
            "template_spec_hash": self.template_spec_hash,
            "sample_hash": self.sample_hash,
            "marginal_hash": self.marginal_hash,
            "target": self.target,
            "causal_facts": self.causal_facts,
            "blueprint": self.blueprint.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ModalScheduleStage:
    index: int
    label: str
    family: ModalFamily
    split: ArenaSplit
    dataset_spec_hash: str
    interface_spec_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "label": self.label,
            "family": self.family.value,
            "split": self.split.value,
            "dataset_spec_hash": self.dataset_spec_hash,
            "interface_spec_hash": self.interface_spec_hash,
        }


@dataclass(frozen=True, slots=True)
class ModalInterferenceSchedule:
    """Curriculum A→B→C→A; el retorno A reutiliza el dataset exacto."""

    stages: tuple[ModalScheduleStage, ...]
    confirmatory_test: bool = False

    def __post_init__(self) -> None:
        expected = (
            ModalFamily.GRID_RELATION,
            ModalFamily.TEMPORAL_ORDER,
            ModalFamily.DISTANT_BINDING,
            ModalFamily.GRID_RELATION,
        )
        if tuple(stage.family for stage in self.stages) != expected:
            raise ValueError("modal interference schedule must be A->B->C->A")
        if self.stages[0].dataset_spec_hash != self.stages[-1].dataset_spec_hash:
            raise ValueError("the A return stage must revisit the exact initial dataset")

    @property
    def family_order(self) -> tuple[ModalFamily, ...]:
        return tuple(stage.family for stage in self.stages)

    @property
    def exact_a_revisit(self) -> bool:
        first, last = self.stages[0], self.stages[-1]
        return (
            first.family is last.family
            and first.split is last.split
            and first.dataset_spec_hash == last.dataset_spec_hash
            and first.interface_spec_hash == last.interface_spec_hash
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-modal-interference-schedule-v1",
            "stages": [stage.to_dict() for stage in self.stages],
            "family_order": [family.value for family in self.family_order],
            "exact_a_revisit": self.exact_a_revisit,
            "confirmatory_test": self.confirmatory_test,
        }


@dataclass(frozen=True, slots=True)
class ModalArenaAudit:
    arena_spec_hash: str
    split_template_hashes: dict[str, dict[str, tuple[str, ...]]]
    pairwise_template_overlap: dict[str, dict[str, tuple[str, ...]]]
    depth_ranges: dict[str, dict[str, tuple[int, int]]]
    class_counts: dict[str, dict[str, dict[int, int]]]
    template_counts: dict[str, dict[str, int]]
    pair_counts: dict[str, dict[str, int]]
    zero_template_overlap: bool
    held_out_depth_strictly_deeper: bool
    held_out_composition_within_discovery_depth: bool
    held_out_atoms_seen_in_discovery: bool
    all_counterbalanced_pairs_valid: bool
    all_samples_valid: bool
    schedule_exact_a_revisit: bool
    confirmatory_test_created: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-modal-arena-audit-v1",
            "arena_spec_hash": self.arena_spec_hash,
            "split_template_hashes": self.split_template_hashes,
            "pairwise_template_overlap": self.pairwise_template_overlap,
            "depth_ranges": self.depth_ranges,
            "class_counts": self.class_counts,
            "template_counts": self.template_counts,
            "pair_counts": self.pair_counts,
            "zero_template_overlap": self.zero_template_overlap,
            "held_out_depth_strictly_deeper": self.held_out_depth_strictly_deeper,
            "held_out_composition_within_discovery_depth": (
                self.held_out_composition_within_discovery_depth
            ),
            "held_out_atoms_seen_in_discovery": self.held_out_atoms_seen_in_discovery,
            "all_counterbalanced_pairs_valid": self.all_counterbalanced_pairs_valid,
            "all_samples_valid": self.all_samples_valid,
            "schedule_exact_a_revisit": self.schedule_exact_a_revisit,
            "confirmatory_test_created": self.confirmatory_test_created,
        }


@dataclass(frozen=True, slots=True)
class _GeneratedMember:
    inputs: Tensor
    target: int
    causal_facts: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _ModalRecord:
    sample: dict[str, Tensor]
    metadata: ModalSampleMetadata


class ModalArenaDataset(Dataset[dict[str, Tensor]]):
    """Dataset modal procedural, plano y directamente utilizable por DataLoader."""

    def __init__(
        self,
        *,
        family: ModalFamily,
        split: ArenaSplit,
        templates: tuple[ModalTemplateSpec, ...],
        pairs_per_template: int,
        generation_seed: int,
        arena_spec_hash: str,
    ) -> None:
        if not templates or any(
            template.family is not family or template.split is not split
            for template in templates
        ):
            raise ValueError("dataset templates must belong to one family and split")
        if pairs_per_template < 1:
            raise ValueError("pairs_per_template must be positive")
        self.family = family
        self.split = split
        self.templates = templates
        self.pairs_per_template = pairs_per_template
        self.generation_seed = generation_seed
        self.arena_spec_hash = arena_spec_hash
        self.interface_spec = _INTERFACES[family]
        self.logical_shape = _LOGICAL_SHAPES[family]
        self.interface_spec_hash = _interface_hash(self.interface_spec)
        self.dataset_spec_hash = _sha256_text(
            _canonical_json(
                {
                    "schema": "phase5-sol-modal-dataset-v1",
                    "arena_spec_hash": arena_spec_hash,
                    "family": family.value,
                    "split": split.value,
                    "template_spec_hashes": [
                        template.template_spec_hash for template in templates
                    ],
                    "pairs_per_template": pairs_per_template,
                    "generation_seed": generation_seed,
                    "interface_spec": _interface_payload(self.interface_spec),
                    "contains_opaque_task_id": False,
                    "confirmatory_test": False,
                }
            )
        )
        generated: list[
            tuple[str, dict[str, Tensor], ModalTemplateSpec, str, int, str, tuple[tuple[str, str], ...]]
        ] = []
        for template in templates:
            for pair_index in range(pairs_per_template):
                positive, negative = _generate_pair(template, generation_seed, pair_index)
                _assert_counterbalanced(template, positive.inputs, negative.inputs)
                marginal_hash = _marginal_hash(template, positive.inputs)
                pair_id = _sha256_text(
                    f"{self.dataset_spec_hash}|{template.template_hash}|{pair_index}|{marginal_hash}"
                )
                for pair_member, member in enumerate((positive, negative)):
                    sample = {
                        "inputs": member.inputs.flatten().to(dtype=torch.float32),
                        "target": torch.tensor(member.target, dtype=torch.long),
                    }
                    sample_hash = _sample_hash(
                        sample,
                        self.dataset_spec_hash,
                        template.template_hash,
                    )
                    generated.append(
                        (
                            sample_hash,
                            sample,
                            template,
                            pair_id,
                            pair_member,
                            marginal_hash,
                            member.causal_facts,
                        )
                    )
        generated.sort(key=lambda item: item[0])
        records: list[_ModalRecord] = []
        for position, generated_item in enumerate(generated):
            (
                sample_hash,
                sample,
                template,
                pair_id,
                pair_member,
                marginal_hash,
                causal_facts,
            ) = generated_item
            target = int(sample["target"].item())
            records.append(
                _ModalRecord(
                    sample,
                    ModalSampleMetadata(
                        split=split,
                        family=family,
                        position=position,
                        pair_id=pair_id,
                        pair_member=pair_member,
                        dataset_spec_hash=self.dataset_spec_hash,
                        template_hash=template.template_hash,
                        template_spec_hash=template.template_spec_hash,
                        sample_hash=sample_hash,
                        marginal_hash=marginal_hash,
                        target=target,
                        causal_facts=causal_facts,
                        blueprint=template.blueprint(),
                    ),
                )
            )
        self._records = tuple(records)
        self._template_by_hash = {template.template_hash: template for template in templates}
        self._indices_by_pair = _group_pair_indices(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: value.clone() for name, value in self._records[index].sample.items()}

    def metadata(self, index: int) -> ModalSampleMetadata:
        return self._records[index].metadata

    def all_metadata(self) -> tuple[ModalSampleMetadata, ...]:
        return tuple(record.metadata for record in self._records)

    @property
    def blueprints(self) -> tuple[ModalBlueprint, ...]:
        return tuple(template.blueprint() for template in self.templates)

    @property
    def pair_indices(self) -> dict[str, tuple[int, int]]:
        return dict(self._indices_by_pair)

    @property
    def class_counts(self) -> dict[int, int]:
        counts = Counter(int(record.sample["target"].item()) for record in self._records)
        return dict(sorted(counts.items()))

    @property
    def template_class_counts(self) -> dict[str, dict[int, int]]:
        counts: dict[str, Counter[int]] = {
            template.name: Counter() for template in self.templates
        }
        for record in self._records:
            counts[record.metadata.blueprint.name][record.metadata.target] += 1
        return {name: dict(sorted(values.items())) for name, values in counts.items()}

    def unflatten(self, inputs: Tensor) -> Tensor:
        if inputs.shape[-1] != self.interface_spec.input_features:
            raise ValueError("flattened modal input has the wrong feature count")
        return inputs.reshape(*inputs.shape[:-1], *self.logical_shape)

    def validate_sample(
        self, index: int, sample: Mapping[str, Tensor] | None = None
    ) -> None:
        record = self._records[index]
        candidate = record.sample if sample is None else sample
        if set(candidate) != _SAMPLE_KEYS:
            raise ModalArenaCorruptionError("modal sample keys differ from schema")
        inputs = candidate["inputs"]
        target = candidate["target"]
        if inputs.shape != (self.interface_spec.input_features,):
            raise ModalArenaCorruptionError("flattened modal input has invalid geometry")
        if inputs.dtype is not torch.float32 or not bool(torch.isfinite(inputs).all()):
            raise ModalArenaCorruptionError("modal inputs must be finite float32")
        if target.shape != () or target.dtype is not torch.long:
            raise ModalArenaCorruptionError("modal target must be a scalar torch.long")
        if int(target.item()) not in (0, 1):
            raise ModalArenaCorruptionError("modal target must be binary")
        if int(target.item()) != record.metadata.target:
            raise ModalArenaCorruptionError("modal target differs from ground truth")
        template = self._template_by_hash.get(record.metadata.template_hash)
        if template is None or template.blueprint() != record.metadata.blueprint:
            raise ModalArenaCorruptionError("modal blueprint is absent or corrupted")
        sample_hash = _sample_hash(
            candidate,
            self.dataset_spec_hash,
            record.metadata.template_hash,
        )
        if sample_hash != record.metadata.sample_hash:
            raise ModalArenaCorruptionError("modal sample hash mismatch")
        if _marginal_hash(template, inputs) != record.metadata.marginal_hash:
            raise ModalArenaCorruptionError("modal marginal signature mismatch")

    def counterbalance_audit(self) -> dict[str, object]:
        valid_pairs = 0
        for indices in self._indices_by_pair.values():
            first = self._records[indices[0]]
            second = self._records[indices[1]]
            template = self._template_by_hash[first.metadata.template_hash]
            if first.metadata.template_hash != second.metadata.template_hash:
                raise ModalArenaCorruptionError("counterbalanced pair crosses templates")
            if {first.metadata.target, second.metadata.target} != {0, 1}:
                raise ModalArenaCorruptionError("counterbalanced pair lacks both labels")
            _assert_counterbalanced(
                template,
                first.sample["inputs"],
                second.sample["inputs"],
            )
            if first.metadata.marginal_hash != second.metadata.marginal_hash:
                raise ModalArenaCorruptionError("paired marginal hashes differ")
            valid_pairs += 1
        return {
            "schema": "phase5-sol-modal-counterbalance-audit-v1",
            "pairs": len(self._indices_by_pair),
            "valid_pairs": valid_pairs,
            "all_pairs_valid": valid_pairs == len(self._indices_by_pair),
            "invariants": (
                "per_channel_or_feature_sorted_values",
                "global_mean",
                "global_l1_norm",
                "global_l2_norm",
            ),
        }

    def audit_integrity(self) -> dict[str, object]:
        for index in range(len(self)):
            self.validate_sample(index)
        counterbalance = self.counterbalance_audit()
        return {
            "schema": "phase5-sol-modal-dataset-audit-v1",
            "family": self.family.value,
            "split": self.split.value,
            "dataset_spec_hash": self.dataset_spec_hash,
            "samples": len(self),
            "pairs": len(self._indices_by_pair),
            "templates": len(self.templates),
            "class_counts": self.class_counts,
            "template_class_counts": self.template_class_counts,
            "counterbalance": counterbalance,
            "all_samples_valid": True,
        }

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-modal-dataset-manifest-v1",
            "arena_spec_hash": self.arena_spec_hash,
            "dataset_spec_hash": self.dataset_spec_hash,
            "interface_spec_hash": self.interface_spec_hash,
            "family": self.family.value,
            "split": self.split.value,
            "generation_seed": self.generation_seed,
            "pairs_per_template": self.pairs_per_template,
            "samples": len(self),
            "interface_spec": _interface_payload(self.interface_spec),
            "logical_shape": self.logical_shape,
            "flatten_order": _FLATTEN_ORDERS[self.family],
            "blueprints": [blueprint.to_dict() for blueprint in self.blueprints],
            "class_counts": self.class_counts,
            "contains_opaque_task_id": False,
            "confirmatory_test": False,
        }


class ModalPrimitiveArena:
    """Segundo track de PrimitiveArena, con geometria y causalidad controladas."""

    def __init__(
        self,
        *,
        pairs_per_template: int = DEFAULT_PAIRS_PER_TEMPLATE,
        generation_seed: int = DEFAULT_MODAL_GENERATION_SEED,
    ) -> None:
        if pairs_per_template < 1:
            raise ValueError("pairs_per_template must be positive")
        if generation_seed < 0:
            raise ValueError("generation_seed must be non-negative")
        self.pairs_per_template = pairs_per_template
        self.generation_seed = generation_seed
        self.templates = _reference_templates()
        self._templates_by_key = {
            (family, split): tuple(
                template
                for template in self.templates
                if template.family is family and template.split is split
            )
            for family in ModalFamily
            for split in ArenaSplit
        }
        self.arena_spec_hash = _sha256_text(
            _canonical_json(
                {
                    "schema": "phase5-sol-modal-arena-v1",
                    "template_specs": [
                        template.template_spec_hash
                        for template in sorted(
                            self.templates,
                            key=lambda item: item.template_spec_hash,
                        )
                    ],
                    "interfaces": {
                        family.value: _interface_payload(interface)
                        for family, interface in _INTERFACES.items()
                    },
                    "pairs_per_template": pairs_per_template,
                    "generation_seed": generation_seed,
                    "split_policy": "DISJOINT_COMPLETE_CAUSAL_TEMPLATES",
                    "counterbalance_policy": "EXACT_PER_FEATURE_MARGINAL_PAIRING",
                    "contains_opaque_task_id": False,
                    "confirmatory_test": False,
                }
            )
        )
        self._datasets: dict[tuple[ModalFamily, ArenaSplit], ModalArenaDataset] = {}
        self._assert_partition_contract()

    @property
    def interfaces(self) -> dict[ModalFamily, InterfaceSpec]:
        return dict(_INTERFACES)

    @property
    def blueprints(self) -> tuple[ModalBlueprint, ...]:
        return tuple(template.blueprint() for template in self.templates)

    def interface(self, family: ModalFamily | str) -> InterfaceSpec:
        return _INTERFACES[ModalFamily(family)]

    def dataset(
        self,
        family: ModalFamily | str,
        split: ArenaSplit | str,
    ) -> ModalArenaDataset:
        selected_family = ModalFamily(family)
        selected_split = ArenaSplit(split)
        key = (selected_family, selected_split)
        if key not in self._datasets:
            self._datasets[key] = ModalArenaDataset(
                family=selected_family,
                split=selected_split,
                templates=self._templates_by_key[key],
                pairs_per_template=self.pairs_per_template,
                generation_seed=self.generation_seed,
                arena_spec_hash=self.arena_spec_hash,
            )
        return self._datasets[key]

    def validate_blueprint(self, blueprint: ModalBlueprint) -> None:
        matches = [
            template
            for template in self.templates
            if template.template_hash == blueprint.template_hash
        ]
        if len(matches) != 1 or matches[0].blueprint() != blueprint:
            raise ModalArenaCorruptionError("modal blueprint hash or content is corrupted")

    def schedule(self, split: ArenaSplit | str) -> ModalInterferenceSchedule:
        selected = ArenaSplit(split)
        families = (
            ModalFamily.GRID_RELATION,
            ModalFamily.TEMPORAL_ORDER,
            ModalFamily.DISTANT_BINDING,
            ModalFamily.GRID_RELATION,
        )
        labels = ("A_initial", "B_interference", "C_interference", "A_return")
        stages = tuple(
            ModalScheduleStage(
                index=index,
                label=labels[index],
                family=family,
                split=selected,
                dataset_spec_hash=self.dataset(family, selected).dataset_spec_hash,
                interface_spec_hash=_interface_hash(_INTERFACES[family]),
            )
            for index, family in enumerate(families)
        )
        return ModalInterferenceSchedule(stages)

    def schedule_datasets(
        self, split: ArenaSplit | str
    ) -> tuple[ModalArenaDataset, ...]:
        selected = ArenaSplit(split)
        first = self.dataset(ModalFamily.GRID_RELATION, selected)
        return (
            first,
            self.dataset(ModalFamily.TEMPORAL_ORDER, selected),
            self.dataset(ModalFamily.DISTANT_BINDING, selected),
            first,
        )

    def audit(self) -> ModalArenaAudit:
        split_hashes: dict[str, dict[str, tuple[str, ...]]] = {}
        overlaps: dict[str, dict[str, tuple[str, ...]]] = {}
        depth_ranges: dict[str, dict[str, tuple[int, int]]] = {}
        class_counts: dict[str, dict[str, dict[int, int]]] = {}
        template_counts: dict[str, dict[str, int]] = {}
        pair_counts: dict[str, dict[str, int]] = {}
        all_samples_valid = True
        all_pairs_valid = True
        depth_strict = True
        composition_depth_valid = True
        atoms_seen = True
        splits = tuple(ArenaSplit)
        for family in ModalFamily:
            family_key = family.value
            templates_by_split = {
                split: self._templates_by_key[(family, split)] for split in splits
            }
            graph_sets = {
                split: {template.template_hash for template in templates}
                for split, templates in templates_by_split.items()
            }
            split_hashes[family_key] = {
                split.value: tuple(sorted(values)) for split, values in graph_sets.items()
            }
            family_overlaps: dict[str, tuple[str, ...]] = {}
            for first_index, first in enumerate(splits):
                for second in splits[first_index + 1 :]:
                    key = f"{first.value}__{second.value}"
                    family_overlaps[key] = tuple(
                        sorted(graph_sets[first] & graph_sets[second])
                    )
            overlaps[family_key] = family_overlaps
            family_depths = {
                split.value: _depth_range(templates)
                for split, templates in templates_by_split.items()
            }
            depth_ranges[family_key] = family_depths
            discovery_max = family_depths[ArenaSplit.TRAIN_DISCOVERY.value][1]
            composition_max = family_depths[ArenaSplit.HELD_OUT_COMPOSITION.value][1]
            held_depth_min = family_depths[ArenaSplit.HELD_OUT_DEPTH.value][0]
            depth_strict = depth_strict and held_depth_min > discovery_max
            composition_depth_valid = (
                composition_depth_valid and composition_max <= discovery_max
            )
            discovery_atoms = set().union(
                *(template.component_atoms for template in templates_by_split[ArenaSplit.TRAIN_DISCOVERY])
            )
            held_atoms = set().union(
                *(
                    template.component_atoms
                    for split in (
                        ArenaSplit.HELD_OUT_COMPOSITION,
                        ArenaSplit.HELD_OUT_DEPTH,
                    )
                    for template in templates_by_split[split]
                )
            )
            atoms_seen = atoms_seen and held_atoms <= discovery_atoms
            class_counts[family_key] = {}
            template_counts[family_key] = {}
            pair_counts[family_key] = {}
            for split in splits:
                dataset = self.dataset(family, split)
                integrity = dataset.audit_integrity()
                counterbalance = integrity["counterbalance"]
                if not isinstance(counterbalance, dict):
                    raise TypeError("counterbalance audit lost its mapping type")
                all_samples_valid = all_samples_valid and bool(
                    integrity["all_samples_valid"]
                )
                all_pairs_valid = all_pairs_valid and bool(
                    counterbalance["all_pairs_valid"]
                )
                class_counts[family_key][split.value] = dataset.class_counts
                template_counts[family_key][split.value] = len(dataset.templates)
                pair_counts[family_key][split.value] = len(dataset.pair_indices)
        schedule = self.schedule(ArenaSplit.TRAIN_DISCOVERY)
        return ModalArenaAudit(
            arena_spec_hash=self.arena_spec_hash,
            split_template_hashes=split_hashes,
            pairwise_template_overlap=overlaps,
            depth_ranges=depth_ranges,
            class_counts=class_counts,
            template_counts=template_counts,
            pair_counts=pair_counts,
            zero_template_overlap=not any(
                values
                for family_overlaps in overlaps.values()
                for values in family_overlaps.values()
            ),
            held_out_depth_strictly_deeper=depth_strict,
            held_out_composition_within_discovery_depth=composition_depth_valid,
            held_out_atoms_seen_in_discovery=atoms_seen,
            all_counterbalanced_pairs_valid=all_pairs_valid,
            all_samples_valid=all_samples_valid,
            schedule_exact_a_revisit=schedule.exact_a_revisit,
        )

    def _assert_partition_contract(self) -> None:
        all_hashes: list[str] = []
        for family in ModalFamily:
            for split in ArenaSplit:
                templates = self._templates_by_key[(family, split)]
                if not templates:
                    raise ValueError("every modal family/split requires templates")
                all_hashes.extend(template.template_hash for template in templates)
            discovery = self._templates_by_key[(family, ArenaSplit.TRAIN_DISCOVERY)]
            composition = self._templates_by_key[
                (family, ArenaSplit.HELD_OUT_COMPOSITION)
            ]
            held_depth = self._templates_by_key[(family, ArenaSplit.HELD_OUT_DEPTH)]
            discovery_max = max(template.reasoning_depth for template in discovery)
            if max(template.reasoning_depth for template in composition) > discovery_max:
                raise ValueError("composition holdout exceeds discovery reasoning depth")
            if min(template.reasoning_depth for template in held_depth) <= discovery_max:
                raise ValueError("depth holdout must be strictly deeper than discovery")
            discovery_atoms = set().union(
                *(template.component_atoms for template in discovery)
            )
            held_atoms = set().union(
                *(template.component_atoms for template in (*composition, *held_depth))
            )
            if not held_atoms <= discovery_atoms:
                raise ValueError("held-out compositions introduce unseen primitive atoms")
        if len(all_hashes) != len(set(all_hashes)):
            raise ValueError("complete causal templates may not overlap across splits")


def _generate_pair(
    template: ModalTemplateSpec,
    seed: int,
    pair_index: int,
) -> tuple[_GeneratedMember, _GeneratedMember]:
    if template.family is ModalFamily.GRID_RELATION:
        return _grid_pair(template, seed, pair_index)
    if template.family is ModalFamily.TEMPORAL_ORDER:
        return _temporal_pair(template, seed, pair_index)
    if template.family is ModalFamily.DISTANT_BINDING:
        return _binding_pair(template, seed, pair_index)
    raise AssertionError(f"unhandled modal family {template.family.value}")


def _grid_pair(
    template: ModalTemplateSpec,
    seed: int,
    pair_index: int,
) -> tuple[_GeneratedMember, _GeneratedMember]:
    motif_a_name, motif_b_name, relation = template.composition
    motif_a = _grid_motif(motif_a_name)
    motif_b = _grid_motif(motif_b_name)
    first_anchor, second_anchor = _grid_relation_anchors(relation, pair_index)
    amplitude_a = _stable_float(
        seed,
        template.template_hash,
        pair_index,
        "grid_a",
        low=0.8,
        high=1.3,
    )
    amplitude_b = _stable_float(
        seed,
        template.template_hash,
        pair_index,
        "grid_b",
        low=0.8,
        high=1.3,
    )
    positive = torch.zeros(_LOGICAL_SHAPES[ModalFamily.GRID_RELATION])
    negative = torch.zeros_like(positive)
    _place_grid_motif(positive, 0, first_anchor, motif_a * amplitude_a)
    _place_grid_motif(positive, 1, second_anchor, motif_b * amplitude_b)
    _place_grid_motif(negative, 0, second_anchor, motif_a * amplitude_a)
    _place_grid_motif(negative, 1, first_anchor, motif_b * amplitude_b)
    occupied = {first_anchor, second_anchor}
    distractor_anchors = [
        anchor
        for anchor in ((0, 0), (0, 5), (0, 10), (5, 0), (5, 5), (5, 10), (10, 0), (10, 5), (10, 10))
        if anchor not in occupied
    ]
    for distractor_index in range(template.distractors):
        anchor = distractor_anchors[distractor_index]
        channel = distractor_index % _GRID_CHANNELS
        magnitude = _stable_float(
            seed,
            template.template_hash,
            pair_index,
            "grid_distractor",
            distractor_index,
            low=0.2,
            high=0.5,
        )
        distractor = _grid_motif("motif_anti") * magnitude
        _place_grid_motif(positive, channel, anchor, distractor)
        _place_grid_motif(negative, channel, anchor, distractor)
    positive_facts = (
        ("motif_a_anchor", _anchor_text(first_anchor)),
        ("motif_b_anchor", _anchor_text(second_anchor)),
        ("relation", relation),
        ("relation_holds", "true"),
    )
    negative_facts = (
        ("motif_a_anchor", _anchor_text(second_anchor)),
        ("motif_b_anchor", _anchor_text(first_anchor)),
        ("relation", relation),
        ("relation_holds", "false"),
    )
    return (
        _GeneratedMember(positive, 1, positive_facts),
        _GeneratedMember(negative, 0, negative_facts),
    )


def _temporal_pair(
    template: ModalTemplateSpec,
    seed: int,
    pair_index: int,
) -> tuple[_GeneratedMember, _GeneratedMember]:
    motif_a_name, motif_b_name, order, delay = template.composition
    motif_a = _temporal_motif(motif_a_name)
    motif_b = _temporal_motif(motif_b_name)
    early = 2 + pair_index % 3
    gap = 8 if delay == "delay_short" else 16
    late = early + gap
    if order == "order_a_before_b":
        positive_a, positive_b = early, late
    elif order == "order_b_before_a":
        positive_a, positive_b = late, early
    else:
        raise ValueError(f"unknown temporal order atom {order}")
    negative_a, negative_b = positive_b, positive_a
    amplitude_a = _stable_float(
        seed,
        template.template_hash,
        pair_index,
        "time_a",
        low=0.8,
        high=1.2,
    )
    amplitude_b = _stable_float(
        seed,
        template.template_hash,
        pair_index,
        "time_b",
        low=0.8,
        high=1.2,
    )
    positive = torch.zeros(_LOGICAL_SHAPES[ModalFamily.TEMPORAL_ORDER])
    negative = torch.zeros_like(positive)
    _place_temporal_motif(positive, 0, positive_a, motif_a * amplitude_a)
    _place_temporal_motif(positive, 1, positive_b, motif_b * amplitude_b)
    _place_temporal_motif(negative, 0, negative_a, motif_a * amplitude_a)
    _place_temporal_motif(negative, 1, negative_b, motif_b * amplitude_b)
    distractor_starts = (6, 12, 22)
    for distractor_index in range(template.distractors):
        start = distractor_starts[distractor_index]
        magnitude = _stable_float(
            seed,
            template.template_hash,
            pair_index,
            "time_distractor",
            distractor_index,
            low=0.2,
            high=0.5,
        )
        distractor = _temporal_motif("motif_zig") * magnitude
        _place_temporal_motif(positive, 2, start, distractor)
        _place_temporal_motif(negative, 2, start, distractor)
    positive_facts = (
        ("motif_a_onset", str(positive_a)),
        ("motif_b_onset", str(positive_b)),
        ("expected_order", order),
        ("order_holds", "true"),
    )
    negative_facts = (
        ("motif_a_onset", str(negative_a)),
        ("motif_b_onset", str(negative_b)),
        ("expected_order", order),
        ("order_holds", "false"),
    )
    return (
        _GeneratedMember(positive, 1, positive_facts),
        _GeneratedMember(negative, 0, negative_facts),
    )


def _binding_pair(
    template: ModalTemplateSpec,
    seed: int,
    pair_index: int,
) -> tuple[_GeneratedMember, _GeneratedMember]:
    key_pair_name, slot_pattern, positive_binding = template.composition
    key_a, key_b = _binding_keys(key_pair_name)
    query_slot, first_value_slot, second_value_slot = _binding_slots(slot_pattern)
    payload = _stable_float(
        seed,
        template.template_hash,
        pair_index,
        "binding_payload",
        low=0.8,
        high=1.3,
    )
    if positive_binding == "binding_first":
        query_key = key_a
        first_payload, second_payload = payload, -payload
    elif positive_binding == "binding_second":
        query_key = key_b
        first_payload, second_payload = -payload, payload
    else:
        raise ValueError(f"unknown binding atom {positive_binding}")
    positive = torch.zeros(_LOGICAL_SHAPES[ModalFamily.DISTANT_BINDING])
    positive[query_slot] = torch.tensor([1.0, 0.0, 0.0, 1.0, query_key, 0.0])
    positive[first_value_slot] = torch.tensor(
        [0.0, 1.0, 0.0, 1.0, key_a, first_payload]
    )
    positive[second_value_slot] = torch.tensor(
        [0.0, 1.0, 0.0, 1.0, key_b, second_payload]
    )
    negative = positive.clone()
    negative[first_value_slot, 4] = key_b
    negative[second_value_slot, 4] = key_a
    forbidden = {query_slot, first_value_slot, second_value_slot}
    distractor_slots = [slot for slot in (3, 6, 9, 12, 14, 2, 7) if slot not in forbidden]
    for distractor_index in range(template.distractors):
        slot = distractor_slots[distractor_index]
        lure_payload = payload if distractor_index % 2 == 0 else -payload
        distractor = torch.tensor([0.0, 0.0, 1.0, 0.0, query_key, lure_payload])
        positive[slot] = distractor
        negative[slot] = distractor
    matched_positive = payload
    matched_negative = -payload
    positive_facts = (
        ("query_slot", str(query_slot)),
        ("query_key", _float_text(query_key)),
        ("matched_payload", _float_text(matched_positive)),
        ("compatible_binding", "true"),
    )
    negative_facts = (
        ("query_slot", str(query_slot)),
        ("query_key", _float_text(query_key)),
        ("matched_payload", _float_text(matched_negative)),
        ("compatible_binding", "false"),
    )
    return (
        _GeneratedMember(positive, 1, positive_facts),
        _GeneratedMember(negative, 0, negative_facts),
    )


def _assert_counterbalanced(
    template: ModalTemplateSpec,
    first: Tensor,
    second: Tensor,
) -> None:
    first_geometry = first.reshape(template.logical_shape)
    second_geometry = second.reshape(template.logical_shape)
    first_marginals = _sorted_feature_marginals(template.family, first_geometry)
    second_marginals = _sorted_feature_marginals(template.family, second_geometry)
    if not torch.equal(first_marginals, second_marginals):
        raise RuntimeError(f"template {template.name} violates marginal counterbalancing")
    for reducer_name, first_value, second_value in (
        ("mean", first_geometry.mean(), second_geometry.mean()),
        ("l1", first_geometry.abs().sum(), second_geometry.abs().sum()),
        ("l2", torch.linalg.vector_norm(first_geometry), torch.linalg.vector_norm(second_geometry)),
    ):
        if not torch.allclose(first_value, second_value, rtol=1.0e-6, atol=1.0e-6):
            raise RuntimeError(
                f"template {template.name} violates {reducer_name} counterbalancing"
            )


def _sorted_feature_marginals(family: ModalFamily, geometry: Tensor) -> Tensor:
    if family is ModalFamily.GRID_RELATION:
        channels = geometry.reshape(_GRID_CHANNELS, -1)
        return torch.sort(channels, dim=1).values
    if family is ModalFamily.TEMPORAL_ORDER:
        return torch.sort(geometry, dim=0).values.transpose(0, 1)
    if family is ModalFamily.DISTANT_BINDING:
        return torch.sort(geometry, dim=0).values.transpose(0, 1)
    raise AssertionError(f"unhandled modal family {family.value}")


def _marginal_hash(template: ModalTemplateSpec, inputs: Tensor) -> str:
    geometry = inputs.reshape(template.logical_shape)
    marginals = _sorted_feature_marginals(template.family, geometry)
    return _tensor_hash(marginals)


def _group_pair_indices(records: tuple[_ModalRecord, ...]) -> dict[str, tuple[int, int]]:
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[record.metadata.pair_id].append(index)
    pairs: dict[str, tuple[int, int]] = {}
    for pair_id, indices in grouped.items():
        if len(indices) != 2:
            raise RuntimeError("every counterbalance pair must contain exactly two samples")
        pairs[pair_id] = (indices[0], indices[1])
    return pairs


def _grid_motif(name: str) -> Tensor:
    patterns = {
        "motif_hbar": ((1.0, 1.0), (-1.0, -1.0)),
        "motif_vbar": ((1.0, -1.0), (1.0, -1.0)),
        "motif_diag": ((1.0, -1.0), (-1.0, 1.0)),
        "motif_anti": ((-1.0, 1.0), (1.0, -1.0)),
    }
    if name not in patterns:
        raise ValueError(f"unknown grid motif atom {name}")
    return torch.tensor(patterns[name], dtype=torch.float32)


def _grid_relation_anchors(relation: str, pair_index: int) -> tuple[tuple[int, int], tuple[int, int]]:
    position = (0, 5, 10)[pair_index % 3]
    if relation == "relation_above":
        return (0, position), (10, position)
    if relation == "relation_left":
        return (position, 0), (position, 10)
    if relation == "relation_diagonal":
        return (0, 0), (10, 10)
    raise ValueError(f"unknown grid relation atom {relation}")


def _place_grid_motif(
    grid: Tensor,
    channel: int,
    anchor: tuple[int, int],
    motif: Tensor,
) -> None:
    row, column = anchor
    grid[channel, row : row + 2, column : column + 2] = motif


def _temporal_motif(name: str) -> Tensor:
    patterns = {
        "motif_pulse": (0.25, 1.0, 0.25),
        "motif_rise": (-1.0, 0.0, 1.0),
        "motif_fall": (1.0, 0.0, -1.0),
        "motif_zig": (1.0, -1.0, 1.0),
    }
    if name not in patterns:
        raise ValueError(f"unknown temporal motif atom {name}")
    return torch.tensor(patterns[name], dtype=torch.float32)


def _place_temporal_motif(
    sequence: Tensor,
    channel: int,
    start: int,
    motif: Tensor,
) -> None:
    sequence[start : start + len(motif), channel] = motif


def _binding_keys(name: str) -> tuple[float, float]:
    pairs = {
        "keys_low_high": (0.25, 0.85),
        "keys_neg_pos": (-0.7, 0.7),
        "keys_inner_outer": (0.4, 1.0),
    }
    if name not in pairs:
        raise ValueError(f"unknown binding key atom {name}")
    return pairs[name]


def _binding_slots(name: str) -> tuple[int, int, int]:
    slots = {
        "slots_far_lr": (0, 10, 15),
        "slots_far_rl": (15, 0, 5),
        "slots_edge_center": (1, 9, 14),
    }
    if name not in slots:
        raise ValueError(f"unknown binding slot atom {name}")
    return slots[name]


def _reference_templates() -> tuple[ModalTemplateSpec, ...]:
    train = ArenaSplit.TRAIN_DISCOVERY
    composition = ArenaSplit.HELD_OUT_COMPOSITION
    depth = ArenaSplit.HELD_OUT_DEPTH
    grid = ModalFamily.GRID_RELATION
    temporal = ModalFamily.TEMPORAL_ORDER
    binding = ModalFamily.DISTANT_BINDING
    templates = (
        _template("grid_hv_above", grid, train, ("motif_hbar", "motif_vbar", "relation_above"), 2),
        _template("grid_da_left", grid, train, ("motif_diag", "motif_anti", "relation_left"), 2),
        _template("grid_hd_diagonal", grid, train, ("motif_hbar", "motif_diag", "relation_diagonal"), 3),
        _template("grid_va_diagonal", grid, train, ("motif_vbar", "motif_anti", "relation_diagonal"), 3),
        _template("grid_ha_left", grid, composition, ("motif_hbar", "motif_anti", "relation_left"), 2),
        _template("grid_dv_above", grid, composition, ("motif_diag", "motif_vbar", "relation_above"), 3),
        _template("grid_ah_diagonal", grid, composition, ("motif_anti", "motif_hbar", "relation_diagonal"), 3),
        _template("grid_vd_left_deep", grid, depth, ("motif_vbar", "motif_diag", "relation_left"), 4),
        _template("grid_ha_above_deep", grid, depth, ("motif_hbar", "motif_anti", "relation_above"), 5),
        _template(
            "time_pr_a_short",
            temporal,
            train,
            ("motif_pulse", "motif_rise", "order_a_before_b", "delay_short"),
            2,
        ),
        _template(
            "time_fz_b_long",
            temporal,
            train,
            ("motif_fall", "motif_zig", "order_b_before_a", "delay_long"),
            2,
        ),
        _template(
            "time_pf_b_short",
            temporal,
            train,
            ("motif_pulse", "motif_fall", "order_b_before_a", "delay_short"),
            3,
        ),
        _template(
            "time_rz_a_long",
            temporal,
            train,
            ("motif_rise", "motif_zig", "order_a_before_b", "delay_long"),
            3,
        ),
        _template(
            "time_pz_b_short",
            temporal,
            composition,
            ("motif_pulse", "motif_zig", "order_b_before_a", "delay_short"),
            2,
        ),
        _template(
            "time_fr_a_long",
            temporal,
            composition,
            ("motif_fall", "motif_rise", "order_a_before_b", "delay_long"),
            3,
        ),
        _template(
            "time_rp_b_long",
            temporal,
            composition,
            ("motif_rise", "motif_pulse", "order_b_before_a", "delay_long"),
            3,
        ),
        _template(
            "time_zf_a_short_deep",
            temporal,
            depth,
            ("motif_zig", "motif_fall", "order_a_before_b", "delay_short"),
            4,
        ),
        _template(
            "time_rf_b_long_deep",
            temporal,
            depth,
            ("motif_rise", "motif_fall", "order_b_before_a", "delay_long"),
            5,
        ),
        _template(
            "bind_lh_lr_first",
            binding,
            train,
            ("keys_low_high", "slots_far_lr", "binding_first"),
            2,
        ),
        _template(
            "bind_np_rl_second",
            binding,
            train,
            ("keys_neg_pos", "slots_far_rl", "binding_second"),
            2,
        ),
        _template(
            "bind_io_center_first",
            binding,
            train,
            ("keys_inner_outer", "slots_edge_center", "binding_first"),
            3,
        ),
        _template(
            "bind_lh_center_second",
            binding,
            train,
            ("keys_low_high", "slots_edge_center", "binding_second"),
            3,
        ),
        _template(
            "bind_np_lr_second",
            binding,
            composition,
            ("keys_neg_pos", "slots_far_lr", "binding_second"),
            2,
        ),
        _template(
            "bind_io_rl_first",
            binding,
            composition,
            ("keys_inner_outer", "slots_far_rl", "binding_first"),
            3,
        ),
        _template(
            "bind_lh_rl_first",
            binding,
            composition,
            ("keys_low_high", "slots_far_rl", "binding_first"),
            3,
        ),
        _template(
            "bind_np_center_first_deep",
            binding,
            depth,
            ("keys_neg_pos", "slots_edge_center", "binding_first"),
            4,
        ),
        _template(
            "bind_io_lr_second_deep",
            binding,
            depth,
            ("keys_inner_outer", "slots_far_lr", "binding_second"),
            5,
        ),
    )
    return templates


def _template(
    name: str,
    family: ModalFamily,
    split: ArenaSplit,
    composition: tuple[str, ...],
    reasoning_depth: int,
) -> ModalTemplateSpec:
    rules = {
        ModalFamily.GRID_RELATION: "identify_two_local_motifs_then_test_directed_region_relation",
        ModalFamily.TEMPORAL_ORDER: "detect_delayed_multichannel_conjunction_then_test_order",
        ModalFamily.DISTANT_BINDING: "bind_query_key_to_compatible_distant_payload",
    }
    return ModalTemplateSpec(
        name=name,
        family=family,
        split=split,
        composition=composition,
        rule=rules[family],
        reasoning_depth=reasoning_depth,
        distractors=reasoning_depth - 2,
    )


def _depth_range(templates: tuple[ModalTemplateSpec, ...]) -> tuple[int, int]:
    depths = tuple(template.reasoning_depth for template in templates)
    return min(depths), max(depths)


def _interface_geometry_payload(spec: InterfaceSpec) -> dict[str, object]:
    return {
        "input_features": spec.input_features,
        "outputs": spec.outputs,
        "source_type": spec.source_type.name,
        "layout": spec.layout.name,
        "channels": spec.channels,
        "length": spec.length,
        "height": spec.height,
        "width": spec.width,
    }


def _interface_payload(spec: InterfaceSpec) -> dict[str, object]:
    return {"key": spec.key, **_interface_geometry_payload(spec)}


def _interface_hash(spec: InterfaceSpec) -> str:
    return _sha256_text(_canonical_json(_interface_payload(spec)))


def _stable_float(
    *parts: object,
    low: float,
    high: float,
) -> float:
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise ValueError("stable float bounds must be finite and increasing")
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    unit = (integer + 0.5) / float(1 << 64)
    return low + (high - low) * unit


def _sample_hash(
    sample: Mapping[str, Tensor],
    dataset_hash: str,
    template_hash: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(dataset_hash.encode("ascii"))
    digest.update(template_hash.encode("ascii"))
    for name in sorted(sample):
        digest.update(name.encode("utf-8"))
        tensor = sample[name].detach().cpu().contiguous()
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _tensor_hash(tensor: Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(tuple(contiguous.shape)).encode("ascii"))
    digest.update(contiguous.numpy().tobytes())
    return digest.hexdigest()


def _anchor_text(anchor: tuple[int, int]) -> str:
    return f"{anchor[0]},{anchor[1]}"


def _float_text(value: float) -> str:
    return format(value, ".8g")


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "DEFAULT_MODAL_GENERATION_SEED",
    "DEFAULT_PAIRS_PER_TEMPLATE",
    "DISTANT_BINDING_INTERFACE",
    "GRID_RELATION_INTERFACE",
    "TEMPORAL_ORDER_INTERFACE",
    "ModalArenaAudit",
    "ModalArenaCorruptionError",
    "ModalArenaDataset",
    "ModalBlueprint",
    "ModalFamily",
    "ModalInterferenceSchedule",
    "ModalPrimitiveArena",
    "ModalSampleMetadata",
    "ModalScheduleStage",
    "ModalTemplateSpec",
]
