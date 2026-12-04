"""Arena mecanistica procedural para composicion de primitivas algebraicas.

La particion se realiza por grafos de programa completos. Ningun grafo de
``TRAIN_DISCOVERY`` aparece en ``HELD_OUT_COMPOSITION`` ni en
``HELD_OUT_DEPTH``. Estos splits son de desarrollo mecanistico y no constituyen
un test confirmatorio externo.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Final

import torch
from torch import Tensor
from torch.utils.data import Dataset

from neurodev_phase5sol.primitives import AlgebraOp

DEFAULT_GENERATION_SEED: Final = 5_900_731
DEFAULT_VECTOR_DIMENSION: Final = 4
DEFAULT_SAMPLES_PER_PROGRAM: Final = 32

_ALLOWED_OPS: Final = frozenset(
    {AlgebraOp.ADD, AlgebraOp.MULTIPLY, AlgebraOp.SIGMOID, AlgebraOp.TANH}
)
_COMMUTATIVE_OPS: Final = frozenset({AlgebraOp.ADD, AlgebraOp.MULTIPLY})
_SAMPLE_KEYS: Final = frozenset(
    {
        "data",
        "data_mask",
        "data_kind",
        "instructions",
        "instruction_mask",
        "target",
    }
)


class ArenaCorruptionError(ValueError):
    """Se detecto una divergencia entre tensors y blueprint ground-truth."""


class ArenaSplit(StrEnum):
    TRAIN_DISCOVERY = "train_discovery"
    HELD_OUT_COMPOSITION = "held_out_composition"
    HELD_OUT_DEPTH = "held_out_depth"


class ValueKind(IntEnum):
    PADDING = 0
    SCALAR = 1
    VECTOR = 2


class InstructionOp(IntEnum):
    INPUT = 0
    ADD = 1
    MULTIPLY = 2
    SIGMOID = 3
    TANH = 4


_INSTRUCTION_BY_ALGEBRA: Final = {
    AlgebraOp.ADD: InstructionOp.ADD,
    AlgebraOp.MULTIPLY: InstructionOp.MULTIPLY,
    AlgebraOp.SIGMOID: InstructionOp.SIGMOID,
    AlgebraOp.TANH: InstructionOp.TANH,
}


@dataclass(frozen=True, slots=True)
class ArenaNode:
    name: str
    op: AlgebraOp
    inputs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError("arena node names must be identifiers")
        if self.op not in _ALLOWED_OPS:
            raise ValueError(f"operation {self.op.value} is outside PrimitiveArena")
        expected = 2 if self.op in _COMMUTATIVE_OPS else 1
        if len(self.inputs) != expected:
            raise ValueError(f"{self.op.value} expects {expected} inputs")
        if not all(item.isidentifier() for item in self.inputs):
            raise ValueError("arena node inputs must be identifiers")

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "op": self.op.value, "inputs": list(self.inputs)}


@dataclass(frozen=True, slots=True)
class ProgramBlueprint:
    """Representacion ground-truth completa, nunca incluida como feature opaca."""

    name: str
    split: ArenaSplit
    input_kinds: tuple[ValueKind, ...]
    nodes: tuple[ArenaNode, ...]
    output: str
    output_kind: ValueKind
    decision_threshold: float
    depth: int
    canonical_graph: str
    graph_hash: str
    program_spec_hash: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "split": self.split.value,
            "input_kinds": [item.name for item in self.input_kinds],
            "nodes": [item.to_dict() for item in self.nodes],
            "output": self.output,
            "output_kind": self.output_kind.name,
            "decision_threshold": self.decision_threshold,
            "depth": self.depth,
            "canonical_graph": self.canonical_graph,
            "graph_hash": self.graph_hash,
            "program_spec_hash": self.program_spec_hash,
        }


@dataclass(frozen=True, slots=True)
class ArenaProgramSpec:
    name: str
    split: ArenaSplit
    input_kinds: tuple[ValueKind, ...]
    nodes: tuple[ArenaNode, ...]
    output: str
    decision_threshold: float

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError("program names must be identifiers")
        if not self.input_kinds or any(
            kind not in (ValueKind.SCALAR, ValueKind.VECTOR) for kind in self.input_kinds
        ):
            raise ValueError("program inputs must be typed scalar/vector values")
        if not self.nodes or self.output != self.nodes[-1].name:
            raise ValueError("the last arena node must be the declared output")
        if not math.isfinite(self.decision_threshold):
            raise ValueError("decision threshold must be finite")
        _analyze_program(self)

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(f"x{index}" for index in range(len(self.input_kinds)))

    @property
    def output_kind(self) -> ValueKind:
        kinds, _, _ = _analyze_program(self)
        return kinds[self.output]

    @property
    def depth(self) -> int:
        _, depths, _ = _analyze_program(self)
        return depths[self.output]

    @property
    def canonical_graph(self) -> str:
        node_by_name = {node.name: node for node in self.nodes}
        input_index = {name: index for index, name in enumerate(self.input_names)}

        def expression(name: str) -> str:
            if name in input_index:
                index = input_index[name]
                kind = self.input_kinds[index].name.lower()
                return f"input[{index}:{kind}]"
            node = node_by_name[name]
            arguments = [expression(item) for item in node.inputs]
            if node.op in _COMMUTATIVE_OPS:
                arguments.sort()
            return f"{node.op.value.lower()}({','.join(arguments)})"

        payload = {
            "schema": "phase5-sol-arena-graph-v1",
            "output_kind": self.output_kind.name,
            "expression": expression(self.output),
        }
        return _canonical_json(payload)

    @property
    def graph_hash(self) -> str:
        return _sha256_text(self.canonical_graph)

    @property
    def program_spec_hash(self) -> str:
        return _sha256_text(_canonical_json(self._spec_payload()))

    def blueprint(self) -> ProgramBlueprint:
        return ProgramBlueprint(
            name=self.name,
            split=self.split,
            input_kinds=self.input_kinds,
            nodes=self.nodes,
            output=self.output,
            output_kind=self.output_kind,
            decision_threshold=self.decision_threshold,
            depth=self.depth,
            canonical_graph=self.canonical_graph,
            graph_hash=self.graph_hash,
            program_spec_hash=self.program_spec_hash,
        )

    def _spec_payload(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-arena-program-v1",
            "name": self.name,
            "split": self.split.value,
            "input_kinds": [item.name for item in self.input_kinds],
            "nodes": [item.to_dict() for item in self.nodes],
            "output": self.output,
            "decision_threshold": self.decision_threshold,
            "canonical_graph": self.canonical_graph,
        }


@dataclass(frozen=True, slots=True)
class InstructionSchema:
    max_inputs: int
    max_steps: int

    def __post_init__(self) -> None:
        if self.max_inputs < 1 or self.max_steps < 2:
            raise ValueError("instruction dimensions must be positive")

    @property
    def op_offset(self) -> int:
        return 0

    @property
    def kind_offset(self) -> int:
        return len(InstructionOp)

    @property
    def left_reference_offset(self) -> int:
        return self.kind_offset + 2

    @property
    def right_reference_offset(self) -> int:
        return self.left_reference_offset + self.max_steps

    @property
    def data_reference_offset(self) -> int:
        return self.right_reference_offset + self.max_steps

    @property
    def width(self) -> int:
        return self.data_reference_offset + self.max_inputs

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-arena-instructions-v1",
            "max_inputs": self.max_inputs,
            "max_steps": self.max_steps,
            "width": self.width,
            "op_order": [item.name for item in InstructionOp],
            "kind_order": [ValueKind.SCALAR.name, ValueKind.VECTOR.name],
            "left_reference_offset": self.left_reference_offset,
            "right_reference_offset": self.right_reference_offset,
            "data_reference_offset": self.data_reference_offset,
            "last_valid_step_is_output": True,
            "contains_opaque_program_id": False,
        }


@dataclass(frozen=True, slots=True)
class ArenaSampleMetadata:
    split: ArenaSplit
    position: int
    dataset_spec_hash: str
    graph_hash: str
    program_spec_hash: str
    sample_hash: str
    depth: int
    output_kind: ValueKind
    raw_score: float
    blueprint: ProgramBlueprint

    def to_dict(self) -> dict[str, object]:
        return {
            "split": self.split.value,
            "position": self.position,
            "dataset_spec_hash": self.dataset_spec_hash,
            "graph_hash": self.graph_hash,
            "program_spec_hash": self.program_spec_hash,
            "sample_hash": self.sample_hash,
            "depth": self.depth,
            "output_kind": self.output_kind.name,
            "raw_score": self.raw_score,
            "blueprint": self.blueprint.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class _ArenaRecord:
    sample: dict[str, Tensor]
    metadata: ArenaSampleMetadata


@dataclass(frozen=True, slots=True)
class ArenaAudit:
    arena_spec_hash: str
    split_graph_hashes: dict[str, tuple[str, ...]]
    pairwise_graph_overlap: dict[str, tuple[str, ...]]
    depth_ranges: dict[str, tuple[int, int]]
    class_counts: dict[str, dict[int, int]]
    program_counts: dict[str, int]
    zero_graph_overlap: bool
    held_out_depth_strictly_deeper: bool
    held_out_composition_within_discovery_depth: bool
    all_samples_valid: bool
    confirmatory_test_created: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-primitive-arena-audit-v1",
            "arena_spec_hash": self.arena_spec_hash,
            "split_graph_hashes": self.split_graph_hashes,
            "pairwise_graph_overlap": self.pairwise_graph_overlap,
            "depth_ranges": self.depth_ranges,
            "class_counts": self.class_counts,
            "program_counts": self.program_counts,
            "zero_graph_overlap": self.zero_graph_overlap,
            "held_out_depth_strictly_deeper": self.held_out_depth_strictly_deeper,
            "held_out_composition_within_discovery_depth": (
                self.held_out_composition_within_discovery_depth
            ),
            "all_samples_valid": self.all_samples_valid,
            "confirmatory_test_created": self.confirmatory_test_created,
        }


class PrimitiveArenaDataset(Dataset[dict[str, Tensor]]):
    """Dataset precomputado proceduralmente y apto para ``DataLoader``."""

    def __init__(
        self,
        *,
        split: ArenaSplit,
        programs: tuple[ArenaProgramSpec, ...],
        instruction_schema: InstructionSchema,
        vector_dimension: int,
        samples_per_program: int,
        generation_seed: int,
        arena_spec_hash: str,
    ) -> None:
        if not programs or any(program.split is not split for program in programs):
            raise ValueError("dataset programs must belong to exactly one requested split")
        if vector_dimension < 2:
            raise ValueError("vector_dimension must be at least two")
        if samples_per_program < 2 or samples_per_program % 2:
            raise ValueError("samples_per_program must be a positive even number")
        self.split = split
        self.programs = programs
        self.instruction_schema = instruction_schema
        self.vector_dimension = vector_dimension
        self.samples_per_program = samples_per_program
        self.generation_seed = generation_seed
        self.arena_spec_hash = arena_spec_hash
        self.dataset_spec_hash = _sha256_text(
            _canonical_json(
                {
                    "schema": "phase5-sol-arena-dataset-v1",
                    "arena_spec_hash": arena_spec_hash,
                    "split": split.value,
                    "program_spec_hashes": [item.program_spec_hash for item in programs],
                    "instruction_schema": instruction_schema.to_dict(),
                    "vector_dimension": vector_dimension,
                    "samples_per_program": samples_per_program,
                    "generation_seed": generation_seed,
                }
            )
        )
        generated: list[tuple[str, dict[str, Tensor], ArenaProgramSpec, float]] = []
        for program in programs:
            generated.extend(self._generate_program(program))
        generated.sort(key=lambda item: item[0])
        records: list[_ArenaRecord] = []
        for position, (_, sample, program, raw_score) in enumerate(generated):
            sample_hash = _sample_hash(sample, self.dataset_spec_hash, program.graph_hash)
            metadata = ArenaSampleMetadata(
                split=split,
                position=position,
                dataset_spec_hash=self.dataset_spec_hash,
                graph_hash=program.graph_hash,
                program_spec_hash=program.program_spec_hash,
                sample_hash=sample_hash,
                depth=program.depth,
                output_kind=program.output_kind,
                raw_score=raw_score,
                blueprint=program.blueprint(),
            )
            records.append(_ArenaRecord(sample, metadata))
        self._records = tuple(records)
        self._program_by_graph = {program.graph_hash: program for program in programs}
        if not self._records:
            raise RuntimeError("PrimitiveArena generated no samples")

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {name: value.clone() for name, value in self._records[index].sample.items()}

    def metadata(self, index: int) -> ArenaSampleMetadata:
        return self._records[index].metadata

    @property
    def blueprints(self) -> tuple[ProgramBlueprint, ...]:
        return tuple(program.blueprint() for program in self.programs)

    @property
    def class_counts(self) -> dict[int, int]:
        counts = Counter(int(record.sample["target"].item()) for record in self._records)
        return dict(sorted(counts.items()))

    @property
    def program_class_counts(self) -> dict[str, dict[int, int]]:
        counts: dict[str, Counter[int]] = {
            program.name: Counter() for program in self.programs
        }
        for record in self._records:
            name = record.metadata.blueprint.name
            counts[name][int(record.sample["target"].item())] += 1
        return {name: dict(sorted(value.items())) for name, value in counts.items()}

    def validate_sample(
        self, index: int, sample: Mapping[str, Tensor] | None = None
    ) -> None:
        record = self._records[index]
        candidate = record.sample if sample is None else sample
        if set(candidate) != _SAMPLE_KEYS:
            raise ArenaCorruptionError("arena sample tensor keys differ from schema")
        program = self._program_by_graph.get(record.metadata.graph_hash)
        if program is None:
            raise ArenaCorruptionError("sample graph is absent from this dataset")
        _validate_tensor_contract(
            candidate,
            self.instruction_schema,
            self.vector_dimension,
        )
        expected_instructions, expected_instruction_mask, expected_kinds = _encode_program(
            program, self.instruction_schema
        )
        if not torch.equal(candidate["instructions"], expected_instructions):
            raise ArenaCorruptionError("instruction tensor differs from ground-truth graph")
        if not torch.equal(candidate["instruction_mask"], expected_instruction_mask):
            raise ArenaCorruptionError("instruction mask differs from ground-truth graph")
        if not torch.equal(candidate["data_kind"], expected_kinds):
            raise ArenaCorruptionError("data kind tensor differs from ground-truth types")
        expected_data_mask = torch.zeros(
            self.instruction_schema.max_inputs, dtype=torch.bool
        )
        expected_data_mask[: len(program.input_kinds)] = True
        if not torch.equal(candidate["data_mask"], expected_data_mask):
            raise ArenaCorruptionError("data mask differs from ground-truth arity")
        data = candidate["data"]
        if bool((data[~expected_data_mask] != 0.0).any()):
            raise ArenaCorruptionError("padded data slots must remain exactly zero")
        for position, kind in enumerate(program.input_kinds):
            if kind is ValueKind.SCALAR and bool((data[position, 1:] != 0.0).any()):
                raise ArenaCorruptionError("scalar operands contain values in padded dimensions")
        raw_score = _execute_score(program, data, self.vector_dimension)
        target = int(raw_score > program.decision_threshold)
        if int(candidate["target"].item()) != target:
            raise ArenaCorruptionError("classification target differs from algebra execution")
        if not math.isclose(raw_score, record.metadata.raw_score, abs_tol=1.0e-6):
            raise ArenaCorruptionError("raw algebra score differs from sample metadata")
        digest = _sample_hash(candidate, self.dataset_spec_hash, program.graph_hash)
        if digest != record.metadata.sample_hash:
            raise ArenaCorruptionError("arena sample hash mismatch")

    def audit_integrity(self) -> dict[str, object]:
        for index in range(len(self)):
            self.validate_sample(index)
        return {
            "schema": "phase5-sol-arena-dataset-audit-v1",
            "split": self.split.value,
            "dataset_spec_hash": self.dataset_spec_hash,
            "samples": len(self),
            "programs": len(self.programs),
            "class_counts": self.class_counts,
            "program_class_counts": self.program_class_counts,
            "all_samples_valid": True,
        }

    def manifest(self) -> dict[str, object]:
        return {
            "schema": "phase5-sol-arena-dataset-manifest-v1",
            "split": self.split.value,
            "arena_spec_hash": self.arena_spec_hash,
            "dataset_spec_hash": self.dataset_spec_hash,
            "generation_seed": self.generation_seed,
            "vector_dimension": self.vector_dimension,
            "samples_per_program": self.samples_per_program,
            "samples": len(self),
            "instruction_schema": self.instruction_schema.to_dict(),
            "programs": [program.blueprint().to_dict() for program in self.programs],
            "class_counts": self.class_counts,
            "confirmatory_test": False,
        }

    def _generate_program(
        self, program: ArenaProgramSpec
    ) -> list[tuple[str, dict[str, Tensor], ArenaProgramSpec, float]]:
        instructions, instruction_mask, data_kinds = _encode_program(
            program, self.instruction_schema
        )
        quota = self.samples_per_program // 2
        accepted = {0: 0, 1: 0}
        generated: list[tuple[str, dict[str, Tensor], ArenaProgramSpec, float]] = []
        maximum_attempts = max(10_000, self.samples_per_program * 2048)
        for attempt in range(maximum_attempts):
            data, data_mask = _candidate_data(
                program,
                self.instruction_schema.max_inputs,
                self.vector_dimension,
                self.generation_seed,
                attempt,
            )
            raw_score = _execute_score(program, data, self.vector_dimension)
            if abs(raw_score - program.decision_threshold) <= 1.0e-7:
                continue
            target = int(raw_score > program.decision_threshold)
            if accepted[target] >= quota:
                continue
            sample = {
                "data": data,
                "data_mask": data_mask,
                "data_kind": data_kinds.clone(),
                "instructions": instructions.clone(),
                "instruction_mask": instruction_mask.clone(),
                "target": torch.tensor(target, dtype=torch.long),
            }
            sort_key = _sample_hash(sample, self.dataset_spec_hash, program.graph_hash)
            generated.append((sort_key, sample, program, raw_score))
            accepted[target] += 1
            if accepted[0] == quota and accepted[1] == quota:
                break
        if accepted != {0: quota, 1: quota}:
            raise RuntimeError(
                f"could not balance program {program.name}: accepted={accepted}"
            )
        return generated


class PrimitiveArena:
    """Registro de programas y fabrica determinista de splits mecanisticos."""

    def __init__(
        self,
        *,
        vector_dimension: int = DEFAULT_VECTOR_DIMENSION,
        samples_per_program: int = DEFAULT_SAMPLES_PER_PROGRAM,
        generation_seed: int = DEFAULT_GENERATION_SEED,
    ) -> None:
        if vector_dimension < 2:
            raise ValueError("PrimitiveArena vectors require dimension >= 2")
        if samples_per_program < 2 or samples_per_program % 2:
            raise ValueError("samples_per_program must be an even number")
        if generation_seed < 0:
            raise ValueError("generation_seed must be non-negative")
        self.vector_dimension = vector_dimension
        self.samples_per_program = samples_per_program
        self.generation_seed = generation_seed
        self.programs = _reference_programs()
        max_inputs = max(len(program.input_kinds) for program in self.programs)
        max_steps = max(len(program.input_kinds) + len(program.nodes) for program in self.programs)
        self.instruction_schema = InstructionSchema(max_inputs, max_steps)
        self.arena_spec_hash = _sha256_text(
            _canonical_json(
                {
                    "schema": "phase5-sol-primitive-arena-v1",
                    "program_specs": [
                        program._spec_payload()
                        for program in sorted(
                            self.programs, key=lambda item: item.program_spec_hash
                        )
                    ],
                    "instruction_schema": self.instruction_schema.to_dict(),
                    "vector_dimension": vector_dimension,
                    "samples_per_program": samples_per_program,
                    "generation_seed": generation_seed,
                    "split_policy": "DISJOINT_CANONICAL_PROGRAM_GRAPHS",
                    "confirmatory_test": False,
                }
            )
        )
        self._programs_by_split = {
            split: tuple(program for program in self.programs if program.split is split)
            for split in ArenaSplit
        }
        self._datasets: dict[ArenaSplit, PrimitiveArenaDataset] = {}
        self._assert_partition_contract()

    def dataset(self, split: ArenaSplit | str) -> PrimitiveArenaDataset:
        selected = ArenaSplit(split)
        if selected not in self._datasets:
            self._datasets[selected] = PrimitiveArenaDataset(
                split=selected,
                programs=self._programs_by_split[selected],
                instruction_schema=self.instruction_schema,
                vector_dimension=self.vector_dimension,
                samples_per_program=self.samples_per_program,
                generation_seed=self.generation_seed,
                arena_spec_hash=self.arena_spec_hash,
            )
        return self._datasets[selected]

    @property
    def blueprints(self) -> tuple[ProgramBlueprint, ...]:
        return tuple(program.blueprint() for program in self.programs)

    def validate_blueprint(self, blueprint: ProgramBlueprint) -> None:
        matching = [program for program in self.programs if program.graph_hash == blueprint.graph_hash]
        if len(matching) != 1 or matching[0].blueprint() != blueprint:
            raise ArenaCorruptionError("blueprint hash or ground-truth content is corrupted")

    def audit(self) -> ArenaAudit:
        graph_sets = {
            split: {program.graph_hash for program in programs}
            for split, programs in self._programs_by_split.items()
        }
        overlaps: dict[str, tuple[str, ...]] = {}
        splits = tuple(ArenaSplit)
        for first_index, first in enumerate(splits):
            for second in splits[first_index + 1 :]:
                key = f"{first.value}__{second.value}"
                overlaps[key] = tuple(sorted(graph_sets[first] & graph_sets[second]))
        depth_ranges = {
            split.value: _depth_range(programs)
            for split, programs in self._programs_by_split.items()
        }
        datasets = {split: self.dataset(split) for split in ArenaSplit}
        all_valid = all(
            bool(dataset.audit_integrity()["all_samples_valid"])
            for dataset in datasets.values()
        )
        discovery_max = depth_ranges[ArenaSplit.TRAIN_DISCOVERY.value][1]
        composition_max = depth_ranges[ArenaSplit.HELD_OUT_COMPOSITION.value][1]
        held_depth_min = depth_ranges[ArenaSplit.HELD_OUT_DEPTH.value][0]
        return ArenaAudit(
            arena_spec_hash=self.arena_spec_hash,
            split_graph_hashes={
                split.value: tuple(sorted(values)) for split, values in graph_sets.items()
            },
            pairwise_graph_overlap=overlaps,
            depth_ranges=depth_ranges,
            class_counts={split.value: dataset.class_counts for split, dataset in datasets.items()},
            program_counts={
                split.value: len(programs)
                for split, programs in self._programs_by_split.items()
            },
            zero_graph_overlap=not any(overlaps.values()),
            held_out_depth_strictly_deeper=held_depth_min > discovery_max,
            held_out_composition_within_discovery_depth=(
                composition_max <= discovery_max
            ),
            all_samples_valid=all_valid,
        )

    def _assert_partition_contract(self) -> None:
        if any(not programs for programs in self._programs_by_split.values()):
            raise ValueError("every PrimitiveArena split requires programs")
        graphs = [program.graph_hash for program in self.programs]
        if len(graphs) != len(set(graphs)):
            raise ValueError("PrimitiveArena graph overlap is forbidden")
        discovery = self._programs_by_split[ArenaSplit.TRAIN_DISCOVERY]
        composition = self._programs_by_split[ArenaSplit.HELD_OUT_COMPOSITION]
        held_depth = self._programs_by_split[ArenaSplit.HELD_OUT_DEPTH]
        discovery_max = max(program.depth for program in discovery)
        if max(program.depth for program in composition) > discovery_max:
            raise ValueError("composition holdout exceeds discovery depth")
        if min(program.depth for program in held_depth) <= discovery_max:
            raise ValueError("depth holdout must be strictly deeper than discovery")
        covered_ops = {node.op for program in discovery for node in program.nodes}
        covered_kinds = {kind for program in discovery for kind in program.input_kinds}
        if covered_ops != _ALLOWED_OPS:
            raise ValueError("discovery split must expose every primitive operation")
        if covered_kinds != {ValueKind.SCALAR, ValueKind.VECTOR}:
            raise ValueError("discovery split must expose scalar and vector programs")


def _analyze_program(
    program: ArenaProgramSpec,
) -> tuple[dict[str, ValueKind], dict[str, int], set[str]]:
    kinds = {
        name: kind for name, kind in zip(program.input_names, program.input_kinds, strict=True)
    }
    depths = dict.fromkeys(program.input_names, 0)
    node_names = [node.name for node in program.nodes]
    if len(node_names) != len(set(node_names)) or set(node_names) & set(program.input_names):
        raise ValueError("program symbols must be unique")
    node_by_name = {node.name: node for node in program.nodes}
    for node in program.nodes:
        if any(source not in kinds for source in node.inputs):
            raise ValueError("program nodes must be supplied in topological order")
        input_kinds = tuple(kinds[source] for source in node.inputs)
        if len(set(input_kinds)) != 1:
            raise ValueError("arena operations require identical scalar/vector input types")
        kinds[node.name] = input_kinds[0]
        depths[node.name] = 1 + max(depths[source] for source in node.inputs)
    if program.output not in kinds:
        raise ValueError("program output is unknown")
    reachable: set[str] = set()

    def visit(name: str) -> None:
        if name in reachable:
            return
        reachable.add(name)
        node = node_by_name.get(name)
        if node is not None:
            for source in node.inputs:
                visit(source)

    visit(program.output)
    if set(node_names) - reachable:
        raise ValueError("program contains unreachable operation nodes")
    if set(program.input_names) - reachable:
        raise ValueError("program contains unused input operands")
    return kinds, depths, reachable


def _encode_program(
    program: ArenaProgramSpec, schema: InstructionSchema
) -> tuple[Tensor, Tensor, Tensor]:
    instructions = torch.zeros((schema.max_steps, schema.width), dtype=torch.float32)
    mask = torch.zeros(schema.max_steps, dtype=torch.bool)
    data_kinds = torch.full(
        (schema.max_inputs,), int(ValueKind.PADDING), dtype=torch.long
    )
    position_by_name: dict[str, int] = {}
    for index, (name, kind) in enumerate(
        zip(program.input_names, program.input_kinds, strict=True)
    ):
        position_by_name[name] = index
        mask[index] = True
        instructions[index, int(InstructionOp.INPUT)] = 1.0
        instructions[index, schema.kind_offset + _kind_feature(kind)] = 1.0
        instructions[index, schema.data_reference_offset + index] = 1.0
        data_kinds[index] = int(kind)
    kinds, _, _ = _analyze_program(program)
    offset = len(program.input_kinds)
    for node_index, node in enumerate(program.nodes, start=offset):
        position_by_name[node.name] = node_index
        mask[node_index] = True
        instruction_op = _INSTRUCTION_BY_ALGEBRA[node.op]
        instructions[node_index, int(instruction_op)] = 1.0
        instructions[node_index, schema.kind_offset + _kind_feature(kinds[node.name])] = 1.0
        left = position_by_name[node.inputs[0]]
        instructions[node_index, schema.left_reference_offset + left] = 1.0
        if len(node.inputs) == 2:
            right = position_by_name[node.inputs[1]]
            instructions[node_index, schema.right_reference_offset + right] = 1.0
    return instructions, mask, data_kinds


def _candidate_data(
    program: ArenaProgramSpec,
    max_inputs: int,
    vector_dimension: int,
    seed: int,
    attempt: int,
) -> tuple[Tensor, Tensor]:
    data = torch.zeros((max_inputs, vector_dimension), dtype=torch.float32)
    mask = torch.zeros(max_inputs, dtype=torch.bool)
    for input_index, kind in enumerate(program.input_kinds):
        mask[input_index] = True
        components = 1 if kind is ValueKind.SCALAR else vector_dimension
        for component in range(components):
            data[input_index, component] = _stable_uniform(
                seed,
                program.split.value,
                program.graph_hash,
                attempt,
                input_index,
                component,
            )
    return data, mask


def _execute_score(
    program: ArenaProgramSpec, data: Tensor, vector_dimension: int
) -> float:
    values: dict[str, Tensor] = {}
    for index, (name, kind) in enumerate(
        zip(program.input_names, program.input_kinds, strict=True)
    ):
        values[name] = data[index, :1] if kind is ValueKind.SCALAR else data[index, :vector_dimension]
    for node in program.nodes:
        arguments = tuple(values[source] for source in node.inputs)
        if node.op is AlgebraOp.ADD:
            output = arguments[0] + arguments[1]
        elif node.op is AlgebraOp.MULTIPLY:
            output = arguments[0] * arguments[1]
        elif node.op is AlgebraOp.SIGMOID:
            output = torch.sigmoid(arguments[0])
        elif node.op is AlgebraOp.TANH:
            output = torch.tanh(arguments[0])
        else:
            raise AssertionError(f"unhandled PrimitiveArena op {node.op.value}")
        values[node.name] = output
    result = float(values[program.output].mean().item())
    if not math.isfinite(result):
        raise RuntimeError("PrimitiveArena algebra produced a non-finite score")
    return result


def _validate_tensor_contract(
    sample: Mapping[str, Tensor], schema: InstructionSchema, vector_dimension: int
) -> None:
    expected = {
        "data": ((schema.max_inputs, vector_dimension), torch.float32),
        "data_mask": ((schema.max_inputs,), torch.bool),
        "data_kind": ((schema.max_inputs,), torch.long),
        "instructions": ((schema.max_steps, schema.width), torch.float32),
        "instruction_mask": ((schema.max_steps,), torch.bool),
        "target": ((), torch.long),
    }
    for name, (shape, dtype) in expected.items():
        tensor = sample[name]
        if tuple(tensor.shape) != shape or tensor.dtype is not dtype:
            raise ArenaCorruptionError(f"{name} violates the arena tensor contract")
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise ArenaCorruptionError(f"{name} contains non-finite values")
    if int(sample["target"].item()) not in (0, 1):
        raise ArenaCorruptionError("arena classification target must be binary")
    valid_kind_codes = {int(item) for item in ValueKind}
    actual_codes = {int(item) for item in sample["data_kind"].tolist()}
    if not actual_codes <= valid_kind_codes:
        raise ArenaCorruptionError("data_kind contains an unknown type code")


def _reference_programs() -> tuple[ArenaProgramSpec, ...]:
    scalar = ValueKind.SCALAR
    vector = ValueKind.VECTOR
    train = ArenaSplit.TRAIN_DISCOVERY
    composition = ArenaSplit.HELD_OUT_COMPOSITION
    depth = ArenaSplit.HELD_OUT_DEPTH

    return (
        _program("scalar_add", train, (scalar, scalar), (_n("out", AlgebraOp.ADD, "x0", "x1"),), 0.0),
        _program(
            "scalar_multiply",
            train,
            (scalar, scalar),
            (_n("out", AlgebraOp.MULTIPLY, "x0", "x1"),),
            0.0,
        ),
        _program("scalar_sigmoid", train, (scalar,), (_n("out", AlgebraOp.SIGMOID, "x0"),), 0.5),
        _program("scalar_tanh", train, (scalar,), (_n("out", AlgebraOp.TANH, "x0"),), 0.0),
        _program(
            "scalar_tanh_add",
            train,
            (scalar, scalar),
            (
                _n("sum_value", AlgebraOp.ADD, "x0", "x1"),
                _n("out", AlgebraOp.TANH, "sum_value"),
            ),
            0.0,
        ),
        _program(
            "scalar_sigmoid_product",
            train,
            (scalar, scalar),
            (
                _n("product", AlgebraOp.MULTIPLY, "x0", "x1"),
                _n("out", AlgebraOp.SIGMOID, "product"),
            ),
            0.5,
        ),
        _program("vector_add", train, (vector, vector), (_n("out", AlgebraOp.ADD, "x0", "x1"),), 0.0),
        _program(
            "vector_multiply",
            train,
            (vector, vector),
            (_n("out", AlgebraOp.MULTIPLY, "x0", "x1"),),
            0.0,
        ),
        _program(
            "vector_mixed_unary",
            train,
            (vector, vector),
            (
                _n("left", AlgebraOp.SIGMOID, "x0"),
                _n("right", AlgebraOp.TANH, "x1"),
                _n("out", AlgebraOp.MULTIPLY, "left", "right"),
            ),
            0.0,
        ),
        _program(
            "vector_depth_three",
            train,
            (vector, vector, vector),
            (
                _n("product", AlgebraOp.MULTIPLY, "x0", "x1"),
                _n("mixed", AlgebraOp.ADD, "product", "x2"),
                _n("out", AlgebraOp.TANH, "mixed"),
            ),
            0.0,
        ),
        _program(
            "scalar_add_unaries",
            composition,
            (scalar, scalar),
            (
                _n("left", AlgebraOp.SIGMOID, "x0"),
                _n("right", AlgebraOp.TANH, "x1"),
                _n("out", AlgebraOp.ADD, "left", "right"),
            ),
            0.5,
        ),
        _program(
            "scalar_product_of_composition",
            composition,
            (scalar, scalar, scalar),
            (
                _n("sum_value", AlgebraOp.ADD, "x0", "x1"),
                _n("left", AlgebraOp.TANH, "sum_value"),
                _n("right", AlgebraOp.SIGMOID, "x2"),
                _n("out", AlgebraOp.MULTIPLY, "left", "right"),
            ),
            0.0,
        ),
        _program(
            "scalar_add_product_tanh",
            composition,
            (scalar, scalar, scalar),
            (
                _n("product", AlgebraOp.MULTIPLY, "x0", "x1"),
                _n("bounded", AlgebraOp.TANH, "x2"),
                _n("out", AlgebraOp.ADD, "product", "bounded"),
            ),
            0.0,
        ),
        _program(
            "vector_sigmoid_composition",
            composition,
            (vector, vector, vector),
            (
                _n("product", AlgebraOp.MULTIPLY, "x0", "x1"),
                _n("sum_value", AlgebraOp.ADD, "product", "x2"),
                _n("out", AlgebraOp.SIGMOID, "sum_value"),
            ),
            0.5,
        ),
        _program(
            "vector_tanh_composition",
            composition,
            (vector, vector, vector),
            (
                _n("sum_value", AlgebraOp.ADD, "x0", "x1"),
                _n("product", AlgebraOp.MULTIPLY, "sum_value", "x2"),
                _n("out", AlgebraOp.TANH, "product"),
            ),
            0.0,
        ),
        _program(
            "vector_add_nested_product",
            composition,
            (vector, vector, vector),
            (
                _n("left", AlgebraOp.TANH, "x0"),
                _n("gate", AlgebraOp.SIGMOID, "x1"),
                _n("right", AlgebraOp.MULTIPLY, "gate", "x2"),
                _n("out", AlgebraOp.ADD, "left", "right"),
            ),
            0.0,
        ),
        _program(
            "scalar_depth_four_a",
            depth,
            (scalar, scalar, scalar),
            (
                _n("gate", AlgebraOp.SIGMOID, "x0"),
                _n("product", AlgebraOp.MULTIPLY, "gate", "x1"),
                _n("sum_value", AlgebraOp.ADD, "product", "x2"),
                _n("out", AlgebraOp.TANH, "sum_value"),
            ),
            0.0,
        ),
        _program(
            "scalar_depth_four_b",
            depth,
            (scalar, scalar, scalar),
            (
                _n("sum_left", AlgebraOp.ADD, "x0", "x1"),
                _n("bounded", AlgebraOp.TANH, "sum_left"),
                _n("sum_right", AlgebraOp.ADD, "x1", "x2"),
                _n("product", AlgebraOp.MULTIPLY, "bounded", "sum_right"),
                _n("out", AlgebraOp.SIGMOID, "product"),
            ),
            0.5,
        ),
        _program(
            "vector_depth_five_a",
            depth,
            (vector, vector, vector),
            (
                _n("sum_value", AlgebraOp.ADD, "x0", "x1"),
                _n("gate", AlgebraOp.SIGMOID, "sum_value"),
                _n("product", AlgebraOp.MULTIPLY, "gate", "x2"),
                _n("mixed", AlgebraOp.ADD, "product", "x1"),
                _n("out", AlgebraOp.TANH, "mixed"),
            ),
            0.0,
        ),
        _program(
            "vector_depth_five_b",
            depth,
            (vector, vector, vector),
            (
                _n("sum_value", AlgebraOp.ADD, "x0", "x1"),
                _n("product", AlgebraOp.MULTIPLY, "sum_value", "x2"),
                _n("bounded", AlgebraOp.TANH, "product"),
                _n("mixed", AlgebraOp.ADD, "bounded", "x0"),
                _n("out", AlgebraOp.SIGMOID, "mixed"),
            ),
            0.5,
        ),
    )


def _program(
    name: str,
    split: ArenaSplit,
    input_kinds: tuple[ValueKind, ...],
    nodes: tuple[ArenaNode, ...],
    threshold: float,
) -> ArenaProgramSpec:
    return ArenaProgramSpec(name, split, input_kinds, nodes, nodes[-1].name, threshold)


def _n(name: str, op: AlgebraOp, *inputs: str) -> ArenaNode:
    return ArenaNode(name, op, tuple(inputs))


def _kind_feature(kind: ValueKind) -> int:
    if kind is ValueKind.SCALAR:
        return 0
    if kind is ValueKind.VECTOR:
        return 1
    raise ValueError("padding is not an executable value kind")


def _depth_range(programs: tuple[ArenaProgramSpec, ...]) -> tuple[int, int]:
    depths = tuple(program.depth for program in programs)
    return min(depths), max(depths)


def _stable_uniform(*parts: object) -> float:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    unit = (integer + 0.5) / float(1 << 64)
    return 4.0 * unit - 2.0


def _sample_hash(sample: Mapping[str, Tensor], dataset_hash: str, graph_hash: str) -> str:
    digest = hashlib.sha256()
    digest.update(dataset_hash.encode("ascii"))
    digest.update(graph_hash.encode("ascii"))
    for name in sorted(sample):
        tensor = sample[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        raw: bytes = tensor.numpy().tobytes()
        digest.update(raw)
    return digest.hexdigest()


def _canonical_json(payload: object) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "DEFAULT_GENERATION_SEED",
    "ArenaAudit",
    "ArenaCorruptionError",
    "ArenaProgramSpec",
    "ArenaSampleMetadata",
    "ArenaSplit",
    "InstructionSchema",
    "PrimitiveArena",
    "PrimitiveArenaDataset",
    "ProgramBlueprint",
    "ValueKind",
]
