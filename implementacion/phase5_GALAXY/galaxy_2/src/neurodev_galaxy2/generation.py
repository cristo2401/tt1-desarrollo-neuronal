"""Type-directed, human-motif-free construction of physical R2 programs."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import torch

from .contracts import JsonValue, ProposalProbability, SearchStratum
from .r2_api import (
    BATCH_SYMBOL,
    MODEL_DIMENSION,
    TOKEN_COUNT,
    Axis,
    DType,
    InitKind,
    Layout,
    Node,
    Op,
    ParameterSpec,
    Program,
    StateSlotSpec,
    TensorType,
    attrs,
)

WIDTHS: Final = (4, 8, 12, 16, 24, 32, 48)
CONSTANTS: Final = (-1.0, -0.5, 0.0, 0.5, 1.0)


class GeneKind(StrEnum):
    IDENTITY = "IDENTITY"
    RELU = "RELU"
    GELU = "GELU"
    TANH = "TANH"
    SIGMOID = "SIGMOID"
    SHIFT = "SHIFT"
    ADD_INPUT = "ADD_INPUT"
    SUBTRACT_INPUT = "SUBTRACT_INPUT"
    MULTIPLY_INPUT = "MULTIPLY_INPUT"
    ADD_STATE = "ADD_STATE"
    MULTIPLY_STATE = "MULTIPLY_STATE"
    LINEAR = "LINEAR"
    ADD_SKIP = "ADD_SKIP"
    MULTIPLY_SKIP = "MULTIPLY_SKIP"
    GLOBAL_MEAN = "GLOBAL_MEAN"
    GLOBAL_MAX = "GLOBAL_MAX"
    SHIFT_Y = "SHIFT_Y"
    WRITE_STATE = "WRITE_STATE"
    PAIR_DOT = "PAIR_DOT"
    PAIR_NORMALIZE = "PAIR_NORMALIZE"
    PAIR_APPLY = "PAIR_APPLY"


@dataclass(frozen=True, slots=True)
class Gene:
    kind: GeneKind
    value: int | float = 0

    def __post_init__(self) -> None:
        if self.kind is GeneKind.SHIFT and self.value not in {-2, -1, 1, 2}:
            raise ValueError("SHIFT gene has an invalid offset")
        if self.kind is GeneKind.SHIFT_Y and self.value not in {-1, 1}:
            raise ValueError("SHIFT_Y requires a vertical unit offset")
        if self.kind is GeneKind.LINEAR and self.value not in WIDTHS:
            raise ValueError("LINEAR gene has an invalid width")
        if self.kind in {
            GeneKind.ADD_SKIP,
            GeneKind.MULTIPLY_SKIP,
            GeneKind.PAIR_DOT,
        } and self.value not in {
            1,
            2,
            3,
            4,
        }:
            raise ValueError("skip gene has an invalid back-reference")
        if (
            self.kind
            not in {
                GeneKind.SHIFT,
                GeneKind.LINEAR,
                GeneKind.ADD_SKIP,
                GeneKind.MULTIPLY_SKIP,
                GeneKind.PAIR_DOT,
                GeneKind.SHIFT_Y,
            }
            and self.value != 0
        ):
            raise ValueError(f"{self.kind.value} does not use an attribute")

    def to_dict(self) -> dict[str, JsonValue]:
        return {"kind": self.kind.value, "value": self.value}

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Gene:
        if set(payload) != {"kind", "value"}:
            raise ValueError("invalid gene payload")
        value = payload["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("gene value must be numeric")
        return cls(GeneKind(str(payload["kind"])), value)


@dataclass(frozen=True, slots=True)
class ProgramGenome:
    layout: Layout
    stratum: SearchStratum
    genes: tuple[Gene, ...]

    def __post_init__(self) -> None:
        if not self.genes:
            raise ValueError("a genome requires at least one gene")
        if len(self.genes) > 16:
            raise ValueError("genomes are bounded to 16 genes")
        if self.stratum is SearchStratum.STATELESS and any(
            gene.kind in {GeneKind.ADD_STATE, GeneKind.MULTIPLY_STATE, GeneKind.WRITE_STATE}
            for gene in self.genes
        ):
            raise ValueError("stateless genomes cannot read state")

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "layout": self.layout.value,
            "stratum": self.stratum.value,
            "genes": [gene.to_dict() for gene in self.genes],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ProgramGenome:
        if set(payload) != {"layout", "stratum", "genes"}:
            raise ValueError("invalid program genome payload")
        genes = payload["genes"]
        if not isinstance(genes, list):
            raise TypeError("genome genes must be a list")
        parsed: list[Gene] = []
        for item in genes:
            if not isinstance(item, dict) or not all(isinstance(key, str) for key in item):
                raise TypeError("gene must be an object")
            parsed.append(Gene.from_dict(item))
        return cls(
            Layout(str(payload["layout"])), SearchStratum(str(payload["stratum"])), tuple(parsed)
        )

    def to_program(self, *, name: str = "candidate") -> Program:
        carrier = carrier_type(self.layout)
        nodes: list[Node] = [Node("input", Op.INPUT)]
        parameters: list[ParameterSpec] = []
        states: list[StateSlotSpec] = []
        current = "input"
        history = ["input"]
        state_broadcast: str | None = None
        pair_register: str | None = None
        write_indices = [
            i for i, gene in enumerate(self.genes) if gene.kind is GeneKind.WRITE_STATE
        ]
        if self.stratum is SearchStratum.CROSS_CALL_STATE:
            state_type = TensorType(
                DType.FLOAT32,
                (BATCH_SYMBOL, MODEL_DIMENSION),
                (Axis.BATCH, Axis.CHANNEL),
            )
            states.append(StateSlotSpec("episodic_state", state_type))
            nodes.extend(
                (
                    Node("state_read", Op.STATE_READ, attrs=attrs(slot="episodic_state")),
                    Node(
                        "state_unsqueeze",
                        Op.UNSQUEEZE,
                        ("state_read",),
                        attrs=attrs(axis=1, axis_name=Axis.TOKEN.value),
                    ),
                    Node(
                        "state_broadcast",
                        Op.BROADCAST_TO,
                        ("state_unsqueeze",),
                        attrs=attrs(
                            shape=(BATCH_SYMBOL, TOKEN_COUNT, MODEL_DIMENSION),
                            axes=(Axis.BATCH.value, Axis.TOKEN.value, Axis.CHANNEL.value),
                        ),
                    ),
                    Node(
                        "state_carrier",
                        Op.LAYOUT_CAST,
                        ("state_broadcast",),
                        attrs=attrs(
                            layout=self.layout.value,
                            causal=self.layout is Layout.SEQUENCE,
                            masked=True,
                        ),
                    ),
                )
            )
            state_broadcast = "state_carrier"
        for index, gene in enumerate(self.genes):
            output = f"g{index:02d}"
            if gene.kind in _UNARY:
                nodes.append(Node(output, _UNARY[gene.kind], (current,)))
            elif gene.kind is GeneKind.IDENTITY:
                nodes.append(Node(output, Op.IDENTITY, (current,)))
            elif gene.kind is GeneKind.SHIFT:
                shift = int(gene.value)
                if self.layout is Layout.SEQUENCE:
                    nodes.append(
                        Node(output, Op.SHIFT, (current,), attrs=attrs(dt=-abs(shift), dx=0, dy=0))
                    )
                elif self.layout is Layout.GRID:
                    bounded = -1 if shift < 0 else 1
                    nodes.append(
                        Node(output, Op.SHIFT, (current,), attrs=attrs(dt=0, dx=bounded, dy=0))
                    )
                else:
                    nodes.append(Node(output, Op.IDENTITY, (current,)))
            elif gene.kind is GeneKind.SHIFT_Y:
                if self.layout is not Layout.GRID:
                    raise ValueError("vertical shifts require GRID")
                nodes.append(
                    Node(output, Op.SHIFT, (current,), attrs=attrs(dt=0, dx=0, dy=int(gene.value)))
                )
            elif gene.kind is GeneKind.WRITE_STATE:
                if state_broadcast is None:
                    raise ValueError("state write requires an allocated state slot")
                # The last explicit write wins; no automatic recurrent equation.
                # Reduction is the declared carrier-to-vector state interface.
                if index == write_indices[-1]:
                    pooled = f"state_pool_{index:02d}"
                    nodes.append(
                        Node(
                            pooled,
                            Op.REDUCE_MEAN,
                            (current,),
                            attrs=attrs(axes=(1,), keepdim=False),
                        )
                    )
                    nodes.append(
                        Node(
                            f"state_write_{index:02d}",
                            Op.STATE_WRITE,
                            (pooled,),
                            attrs=attrs(slot="episodic_state"),
                        )
                    )
                nodes.append(Node(output, Op.IDENTITY, (current,)))
            elif gene.kind is GeneKind.PAIR_DOT:
                if self.layout is Layout.SEQUENCE:
                    raise ValueError("unmasked pair interaction is forbidden for SEQUENCE")
                source = history[max(0, len(history) - 1 - int(gene.value))]
                key = f"key_{index:02d}"
                transposed = f"transpose_{index:02d}"
                pair_register = f"pair_{index:02d}"
                nodes.extend(
                    (
                        Node(
                            key,
                            Op.RESHAPE,
                            (source,),
                            attrs=attrs(
                                shape=(BATCH_SYMBOL, TOKEN_COUNT, MODEL_DIMENSION),
                                axes=(Axis.BATCH.value, Axis.KEY.value, Axis.CHANNEL.value),
                            ),
                        ),
                        Node(transposed, Op.PERMUTE, (key,), attrs=attrs(order=(0, 2, 1))),
                        Node(pair_register, Op.MATMUL, (current, transposed)),
                        Node(output, Op.IDENTITY, (current,)),
                    )
                )
            elif gene.kind is GeneKind.PAIR_NORMALIZE:
                if pair_register is None:
                    raise ValueError("pair normalization requires an earlier pair product")
                maximum, expanded, centered, exponential, total, denominator = (
                    f"pair_{label}_{index:02d}"
                    for label in ("max", "max_b", "center", "exp", "sum", "sum_b")
                )
                shape = (BATCH_SYMBOL, TOKEN_COUNT, TOKEN_COUNT)
                axes = (Axis.BATCH.value, Axis.TOKEN.value, Axis.KEY.value)
                normalized = f"pair_normalized_{index:02d}"
                nodes.extend(
                    (
                        Node(
                            maximum,
                            Op.REDUCE_MAX,
                            (pair_register,),
                            attrs=attrs(axes=(2,), keepdim=True),
                        ),
                        Node(
                            expanded,
                            Op.BROADCAST_TO,
                            (maximum,),
                            attrs=attrs(shape=shape, axes=axes),
                        ),
                        Node(centered, Op.SUBTRACT, (pair_register, expanded)),
                        Node(exponential, Op.EXP, (centered,)),
                        Node(
                            total,
                            Op.REDUCE_SUM,
                            (exponential,),
                            attrs=attrs(axes=(2,), keepdim=True),
                        ),
                        Node(
                            denominator,
                            Op.BROADCAST_TO,
                            (total,),
                            attrs=attrs(shape=shape, axes=axes),
                        ),
                        Node(
                            normalized,
                            Op.DIVIDE_SAFE,
                            (exponential, denominator),
                            attrs=attrs(epsilon=1e-6),
                        ),
                        Node(output, Op.IDENTITY, (current,)),
                    )
                )
                pair_register = normalized
            elif gene.kind is GeneKind.PAIR_APPLY:
                if pair_register is None:
                    raise ValueError("pair application requires an earlier pair product")
                nodes.append(Node(output, Op.MATMUL, (pair_register, current)))
            elif gene.kind in _INPUT_BINARY:
                nodes.append(Node(output, _INPUT_BINARY[gene.kind], (current, "input")))
            elif gene.kind in {GeneKind.ADD_STATE, GeneKind.MULTIPLY_STATE}:
                if state_broadcast is None:
                    raise ValueError("state gene used without a state slot")
                op = Op.ADD if gene.kind is GeneKind.ADD_STATE else Op.MULTIPLY
                nodes.append(Node(output, op, (current, state_broadcast)))
            elif gene.kind is GeneKind.LINEAR:
                width = int(gene.value)
                down_name = f"weight_down_{index:02d}"
                up_name = f"weight_up_{index:02d}"
                down_node = f"parameter_down_{index:02d}"
                up_node = f"parameter_up_{index:02d}"
                hidden = f"hidden_{index:02d}"
                parameters.append(
                    ParameterSpec(
                        down_name,
                        TensorType(
                            DType.FLOAT32,
                            (MODEL_DIMENSION, width),
                            (Axis.CHANNEL, Axis.FEATURE),
                        ),
                        init=InitKind.XAVIER_UNIFORM,
                    ),
                )
                parameters.append(
                    ParameterSpec(
                        up_name,
                        TensorType(
                            DType.FLOAT32,
                            (width, MODEL_DIMENSION),
                            (Axis.FEATURE, Axis.CHANNEL),
                        ),
                        init=InitKind.XAVIER_UNIFORM,
                    ),
                )
                nodes.extend(
                    (
                        Node(down_node, Op.PARAMETER, attrs=attrs(parameter=down_name)),
                        Node(hidden, Op.MATMUL, (current, down_node)),
                        Node(up_node, Op.PARAMETER, attrs=attrs(parameter=up_name)),
                        Node(output, Op.MATMUL, (hidden, up_node)),
                    )
                )
            elif gene.kind in {GeneKind.ADD_SKIP, GeneKind.MULTIPLY_SKIP}:
                distance = max(1, int(gene.value))
                source = history[max(0, len(history) - 1 - distance)]
                op = Op.ADD if gene.kind is GeneKind.ADD_SKIP else Op.MULTIPLY
                nodes.append(Node(output, op, (current, source)))
            elif gene.kind in {GeneKind.GLOBAL_MEAN, GeneKind.GLOBAL_MAX}:
                if self.layout is Layout.SEQUENCE:
                    raise ValueError("non-causal global reduction is forbidden for SEQUENCE")
                reduced = f"global_reduce_{index:02d}"
                unsqueezed = f"global_unsqueeze_{index:02d}"
                broadcast = f"global_broadcast_{index:02d}"
                reduction = Op.REDUCE_MEAN if gene.kind is GeneKind.GLOBAL_MEAN else Op.REDUCE_MAX
                nodes.extend(
                    (
                        Node(reduced, reduction, (current,), attrs=attrs(axes=(1,), keepdim=False)),
                        Node(
                            unsqueezed,
                            Op.UNSQUEEZE,
                            (reduced,),
                            attrs=attrs(axis=1, axis_name=Axis.TOKEN.value),
                        ),
                        Node(
                            broadcast,
                            Op.BROADCAST_TO,
                            (unsqueezed,),
                            attrs=attrs(
                                shape=(BATCH_SYMBOL, TOKEN_COUNT, MODEL_DIMENSION),
                                axes=(
                                    Axis.BATCH.value,
                                    Axis.TOKEN.value,
                                    Axis.CHANNEL.value,
                                ),
                            ),
                        ),
                        Node(
                            output,
                            Op.LAYOUT_CAST,
                            (broadcast,),
                            attrs=attrs(layout=self.layout.value, causal=False, masked=True),
                        ),
                    )
                )
            else:  # pragma: no cover - exhaustive enum guard
                raise AssertionError(gene.kind)
            current = output
            history.append(output)
        return Program(
            name,
            self.layout,
            carrier,
            tuple(nodes),
            current,
            tuple(parameters),
            tuple(states),
        )


@dataclass(frozen=True, slots=True)
class MutationTrace:
    family: str
    index: int
    before: Gene | None
    after: Gene | None
    probability: ProposalProbability

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "family": self.family,
            "index": self.index,
            "before": None if self.before is None else self.before.to_dict(),
            "after": None if self.after is None else self.after.to_dict(),
            "probability": self.probability.to_dict(),
        }


def carrier_type(layout: Layout) -> TensorType:
    return TensorType(
        DType.FLOAT32,
        (BATCH_SYMBOL, TOKEN_COUNT, MODEL_DIMENSION),
        (Axis.BATCH, Axis.TOKEN, Axis.CHANNEL),
        layout=layout,
        causal=layout is Layout.SEQUENCE,
        masked=True,
    )


def random_genome(
    generator: torch.Generator,
    *,
    layout: Layout,
    stratum: SearchStratum,
    maximum_genes: int = 8,
) -> ProgramGenome:
    if maximum_genes < 1 or maximum_genes > 16:
        raise ValueError("maximum_genes must be in [1, 16]")
    count = 1 + _randint(generator, maximum_genes)
    kinds = _allowed_kinds(stratum, layout)
    genes: list[Gene] = []
    for _ in range(count):
        genes.append(_random_gene(generator, _prefix_kinds(kinds, genes)))
    return ProgramGenome(layout, stratum, tuple(genes))


def random_genome_probability(genome: ProgramGenome, *, maximum_genes: int = 8) -> float:
    """Exact probability mass of ``random_genome`` for an observed serialized genome."""

    if maximum_genes < 1 or maximum_genes > 16 or len(genome.genes) > maximum_genes:
        raise ValueError("genome is outside the requested random generation support")
    kinds = _allowed_kinds(genome.stratum, genome.layout)
    probability = 1.0 / maximum_genes
    prefix = []
    for gene in genome.genes:
        available = _prefix_kinds(kinds, prefix)
        if gene.kind not in available:
            return 0.0
        probability *= (1.0 / len(available)) * _gene_attribute_probability(gene)
        prefix.append(gene)
    return probability


def mutate_genome(
    parent: ProgramGenome,
    generator: torch.Generator,
) -> tuple[ProgramGenome, MutationTrace]:
    families = ["INSERT", "DELETE", "REPLACE", "ATTRIBUTE"]
    if len(parent.genes) == 1:
        families.remove("DELETE")
    if len(parent.genes) == 16:
        families.remove("INSERT")
    # Deletion receives twice the mass of insertion when both are legal.
    weights = torch.tensor([2.0 if item == "DELETE" else 1.0 for item in families])
    family_index = int(torch.multinomial(weights, 1, generator=generator).item())
    family = families[family_index]
    family_probability = float((weights[family_index] / weights.sum()).item())
    kinds = _allowed_kinds(parent.stratum, parent.layout)
    genes = list(parent.genes)
    before: Gene | None = None
    after: Gene | None = None
    if family == "INSERT":
        index = _randint(generator, len(genes) + 1)
        after = _random_gene(generator, kinds)
        genes.insert(index, after)
        input_probability = 1.0 / (len(parent.genes) + 1)
        opcode_probability = 1.0 / len(kinds)
        attribute_probability = _gene_attribute_probability(after)
    elif family == "DELETE":
        index = _randint(generator, len(genes))
        before = genes.pop(index)
        input_probability = 1.0 / len(parent.genes)
        opcode_probability = 1.0
        attribute_probability = 1.0
    elif family == "REPLACE":
        index = _randint(generator, len(genes))
        before = genes[index]
        after = _random_gene(generator, kinds)
        genes[index] = after
        input_probability = 1.0 / len(parent.genes)
        opcode_probability = 1.0 / len(kinds)
        attribute_probability = _gene_attribute_probability(after)
    else:
        mutable = [
            index
            for index, gene in enumerate(genes)
            if gene.kind
            in {
                GeneKind.SHIFT,
                GeneKind.LINEAR,
                GeneKind.ADD_SKIP,
                GeneKind.MULTIPLY_SKIP,
            }
        ]
        if not mutable:
            index = _randint(generator, len(genes))
            before = genes[index]
            after = _random_gene(generator, kinds)
            genes[index] = after
            opcode_probability = 1.0 / len(kinds)
            input_probability = 1.0 / len(parent.genes)
            attribute_probability = _gene_attribute_probability(after)
        else:
            chosen = _randint(generator, len(mutable))
            index = mutable[chosen]
            before = genes[index]
            if before.kind is GeneKind.SHIFT:
                options: tuple[int, ...] = (-2, -1, 1, 2)
            elif before.kind is GeneKind.LINEAR:
                options = WIDTHS
            else:
                options = (1, 2, 3, 4)
            after = Gene(before.kind, options[_randint(generator, len(options))])
            genes[index] = after
            opcode_probability = 1.0
            input_probability = 1.0 / len(mutable)
            attribute_probability = 1.0 / len(options)
    probability = ProposalProbability(
        parent=1.0,
        mutation_family=family_probability,
        opcode=opcode_probability,
        inputs=input_probability,
        attributes=attribute_probability,
    )
    return ProgramGenome(parent.layout, parent.stratum, tuple(genes)), MutationTrace(
        family,
        index,
        before,
        after,
        probability,
    )


def enumerated_genome(index: int, *, layout: Layout, stratum: SearchStratum) -> ProgramGenome:
    if index < 0:
        raise ValueError("enumeration index cannot be negative")
    atoms = _enumeration_atoms(stratum, layout)
    depth = 1
    remaining = index
    block = len(atoms)
    while remaining >= block**depth:
        remaining -= block**depth
        depth += 1
        if depth > 16:
            raise IndexError("enumeration exceeded the bounded genome space")
    genes: list[Gene] = []
    for _ in range(depth):
        gene = atoms[remaining % block]
        remaining //= block
        genes.append(gene)
    return ProgramGenome(layout, stratum, tuple(genes))


_UNARY: Final = {
    GeneKind.RELU: Op.RELU,
    GeneKind.GELU: Op.GELU,
    GeneKind.TANH: Op.TANH,
    GeneKind.SIGMOID: Op.SIGMOID,
}
_INPUT_BINARY: Final = {
    GeneKind.ADD_INPUT: Op.ADD,
    GeneKind.SUBTRACT_INPUT: Op.SUBTRACT,
    GeneKind.MULTIPLY_INPUT: Op.MULTIPLY,
}


def _allowed_kinds(stratum: SearchStratum, layout: Layout) -> tuple[GeneKind, ...]:
    base = tuple(
        item
        for item in GeneKind
        if item not in {GeneKind.ADD_STATE, GeneKind.MULTIPLY_STATE, GeneKind.WRITE_STATE}
        and not (item is GeneKind.SHIFT_Y and layout is not Layout.GRID)
        and not (
            layout is Layout.SEQUENCE
            and item
            in {
                GeneKind.GLOBAL_MEAN,
                GeneKind.GLOBAL_MAX,
                GeneKind.PAIR_DOT,
                GeneKind.PAIR_NORMALIZE,
                GeneKind.PAIR_APPLY,
            }
        )
    )
    if stratum is SearchStratum.CROSS_CALL_STATE:
        return base + (GeneKind.ADD_STATE, GeneKind.MULTIPLY_STATE, GeneKind.WRITE_STATE)
    return base


def _prefix_kinds(kinds, genes):
    if any(gene.kind is GeneKind.PAIR_DOT for gene in genes):
        return kinds
    return tuple(
        kind for kind in kinds if kind not in {GeneKind.PAIR_NORMALIZE, GeneKind.PAIR_APPLY}
    )


def _random_gene(generator: torch.Generator, kinds: tuple[GeneKind, ...]) -> Gene:
    kind = kinds[_randint(generator, len(kinds))]
    value: int | float
    if kind is GeneKind.SHIFT:
        value = (-2, -1, 1, 2)[_randint(generator, 4)]
    elif kind is GeneKind.SHIFT_Y:
        value = (-1, 1)[_randint(generator, 2)]
    elif kind is GeneKind.LINEAR:
        value = WIDTHS[_randint(generator, len(WIDTHS))]
    elif kind in {GeneKind.ADD_SKIP, GeneKind.MULTIPLY_SKIP, GeneKind.PAIR_DOT}:
        value = (1, 2, 3, 4)[_randint(generator, 4)]
    else:
        value = 0
    return Gene(kind, value)


def _gene_attribute_probability(gene: Gene) -> float:
    if gene.kind is GeneKind.SHIFT:
        return 0.25
    if gene.kind is GeneKind.SHIFT_Y:
        return 0.5
    if gene.kind is GeneKind.LINEAR:
        return 1.0 / len(WIDTHS)
    if gene.kind in {GeneKind.ADD_SKIP, GeneKind.MULTIPLY_SKIP, GeneKind.PAIR_DOT}:
        return 0.25
    return 1.0


def _enumeration_atoms(stratum: SearchStratum, layout: Layout) -> tuple[Gene, ...]:
    atoms: list[Gene] = []
    for kind in _allowed_kinds(stratum, layout):
        if kind is GeneKind.SHIFT:
            atoms.extend(Gene(kind, value) for value in (-2, -1, 1, 2))
        elif kind is GeneKind.SHIFT_Y:
            atoms.extend(Gene(kind, value) for value in (-1, 1))
        elif kind is GeneKind.LINEAR:
            atoms.extend(Gene(kind, value) for value in WIDTHS)
        elif kind in {GeneKind.ADD_SKIP, GeneKind.MULTIPLY_SKIP, GeneKind.PAIR_DOT}:
            atoms.extend(Gene(kind, value) for value in (1, 2, 3, 4))
        else:
            atoms.append(Gene(kind, 0))
    return tuple(atoms)


def _randint(generator: torch.Generator, upper: int) -> int:
    if upper < 1:
        raise ValueError("upper bound must be positive")
    return int(torch.randint(upper, (), generator=generator).item())
