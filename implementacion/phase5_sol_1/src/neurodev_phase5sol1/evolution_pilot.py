"""SOL.1-C mechanistic evolution pilot over the closed RegulatoryDNA language.

This module deliberately stops at a capability pilot.  It provides paired, auditable
candidate-versus-parent evaluations, exact branch selection/rollback, a Pareto archive,
frozen inference, and fresh-body recovery.  It does not execute a campaign on import and
does not make equal-compute or superiority claims.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Final, Self, TypeAlias, cast

import numpy as np
import torch
from neurodev_phase5sol.primitives import (
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)
from torch import Tensor, nn
from torch.nn import functional

from .arena import (
    ArenaLayout,
    Capability,
    CapabilityArena,
    CapabilityDataset,
    DiscoverySplit,
)
from .contracts import canonical_coords
from .curriculum import CheckpointableBatchStream, StageDataset
from .genome import LearnedGenome
from .phenotype import FreshPhenotype, GenomePhenotypeOrganism, ImplantationPlan
from .regulatory_dna import (
    ArchiveEntry,
    DNACommitAudit,
    DNAMutation,
    PairedDNAEvidence,
    ParetoDNAArchive,
    RegulatoryDNA,
    RegulatoryDNAEngine,
    behavioral_signature,
    enumerate_single_mutations,
)
from .transactions import RNGSnapshot, capture_rng_state, restore_rng_state, state_sha256

EVOLUTION_PILOT_SCHEMA: Final = "phase5-sol1-c-evolution-pilot-v1"
EVOLUTION_PAIR_SCHEMA: Final = "phase5-sol1-c-paired-mutation-v1"
PHASE_NAME: Final = "5-SOL.1-C-EVOLUTION-PILOT"
EXPERIMENT_SCOPE: Final = "MECHANISTIC_EVOLUTION_PILOT"

JsonScalar: TypeAlias = None | bool | int | float | str
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]

_STAGE_CAPABILITIES: Final = (
    (Capability.VALUE_COPY, Capability.LOCAL_1D),
    (Capability.LOCAL_2D, Capability.DISTANT_BINDING),
    (Capability.DELAYED_MEMORY, Capability.DEEP_RESIDUAL),
    (Capability.SCALE_SHIFT, Capability.MIXED_ROUTING),
)


class EvolutionCondition(StrEnum):
    REFERENCE_FIXED = "REFERENCE_FIXED"
    EVOLVED = "EVOLVED"
    SHUFFLED_MATCHED = "SHUFFLED_MATCHED"
    RANDOM_SAFE = "RANDOM_SAFE"
    NO_MUTATION_SHAM = "NO_MUTATION_SHAM"


@dataclass(frozen=True, slots=True)
class EvolutionPilotConfig:
    """Frozen pilot settings; :meth:`canonical` only declares, never launches, work."""

    generations: int = 16
    pairs_per_capability: int = 24
    batch_size: int = 32
    updates_per_evaluation: int = 8
    recovery_updates: int = 16
    phenotype_learning_rate: float = 7.0e-4
    genome_learning_rate: float = 1.4e-4
    weight_decay: float = 8.0e-5
    gradient_clip: float = 3.0
    minimum_adaptation_delta: float = 0.0
    retention_noninferiority: float = 0.02
    maximum_damage: float = 0.25
    maximum_resident_parameters: int = 100_000
    maximum_active_parameters: int = 100_000
    maximum_training_macs_per_branch: float = 20_000_000_000.0

    def __post_init__(self) -> None:
        integers = (
            self.generations,
            self.pairs_per_capability,
            self.batch_size,
            self.updates_per_evaluation,
            self.recovery_updates,
            self.maximum_resident_parameters,
            self.maximum_active_parameters,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in integers
        ):
            raise ValueError("evolution pilot integer settings must be positive")
        positive = (
            self.phenotype_learning_rate,
            self.genome_learning_rate,
            self.gradient_clip,
            self.maximum_training_macs_per_branch,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("evolution pilot scales and MAC limit must be finite and positive")
        nonnegative = (
            self.weight_decay,
            self.retention_noninferiority,
            self.maximum_damage,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in nonnegative):
            raise ValueError("evolution pilot penalties must be finite and non-negative")
        if not math.isfinite(self.minimum_adaptation_delta):
            raise ValueError("minimum adaptation delta must be finite")

    @classmethod
    def tiny(cls) -> Self:
        return cls(
            generations=2,
            pairs_per_capability=1,
            batch_size=4,
            updates_per_evaluation=1,
            recovery_updates=1,
        )

    @classmethod
    def canonical(cls) -> Self:
        return cls()

    def to_dict(self) -> dict[str, JsonValue]:
        return cast(dict[str, JsonValue], asdict(self))


@dataclass(frozen=True, slots=True)
class _BranchResult:
    full_state: dict[str, Tensor]
    genome_state: dict[str, Tensor]
    start_sha256: str
    branch_sha256: str
    full_state_sha256: str
    genome_sha256: str
    score_history: tuple[dict[Capability, float], ...]
    active_parameters: int
    resident_parameters: int
    training_macs: float
    optimizer_updates: int
    probe_batch_evaluations: int


@dataclass(frozen=True, slots=True)
class _PairedEvaluation:
    parent: _BranchResult
    candidate: _BranchResult
    evidence: PairedDNAEvidence
    pair_sha256: str
    checkpoint_sha256: str
    fresh_body_sha256: str
    rng_sha256: str
    stream_sha256: str
    probe_sha256: str
    active_parameter_delta: int


def _canonical_json(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_sha256(value: JsonValue) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _set_seed(seed: int) -> None:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _clone_tensor_state(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in state.items()}


def _build_fresh_organism(
    *,
    seed: int,
    device: torch.device,
    inherited_genome: Mapping[str, Tensor] | None,
) -> GenomePhenotypeOrganism:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        organism = GenomePhenotypeOrganism(LearnedGenome(), FreshPhenotype(2))
    if inherited_genome is not None:
        organism.genome.load_state_dict(dict(inherited_genome), strict=True)
    return organism.to(device)


def _optimizer(
    organism: GenomePhenotypeOrganism,
    config: EvolutionPilotConfig,
) -> torch.optim.Optimizer:
    groups = organism.parameter_groups()
    return torch.optim.AdamW(
        (
            {"params": groups["fresh"], "lr": config.phenotype_learning_rate},
            {"params": groups["heritable"], "lr": config.genome_learning_rate},
        ),
        weight_decay=config.weight_decay,
    )


def _plans(program: RegulatoryDNA) -> dict[ArenaLayout, ImplantationPlan]:
    return {
        ArenaLayout(int(layout)): ImplantationPlan(program.program(layout).skills)
        for layout in PrimitiveLayout
    }


def _split_layouts(batch: Mapping[str, Tensor]) -> list[tuple[ArenaLayout, dict[str, Tensor]]]:
    layouts = batch["layout"]
    groups: list[tuple[ArenaLayout, dict[str, Tensor]]] = []
    for raw_layout in sorted(set(layouts.tolist())):
        layout = ArenaLayout(int(raw_layout))
        selected = layouts == raw_layout
        groups.append((layout, {name: value[selected] for name, value in batch.items()}))
    return groups


def _primitive(
    subset: Mapping[str, Tensor], layout: ArenaLayout, device: torch.device
) -> PrimitiveBatch:
    values = subset["tokens"].to(device)
    primitive_layout = PrimitiveLayout(int(layout))
    source = {
        ArenaLayout.SET: PrimitiveSource.CONTROL,
        ArenaLayout.SEQUENCE: PrimitiveSource.TEMPORAL,
        ArenaLayout.GRID: PrimitiveSource.VISION,
    }[layout]
    return primitive_batch(
        values,
        role=PrimitiveRole.PHENOTYPE,
        layout=primitive_layout,
        source_type=source,
        valid=subset["valid"].to(device),
        coords=canonical_coords(primitive_layout, values.shape[0], like=values),
    )


def _active_parameters(
    organism: GenomePhenotypeOrganism,
    plans: Mapping[ArenaLayout, ImplantationPlan],
) -> int:
    fresh = sum(parameter.numel() for parameter in organism.phenotype.parameters())
    common = (
        organism.genome.genes.numel()
        + organism.genome.prototypes.numel()
        + organism.genome.regulation.numel()
        + sum(parameter.numel() for parameter in organism.genome.gene_affine.parameters())
    )
    selected = {skill for plan in plans.values() for skill in plan.skills}
    skills = sum(
        parameter.numel()
        for skill in selected
        for parameter in organism.genome.library.modules_by_kind[skill.value].parameters()
    )
    return fresh + common + skills


def _train_batch(
    organism: GenomePhenotypeOrganism,
    optimizer: torch.optim.Optimizer,
    batch: Mapping[str, Tensor],
    plans: Mapping[ArenaLayout, ImplantationPlan],
    device: torch.device,
    gradient_clip: float,
) -> tuple[int, float]:
    organism.train()
    optimizer.zero_grad(set_to_none=True)
    weighted: list[Tensor] = []
    examples = 0
    for layout, subset in _split_layouts(batch):
        target = subset["target"].to(device)
        logits = organism.forward(_primitive(subset, layout, device), plans[layout], None).logits
        weighted.append(functional.cross_entropy(logits, target) * target.numel())
        examples += int(target.numel())
    loss = torch.stack(weighted).sum() / examples
    torch.autograd.backward(loss)
    nn.utils.clip_grad_norm_(organism.parameters(), gradient_clip)
    optimizer.step()
    return examples, float(loss.detach().item())


@torch.inference_mode()
def _evaluate(
    organism: GenomePhenotypeOrganism,
    dataset: CapabilityDataset,
    plans: Mapping[ArenaLayout, ImplantationPlan],
    capabilities: Sequence[Capability],
    device: torch.device,
    batch_size: int,
) -> tuple[dict[Capability, float], int]:
    organism.eval()
    result: dict[Capability, float] = {}
    batch_evaluations = 0
    for capability in capabilities:
        indices = [
            index
            for index in range(len(dataset))
            if dataset.metadata(index).capability is capability
        ]
        negative_log_likelihood = 0.0
        examples = 0
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            samples = [dataset[index] for index in selected]
            batch = {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}
            layout = ArenaLayout(int(batch["layout"][0].item()))
            target = batch["target"].to(device)
            logits = organism.forward(_primitive(batch, layout, device), plans[layout], None).logits
            negative_log_likelihood += float(
                functional.cross_entropy(logits, target, reduction="sum").item()
            )
            examples += int(target.numel())
            batch_evaluations += 1
        result[capability] = 1.0 - negative_log_likelihood / (examples * math.log(2.0))
    return result, batch_evaluations


def _run_branch(
    organism: GenomePhenotypeOrganism,
    program: RegulatoryDNA,
    batches: Sequence[Mapping[str, Tensor]],
    probe: CapabilityDataset,
    capabilities: tuple[Capability, ...],
    device: torch.device,
    config: EvolutionPilotConfig,
) -> _BranchResult:
    plans = _plans(program)
    optimizer = _optimizer(organism, config)
    start_sha256 = state_sha256(
        {"model": organism.state_dict(), "optimizer": optimizer.state_dict()}
    )
    history: list[dict[Capability, float]] = []
    probe_batches = 0
    scores, count = _evaluate(organism, probe, plans, capabilities, device, config.batch_size)
    history.append(scores)
    probe_batches += count
    active = _active_parameters(organism, plans)
    training_macs = 0.0
    for batch in batches:
        examples, _ = _train_batch(
            organism,
            optimizer,
            batch,
            plans,
            device,
            config.gradient_clip,
        )
        training_macs += float(3 * active * examples)
        scores, count = _evaluate(organism, probe, plans, capabilities, device, config.batch_size)
        history.append(scores)
        probe_batches += count
    full_state = _clone_tensor_state(organism.state_dict())
    genome_state = _clone_tensor_state(organism.genome.state_dict())
    branch_sha256 = state_sha256(
        {"model": organism.state_dict(), "optimizer": optimizer.state_dict()}
    )
    return _BranchResult(
        full_state=full_state,
        genome_state=genome_state,
        start_sha256=start_sha256,
        branch_sha256=branch_sha256,
        full_state_sha256=state_sha256(full_state),
        genome_sha256=state_sha256(genome_state),
        score_history=tuple(history),
        active_parameters=active,
        resident_parameters=sum(parameter.numel() for parameter in organism.parameters()),
        training_macs=training_macs,
        optimizer_updates=len(batches),
        probe_batch_evaluations=probe_batches,
    )


def _mean_score(scores: Mapping[Capability, float], capabilities: Sequence[Capability]) -> float:
    if not capabilities:
        return 0.0
    return sum(scores[capability] for capability in capabilities) / len(capabilities)


def _auc(values: Sequence[float]) -> float:
    if len(values) < 2:
        return values[0]
    return sum((left + right) / 2.0 for left, right in pairwise(values)) / (len(values) - 1)


def _paired_evaluation(
    *,
    incoming_genome: Mapping[str, Tensor],
    parent_program: RegulatoryDNA,
    candidate_program: RegulatoryDNA,
    focus: tuple[Capability, ...],
    retained: tuple[Capability, ...],
    train_dataset: CapabilityDataset,
    probe_dataset: CapabilityDataset,
    generation: int,
    seed: int,
    device: torch.device,
    config: EvolutionPilotConfig,
) -> _PairedEvaluation:
    body_seed = seed + 100_003 * (generation + 1)
    base = _build_fresh_organism(
        seed=body_seed,
        device=device,
        inherited_genome=incoming_genome,
    )
    parent = copy.deepcopy(base)
    candidate = copy.deepcopy(base)
    checkpoint_sha256 = state_sha256(base.state_dict())
    fresh_body_sha256 = state_sha256(base.phenotype.state_dict())
    view = StageDataset(train_dataset, focus)
    stream = CheckpointableBatchStream(
        view,
        dataset_hash=view.dataset_hash,
        batch_size=config.batch_size,
        seed=seed + 700_001 + generation * 10_007,
    )
    batches = [
        cast(Mapping[str, Tensor], stream.next_batch())
        for _ in range(config.updates_per_evaluation)
    ]
    stream_sha256 = state_sha256(
        {"view": view.dataset_hash, "batches": tuple(batches), "stream": stream.state_dict()}
    )
    capabilities = tuple(dict.fromkeys((*focus, *retained)))
    probe_sha256 = _json_sha256(
        {
            "dataset_sha256": probe_dataset.dataset_hash,
            "capabilities": [capability.value for capability in capabilities],
        }
    )
    paired_rng: RNGSnapshot = capture_rng_state()
    rng_sha256 = state_sha256(paired_rng)
    try:
        restore_rng_state(paired_rng)
        parent_result = _run_branch(
            parent,
            parent_program,
            batches,
            probe_dataset,
            capabilities,
            device,
            config,
        )
        restore_rng_state(paired_rng)
        candidate_result = _run_branch(
            candidate,
            candidate_program,
            batches,
            probe_dataset,
            capabilities,
            device,
            config,
        )
    finally:
        restore_rng_state(paired_rng)
    if parent_result.start_sha256 != candidate_result.start_sha256:
        raise RuntimeError("paired mutation branches did not start from one checkpoint")
    parent_curve = [_mean_score(scores, focus) for scores in parent_result.score_history]
    candidate_curve = [_mean_score(scores, focus) for scores in candidate_result.score_history]
    adaptation_delta = _auc(candidate_curve) - _auc(parent_curve)
    parent_final = parent_result.score_history[-1]
    candidate_final = candidate_result.score_history[-1]
    retention_delta = (
        _mean_score(candidate_final, retained) - _mean_score(parent_final, retained)
        if retained
        else 0.0
    )
    maximum_damage = max(
        (max(0.0, parent_final[item] - candidate_final[item]) for item in retained),
        default=0.0,
    )
    pair_sha256 = _json_sha256(
        {
            "schema": EVOLUTION_PAIR_SCHEMA,
            "generation": generation,
            "checkpoint_sha256": checkpoint_sha256,
            "parent_dna_sha256": parent_program.sha256(),
            "candidate_dna_sha256": candidate_program.sha256(),
            "rng_sha256": rng_sha256,
            "stream_sha256": stream_sha256,
            "probe_sha256": probe_sha256,
        }
    )
    constraints_feasible = (
        parent_result.resident_parameters <= config.maximum_resident_parameters
        and parent_result.active_parameters <= config.maximum_active_parameters
        and parent_result.training_macs <= config.maximum_training_macs_per_branch
        and candidate_result.resident_parameters <= config.maximum_resident_parameters
        and candidate_result.active_parameters <= config.maximum_active_parameters
        and candidate_result.training_macs <= config.maximum_training_macs_per_branch
    )
    evidence = PairedDNAEvidence(
        parent_sha256=parent_program.sha256(),
        candidate_sha256=candidate_program.sha256(),
        pair_sha256=pair_sha256,
        adaptation_delta=adaptation_delta,
        retention_delta=retention_delta,
        maximum_damage=maximum_damage,
        resident_parameter_delta=(
            candidate_result.resident_parameters - parent_result.resident_parameters
        ),
        training_mac_delta=candidate_result.training_macs - parent_result.training_macs,
        constraints_feasible=constraints_feasible,
    )
    return _PairedEvaluation(
        parent=parent_result,
        candidate=candidate_result,
        evidence=evidence,
        pair_sha256=pair_sha256,
        checkpoint_sha256=checkpoint_sha256,
        fresh_body_sha256=fresh_body_sha256,
        rng_sha256=rng_sha256,
        stream_sha256=stream_sha256,
        probe_sha256=probe_sha256,
        active_parameter_delta=(
            candidate_result.active_parameters - parent_result.active_parameters
        ),
    )


def _counterbalanced_stages(seed: int) -> tuple[int, ...]:
    base = (0, 1, 2, 3)
    rotation = seed % len(base)
    order = base[rotation:] + base[:rotation]
    return tuple(reversed(order)) if (seed // len(base)) % 2 else order


def _catalog_sha256(mutations: Sequence[DNAMutation]) -> str:
    return _json_sha256([mutation.mutation_sha256 for mutation in mutations])


def _select_mutation(
    parent: RegulatoryDNA,
    condition: EvolutionCondition,
    *,
    generation: int,
    seed: int,
) -> tuple[DNAMutation | None, str, int]:
    mutations = enumerate_single_mutations(parent)
    if not mutations:
        raise RuntimeError("regulatory DNA has no legal one-step mutations")
    catalog_sha256 = _catalog_sha256(mutations)
    reference_index = generation % len(mutations)
    if condition is EvolutionCondition.NO_MUTATION_SHAM:
        return None, catalog_sha256, len(mutations)
    if condition in {EvolutionCondition.EVOLVED, EvolutionCondition.REFERENCE_FIXED}:
        return mutations[reference_index], catalog_sha256, len(mutations)
    generator = torch.Generator().manual_seed(seed + 1_000_003 + generation * 65_537)
    if condition is EvolutionCondition.SHUFFLED_MATCHED:
        reference_kind = mutations[reference_index].kind
        matched = tuple(mutation for mutation in mutations if mutation.kind is reference_kind)
        index = int(torch.randint(0, len(matched), (), generator=generator).item())
        return matched[index], catalog_sha256, len(mutations)
    index = int(torch.randint(0, len(mutations), (), generator=generator).item())
    return mutations[index], catalog_sha256, len(mutations)


def _audit_payload(audit: DNACommitAudit) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], asdict(audit))


def _evidence_payload(evidence: PairedDNAEvidence) -> dict[str, JsonValue]:
    return cast(dict[str, JsonValue], asdict(evidence))


def _archive_payload(archive: ParetoDNAArchive) -> list[JsonValue]:
    return [
        {
            "program": cast(JsonValue, entry.program.to_dict()),
            "program_sha256": entry.program.sha256(),
            "signature": cast(JsonValue, asdict(behavioral_signature(entry.program))),
            "signature_key": behavioral_signature(entry.program).key(),
            "evidence": _evidence_payload(entry.evidence),
        }
        for entry in archive.entries()
    ]


def _curve_payload(result: _BranchResult) -> dict[str, JsonValue]:
    return {
        capability.value: [scores[capability] for scores in result.score_history]
        for capability in sorted(result.score_history[0], key=lambda item: item.value)
    }


def _pair_payload(
    *,
    generation: int,
    focus: tuple[Capability, ...],
    retained: tuple[Capability, ...],
    parent_program: RegulatoryDNA,
    candidate_program: RegulatoryDNA,
    mutation: DNAMutation | None,
    catalog_sha256: str,
    catalog_size: int,
    paired: _PairedEvaluation,
    committed: bool,
    reason: str,
    audit: DNACommitAudit | None,
    audit_role: str,
    incoming_genome_sha256: str,
    outgoing_genome_sha256: str,
    outgoing_dna_sha256: str,
    body_sha256: str,
) -> dict[str, JsonValue]:
    selected = paired.candidate if committed else paired.parent
    parent_dna_sha256 = paired.evidence.parent_sha256
    candidate_dna_sha256 = paired.evidence.candidate_sha256
    expected_dna_sha256 = candidate_dna_sha256 if committed else parent_dna_sha256
    selection_exact = (
        outgoing_genome_sha256 == selected.genome_sha256
        and outgoing_dna_sha256 == expected_dna_sha256
    )
    payload: dict[str, JsonValue] = {
        "schema_version": EVOLUTION_PAIR_SCHEMA,
        "generation": generation,
        "focus": [item.value for item in focus],
        "retained": [item.value for item in retained],
        "catalog_sha256": catalog_sha256,
        "catalog_size": catalog_size,
        "single_step": mutation is not None,
        "mutation": (
            {
                "kind": mutation.kind.value,
                "layout": None if mutation.layout is None else mutation.layout.name,
                "skill": None if mutation.skill is None else mutation.skill.value,
                "mutation_sha256": mutation.mutation_sha256,
            }
            if mutation is not None
            else {
                "kind": "NO_MUTATION",
                "layout": None,
                "skill": None,
                "mutation_sha256": None,
            }
        ),
        "parent_dna_sha256": parent_dna_sha256,
        "candidate_dna_sha256": candidate_dna_sha256,
        "parent_dna": cast(JsonValue, parent_program.to_dict()),
        "candidate_dna": cast(JsonValue, candidate_program.to_dict()),
        "incoming_genome_sha256": incoming_genome_sha256,
        "fresh_body_sha256": body_sha256,
        "checkpoint_sha256": paired.checkpoint_sha256,
        "rng_sha256": paired.rng_sha256,
        "stream_sha256": paired.stream_sha256,
        "probe_sha256": paired.probe_sha256,
        "pair_sha256": paired.pair_sha256,
        "parent_start_sha256": paired.parent.start_sha256,
        "candidate_start_sha256": paired.candidate.start_sha256,
        "paired_start_exact": paired.parent.start_sha256 == paired.candidate.start_sha256,
        "parent": {
            "branch_sha256": paired.parent.branch_sha256,
            "full_state_sha256": paired.parent.full_state_sha256,
            "genome_sha256": paired.parent.genome_sha256,
            "active_parameters": paired.parent.active_parameters,
            "resident_parameters": paired.parent.resident_parameters,
            "training_macs_proxy": paired.parent.training_macs,
            "curves": _curve_payload(paired.parent),
        },
        "candidate": {
            "branch_sha256": paired.candidate.branch_sha256,
            "full_state_sha256": paired.candidate.full_state_sha256,
            "genome_sha256": paired.candidate.genome_sha256,
            "active_parameters": paired.candidate.active_parameters,
            "resident_parameters": paired.candidate.resident_parameters,
            "training_macs_proxy": paired.candidate.training_macs,
            "curves": _curve_payload(paired.candidate),
        },
        "evidence": _evidence_payload(paired.evidence),
        "active_parameter_delta": paired.active_parameter_delta,
        "selection": {
            "committed": committed,
            "reason": reason,
            "selected_branch": "CANDIDATE" if committed else "PARENT_ROLLBACK",
            "selected_branch_sha256": selected.branch_sha256,
            "engine_audit": None if audit is None else _audit_payload(audit),
            "engine_audit_role": audit_role,
            "selection_exact": selection_exact,
            "rollback_performed": not committed,
            "rollback_exact": selection_exact if not committed else None,
        },
        "outgoing_genome_sha256": outgoing_genome_sha256,
        "outgoing_dna_sha256": outgoing_dna_sha256,
        "logical_work": {
            "candidate_evaluations": 1,
            "search_units": 1,
            "twin_branches": 2,
            "optimizer_updates": (
                paired.parent.optimizer_updates + paired.candidate.optimizer_updates
            ),
            "probe_batch_evaluations": (
                paired.parent.probe_batch_evaluations + paired.candidate.probe_batch_evaluations
            ),
        },
        "resource_match": "LOGICAL_EVALUATIONS_AND_SEARCH_UNITS_ONLY",
    }
    payload["pair_audit_sha256"] = _json_sha256(payload)
    return payload


@torch.inference_mode()
def _frozen_pass(
    full_state: Mapping[str, Tensor],
    program: RegulatoryDNA,
    dataset: CapabilityDataset,
    device: torch.device,
    config: EvolutionPilotConfig,
) -> dict[str, JsonValue]:
    organism = _build_fresh_organism(seed=0, device=device, inherited_genome=None)
    organism.load_state_dict(dict(full_state), strict=True)
    before = state_sha256(organism.state_dict())
    dna_before = program.sha256()
    scores, probe_batches = _evaluate(
        organism,
        dataset,
        _plans(program),
        tuple(Capability),
        device,
        config.batch_size,
    )
    after = state_sha256(organism.state_dict())
    dna_after = program.sha256()
    if before != after or dna_before != dna_after:
        raise RuntimeError("frozen evolution-pilot inference mutated the organism")
    return {
        "state_sha256_before": before,
        "state_sha256_after": after,
        "dna_sha256_before": dna_before,
        "dna_sha256_after": dna_after,
        "hash_invariant": True,
        "scores": {item.value: scores[item] for item in Capability},
        "macro_score": _mean_score(scores, tuple(Capability)),
        "probe_batch_evaluations": probe_batches,
    }


def _recovery_pass(
    *,
    inherited_genome: Mapping[str, Tensor],
    inherited_program: RegulatoryDNA,
    train_dataset: CapabilityDataset,
    report_dataset: CapabilityDataset,
    seed: int,
    device: torch.device,
    config: EvolutionPilotConfig,
) -> dict[str, JsonValue]:
    base = _build_fresh_organism(seed=seed + 8_000_003, device=device, inherited_genome=None)
    body_sha256 = state_sha256(base.phenotype.state_dict())
    reset = copy.deepcopy(base)
    inherited = copy.deepcopy(base)
    inherited.genome.load_state_dict(dict(inherited_genome), strict=True)
    stream = CheckpointableBatchStream(
        train_dataset,
        dataset_hash=train_dataset.dataset_hash,
        batch_size=config.batch_size,
        seed=seed + 8_100_019,
    )
    batches = [
        cast(Mapping[str, Tensor], stream.next_batch()) for _ in range(config.recovery_updates)
    ]
    stream_sha256 = state_sha256({"dataset": train_dataset.dataset_hash, "batches": tuple(batches)})
    paired_rng = capture_rng_state()
    try:
        restore_rng_state(paired_rng)
        inherited_result = _run_branch(
            inherited,
            inherited_program,
            batches,
            report_dataset,
            tuple(Capability),
            device,
            config,
        )
        restore_rng_state(paired_rng)
        reset_result = _run_branch(
            reset,
            RegulatoryDNA.reference(),
            batches,
            report_dataset,
            tuple(Capability),
            device,
            config,
        )
    finally:
        restore_rng_state(paired_rng)

    def summary(result: _BranchResult) -> dict[str, JsonValue]:
        auc_by_capability = {
            capability.value: _auc([scores[capability] for scores in result.score_history])
            for capability in Capability
        }
        return {
            "curves": _curve_payload(result),
            "auc": cast(dict[str, JsonValue], auc_by_capability),
            "macro_auc": sum(auc_by_capability.values()) / len(auc_by_capability),
            "endpoint": cast(
                dict[str, JsonValue],
                {
                    capability.value: result.score_history[-1][capability]
                    for capability in Capability
                },
            ),
            "genome_sha256_after": result.genome_sha256,
            "branch_sha256": result.branch_sha256,
            "active_parameters": result.active_parameters,
            "training_macs_proxy": result.training_macs,
            "optimizer_updates": result.optimizer_updates,
            "probe_batch_evaluations": result.probe_batch_evaluations,
        }

    return {
        "comparison_validity": "RESOURCE_UNMATCHED_MECHANISTIC_RECOVERY_ONLY",
        "fresh_body_sha256_inherited": body_sha256,
        "fresh_body_sha256_reset": body_sha256,
        "fresh_body_pair_exact": True,
        "train_dataset_sha256": train_dataset.dataset_hash,
        "report_dataset_sha256": report_dataset.dataset_hash,
        "stream_sha256": stream_sha256,
        "rng_sha256": state_sha256(paired_rng),
        "inherited": summary(inherited_result),
        "reset": summary(reset_result),
        "macro_auc_delta_inherited_minus_reset": (
            cast(float, summary(inherited_result)["macro_auc"])
            - cast(float, summary(reset_result)["macro_auc"])
        ),
    }


def _source_sha256(root: Path) -> str:
    relative_files = (
        "evolution_pilot.py",
        "regulatory_dna.py",
        "arena.py",
        "curriculum.py",
        "contracts.py",
        "dna.py",
        "genome.py",
        "phenotype.py",
        "skill_library.py",
        "transactions.py",
    )
    digest = hashlib.sha256()
    package = root / "src" / "neurodev_phase5sol1"
    for relative in relative_files:
        path = package / relative
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes())
    upstream = root.parent / "phase5_sol" / "src" / "neurodev_phase5sol" / "primitives.py"
    digest.update(b"upstream:phase5_sol/primitives.py")
    digest.update(upstream.read_bytes())
    return digest.hexdigest()


def _config_sha256(config: EvolutionPilotConfig) -> str:
    return _json_sha256(config.to_dict())


def run_evolution_pilot(
    *,
    seed: int,
    condition: EvolutionCondition,
    device: torch.device | str,
    config: EvolutionPilotConfig | None = None,
    phase_root: Path | None = None,
) -> dict[str, JsonValue]:
    """Execute one isolated SOL.1-C pilot arm; no artifact is written implicitly."""

    resolved = EvolutionPilotConfig.canonical() if config is None else config
    if not isinstance(condition, EvolutionCondition):
        raise TypeError("condition must be an EvolutionCondition")
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    root = Path(__file__).resolve().parents[2] if phase_root is None else phase_root.resolve()
    _set_seed(seed)
    source_start = _source_sha256(root)
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
        torch.cuda.reset_peak_memory_stats(target_device)
    started = time.perf_counter()

    arena = CapabilityArena(
        generation_seed=seed + 5_910_101,
        pairs_per_capability=resolved.pairs_per_capability,
    )
    arena.audit()
    recovery_train = CapabilityDataset(
        DiscoverySplit.TRAIN,
        generation_seed=seed + 9_910_103,
        pairs_per_capability=resolved.pairs_per_capability,
    )
    recovery_train.audit_integrity()
    if recovery_train.dataset_hash in {
        arena.dataset(split).dataset_hash for split in DiscoverySplit
    }:
        raise RuntimeError("fresh recovery stream overlaps an arena split")

    reference = RegulatoryDNA.reference()
    initial = _build_fresh_organism(
        seed=seed + 1_000_003,
        device=target_device,
        inherited_genome=None,
    )
    lineage_genome = _clone_tensor_state(initial.genome.state_dict())
    initial_genome_sha256 = state_sha256(lineage_genome)
    engine = RegulatoryDNAEngine(
        reference,
        minimum_adaptation_delta=(
            -1.0e9
            if condition is EvolutionCondition.RANDOM_SAFE
            else resolved.minimum_adaptation_delta
        ),
        retention_noninferiority=resolved.retention_noninferiority,
        maximum_damage=resolved.maximum_damage,
    )
    observed_archives: dict[str, ParetoDNAArchive] = {}
    archive_contexts: dict[str, tuple[tuple[Capability, ...], tuple[Capability, ...]]] = {}
    stage_order = _counterbalanced_stages(seed)
    retained: list[Capability] = []
    pairs: list[JsonValue] = []
    last_full_state: dict[str, Tensor] | None = None
    fresh_body_hashes: list[str] = []
    total_training_macs = 0.0
    total_probe_batches = 0

    for generation in range(resolved.generations):
        stage_index = stage_order[generation % len(stage_order)]
        focus = _STAGE_CAPABILITIES[stage_index]
        retained_for_generation = tuple(
            capability for capability in retained if capability not in focus
        )
        parent_program = engine.current
        mutation, catalog_sha256, catalog_size = _select_mutation(
            parent_program,
            condition,
            generation=generation,
            seed=seed,
        )
        candidate_program = parent_program if mutation is None else mutation.candidate
        incoming_genome_sha256 = state_sha256(lineage_genome)
        paired = _paired_evaluation(
            incoming_genome=lineage_genome,
            parent_program=parent_program,
            candidate_program=candidate_program,
            focus=focus,
            retained=retained_for_generation,
            train_dataset=arena.dataset(DiscoverySplit.TRAIN),
            probe_dataset=arena.dataset(DiscoverySplit.ACQUISITION_REPORT),
            generation=generation,
            seed=seed,
            device=target_device,
            config=resolved,
        )
        if mutation is None and (
            paired.parent.branch_sha256 != paired.candidate.branch_sha256
            or paired.parent.score_history != paired.candidate.score_history
        ):
            raise RuntimeError("NO_MUTATION sham twins are not exact")
        total_training_macs += paired.parent.training_macs + paired.candidate.training_macs
        total_probe_batches += (
            paired.parent.probe_batch_evaluations + paired.candidate.probe_batch_evaluations
        )
        body_sha256 = paired.fresh_body_sha256
        fresh_body_hashes.append(body_sha256)
        audit: DNACommitAudit | None = None
        committed = False
        if mutation is None:
            reason = "NO_MUTATION_RESOURCE_SHAM"
            audit_role = "NONE"
        elif condition is EvolutionCondition.REFERENCE_FIXED:
            counterfactual_engine = RegulatoryDNAEngine(
                parent_program,
                minimum_adaptation_delta=resolved.minimum_adaptation_delta,
                retention_noninferiority=resolved.retention_noninferiority,
                maximum_damage=resolved.maximum_damage,
            )
            audit = counterfactual_engine.commit(mutation, paired.evidence)
            reason = "REFERENCE_FIXED_FORCED_ROLLBACK"
            audit_role = "COUNTERFACTUAL_GATE_ONLY"
        else:
            audit = engine.commit(mutation, paired.evidence)
            committed = audit.accepted
            reason = audit.reason
            audit_role = "LIVE_ENGINE_DECISION"
        if mutation is not None and paired.evidence.constraints_feasible:
            archive_context_sha256 = _json_sha256(
                {
                    "focus": [capability.value for capability in focus],
                    "retained": [capability.value for capability in retained_for_generation],
                }
            )
            archive_contexts[archive_context_sha256] = (focus, retained_for_generation)
            observed_archives.setdefault(archive_context_sha256, ParetoDNAArchive()).offer(
                ArchiveEntry(candidate_program, paired.evidence)
            )

        selected = paired.candidate if committed else paired.parent
        lineage_genome = _clone_tensor_state(selected.genome_state)
        last_full_state = _clone_tensor_state(selected.full_state)
        outgoing_genome_sha256 = state_sha256(lineage_genome)
        outgoing_dna_sha256 = engine.current.sha256()
        pair_payload = _pair_payload(
            generation=generation,
            focus=focus,
            retained=retained_for_generation,
            parent_program=parent_program,
            candidate_program=candidate_program,
            mutation=mutation,
            catalog_sha256=catalog_sha256,
            catalog_size=catalog_size,
            paired=paired,
            committed=committed,
            reason=reason,
            audit=audit,
            audit_role=audit_role,
            incoming_genome_sha256=incoming_genome_sha256,
            outgoing_genome_sha256=outgoing_genome_sha256,
            outgoing_dna_sha256=outgoing_dna_sha256,
            body_sha256=body_sha256,
        )
        selection = cast(dict[str, JsonValue], pair_payload["selection"])
        if selection["selection_exact"] is not True:
            raise RuntimeError("mutation decision did not select the exact branch")
        if not committed and selection["rollback_exact"] is not True:
            raise RuntimeError("rejected mutation did not select the exact parent branch")
        pairs.append(pair_payload)
        retained.extend(capability for capability in focus if capability not in retained)

    if last_full_state is None:
        raise RuntimeError("evolution pilot produced no generations")
    if len(fresh_body_hashes) != len(set(fresh_body_hashes)):
        raise RuntimeError("a generation reused a supposedly fresh body/head initialization")
    final_program = engine.current
    frozen = _frozen_pass(
        last_full_state,
        final_program,
        arena.dataset(DiscoverySplit.FROZEN_INFERENCE),
        target_device,
        resolved,
    )
    recovery = _recovery_pass(
        inherited_genome=lineage_genome,
        inherited_program=final_program,
        train_dataset=recovery_train,
        report_dataset=arena.dataset(DiscoverySplit.FRESH_BODY_RECOVERY),
        seed=seed,
        device=target_device,
        config=resolved,
    )
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - started
    peak_vram = (
        int(torch.cuda.max_memory_allocated(target_device)) if target_device.type == "cuda" else 0
    )
    source_end = _source_sha256(root)
    if source_start != source_end:
        raise RuntimeError("SOL.1-C source changed during the pilot")
    arena_hashes = {split.value: arena.dataset(split).dataset_hash for split in DiscoverySplit}
    arena_hashes["fresh_recovery_train"] = recovery_train.dataset_hash
    matched_design_sha256 = _json_sha256(
        {
            "seed": seed,
            "config_sha256": _config_sha256(resolved),
            "arena_sha256": cast(dict[str, JsonValue], arena_hashes),
            "stage_order": list(stage_order),
            "candidate_evaluations": resolved.generations,
            "search_units": resolved.generations,
        }
    )
    inheritance_policy = {
        EvolutionCondition.REFERENCE_FIXED: (
            "PARENT_GENOME_CROSSES; REGULATORY_DNA_LOCKED_TO_REFERENCE"
        ),
        EvolutionCondition.EVOLVED: ("ENGINE_SELECTED_GENOME_AND_REGULATORY_DNA_CROSS_ON_COMMIT"),
        EvolutionCondition.SHUFFLED_MATCHED: (
            "MUTATION_KIND_MATCHED_SHUFFLED_PROPOSAL; ENGINE_SELECTED_GENOME_AND_DNA_CROSS"
        ),
        EvolutionCondition.RANDOM_SAFE: (
            "RANDOM_ONE_STEP_PROPOSAL; GENOME_AND_DNA_CROSS_ONLY THROUGH_SAFETY_GATES"
        ),
        EvolutionCondition.NO_MUTATION_SHAM: (
            "PARENT_GENOME_CROSSES; REGULATORY_DNA_UNCHANGED; FULL_TWIN_WORK_PAID"
        ),
    }[condition]
    evidence_payloads = [
        cast(dict[str, JsonValue], cast(dict[str, JsonValue], pair)["evidence"]) for pair in pairs
    ]
    payload: dict[str, JsonValue] = {
        "schema_version": EVOLUTION_PILOT_SCHEMA,
        "phase": PHASE_NAME,
        "experiment_scope": EXPERIMENT_SCOPE,
        "evidence_status": "RETROSPECTIVE_CONTAMINATED_CAPABILITY_PILOT",
        "results_observed": True,
        "external_suite_accessed": False,
        "campaign_claims_allowed": False,
        "confirmatory_claims_allowed": False,
        "equal_compute_claims_allowed": False,
        "superiority_claims_allowed": False,
        "technical_status": "PASS",
        "seed": seed,
        "condition": condition.value,
        "config": resolved.to_dict(),
        "config_sha256": _config_sha256(resolved),
        "source_sha256_start": source_start,
        "source_sha256_end": source_end,
        "arena_sha256": cast(dict[str, JsonValue], arena_hashes),
        "matched_design_sha256": matched_design_sha256,
        "stage_order": list(stage_order),
        "inheritance_policy": inheritance_policy,
        "initial_genome_sha256": initial_genome_sha256,
        "initial_dna_sha256": reference.sha256(),
        "final_genome_sha256": state_sha256(lineage_genome),
        "final_dna_sha256": final_program.sha256(),
        "final_dna": cast(JsonValue, final_program.to_dict()),
        "fresh_body_hashes": cast(list[JsonValue], fresh_body_hashes),
        "acquisition": {
            "paired_evaluations": pairs,
            "candidate_evaluations": resolved.generations,
            "search_units": resolved.generations,
            "commits": sum(
                cast(dict[str, JsonValue], pair["selection"])["committed"] is True
                for pair in cast(list[dict[str, JsonValue]], pairs)
            ),
            "mean_adaptation_auc_delta": sum(
                cast(float, evidence["adaptation_delta"]) for evidence in evidence_payloads
            )
            / len(evidence_payloads),
            "mean_retention_delta": sum(
                cast(float, evidence["retention_delta"]) for evidence in evidence_payloads
            )
            / len(evidence_payloads),
            "maximum_damage": max(
                cast(float, evidence["maximum_damage"]) for evidence in evidence_payloads
            ),
            "mean_training_mac_delta_proxy": sum(
                cast(float, evidence["training_mac_delta"]) for evidence in evidence_payloads
            )
            / len(evidence_payloads),
            "mean_active_parameter_delta": sum(
                cast(int, cast(dict[str, JsonValue], pair)["active_parameter_delta"])
                for pair in pairs
            )
            / len(pairs),
        },
        "pareto_archive": {
            "context_stratified_observed_resource_feasible": [
                {
                    "context_sha256": context_sha256,
                    "focus": [
                        capability.value for capability in archive_contexts[context_sha256][0]
                    ],
                    "retained": [
                        capability.value for capability in archive_contexts[context_sha256][1]
                    ],
                    "entries": _archive_payload(observed_archives[context_sha256]),
                    "size": len(observed_archives[context_sha256].entries()),
                }
                for context_sha256 in sorted(observed_archives)
            ],
            "committed_engine_archive": _archive_payload(engine.archive),
            "observed_resource_feasible_size": sum(
                len(archive.entries()) for archive in observed_archives.values()
            ),
            "committed_size": len(engine.archive.entries()),
            "engine_archive_interpretation": (
                "EXPLORATORY_MIXED_CONTEXT_ENGINE_RECORD; PARETO_INFERENCE_REQUIRES_"
                "CONTEXT_STRATIFIED_OBSERVED_ARCHIVES"
            ),
        },
        "frozen_inference": frozen,
        "fresh_body_recovery": recovery,
        "resources": {
            "resource_counting": "PROXY_UNMATCHED_NOT_VALID_FOR_EQUAL_COMPUTE_CLAIMS",
            "logical_work_equal_by_config": True,
            "candidate_evaluations": resolved.generations,
            "search_units": resolved.generations,
            "twin_branches": 2 * resolved.generations,
            "acquisition_optimizer_updates": (
                2 * resolved.generations * resolved.updates_per_evaluation
            ),
            "acquisition_probe_batch_evaluations": total_probe_batches,
            "acquisition_training_macs_proxy": total_training_macs,
            "wall_seconds": elapsed,
            "peak_vram_bytes": peak_vram,
        },
        "runtime": {
            "device": str(target_device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "memory_semantics": "STATELESS_RESET_PER_INDEPENDENT_BATCH",
            "gpu_seconds_method": (
                "SYNCHRONIZED_WALL_PROXY" if target_device.type == "cuda" else "NOT_APPLICABLE"
            ),
        },
        "notes": [
            "SOL.1-C mechanistic capability pilot only; no campaign was executed.",
            "Every non-sham candidate is one legal mutation from its current parent.",
            "Candidate and parent twins share checkpoint, RNG, stream and probe.",
            "Bodies and task heads are freshly initialized each generation.",
            "Logical candidate evaluations/search units are equal; MACs remain an unmatched proxy.",
        ],
    }
    _canonical_json(payload)
    payload["artifact_payload_sha256"] = _json_sha256(payload)
    return payload


def write_evolution_pilot(
    output_root: Path,
    *,
    seed: int,
    condition: EvolutionCondition,
    device: torch.device | str,
    config: EvolutionPilotConfig | None = None,
) -> tuple[Path, str]:
    """Run and atomically publish one immutable pilot artifact without overwrite."""

    destination = output_root.resolve() / f"seed_{seed}__{condition.value}.json"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite evolution pilot: {destination}")
    payload = run_evolution_pilot(
        seed=seed,
        condition=condition,
        device=device,
        config=config,
    )
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        directory_descriptor = os.open(destination.parent, directory_flags)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination, _file_sha256(destination)


def load_evolution_pilot(path: Path) -> dict[str, JsonValue]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("evolution pilot artifact must be an object")
    payload = cast(dict[str, JsonValue], raw)
    if payload.get("schema_version") != EVOLUTION_PILOT_SCHEMA:
        raise ValueError("unsupported evolution pilot schema")
    stored = payload.get("artifact_payload_sha256")
    if (
        not isinstance(stored, str)
        or len(stored) != 64
        or any(character not in "0123456789abcdef" for character in stored)
    ):
        raise TypeError("evolution pilot artifact hash is missing")
    unhashed = dict(payload)
    del unhashed["artifact_payload_sha256"]
    if _json_sha256(unhashed) != stored:
        raise ValueError("evolution pilot artifact payload hash mismatch")
    if (
        payload.get("phase") != PHASE_NAME
        or payload.get("experiment_scope") != EXPERIMENT_SCOPE
        or payload.get("evidence_status") != "RETROSPECTIVE_CONTAMINATED_CAPABILITY_PILOT"
        or payload.get("results_observed") is not True
        or payload.get("external_suite_accessed") is not False
        or payload.get("campaign_claims_allowed") is not False
        or payload.get("confirmatory_claims_allowed") is not False
        or payload.get("equal_compute_claims_allowed") is not False
        or payload.get("superiority_claims_allowed") is not False
        or payload.get("technical_status") != "PASS"
    ):
        raise ValueError("evolution pilot claim-scope flags are invalid")
    frozen = payload.get("frozen_inference")
    if (
        not isinstance(frozen, dict)
        or frozen.get("hash_invariant") is not True
        or frozen.get("state_sha256_before") != frozen.get("state_sha256_after")
        or frozen.get("dna_sha256_before") != frozen.get("dna_sha256_after")
    ):
        raise ValueError("evolution pilot frozen inference is not hash invariant")
    return payload
