"""Executable three-pass capability pilot for Phase 5-SOL.1.

The runner is a retrospective mechanistic discovery instrument.  It deliberately uses the
small procedural arena and never opens historical validation/test or an external suite.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Any, Final, cast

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

from neurodev_phase5sol1.arena import (
    ArenaLayout,
    Capability,
    CapabilityArena,
    CapabilityDataset,
    DiscoverySplit,
)
from neurodev_phase5sol1.artifacts import (
    ACTION_AUDIT_SCHEMA,
    CapabilityMetric,
    DiscoveryRunArtifact,
    JsonValue,
    RunIdentity,
    RunMetrics,
    json_sha256,
)
from neurodev_phase5sol1.contracts import SkillKind, canonical_coords
from neurodev_phase5sol1.controller import (
    DEFAULT_OPTIONS,
    NOOP_ACTION_ID,
    BanditDecision,
    CandidateAction,
    CausalContextualBandit,
    CQLDecision,
    DetachedObservation,
    DiscreteCQLController,
    OptionKind,
    OptionTransition,
    PairedBanditOutcome,
)
from neurodev_phase5sol1.curriculum import (
    CheckpointableBatchStream,
    CurriculumStage,
    ProbeConsumptionLedger,
    StageDataset,
)
from neurodev_phase5sol1.genome import LearnedGenome
from neurodev_phase5sol1.phenotype import (
    FreshPhenotype,
    GenomePhenotypeOrganism,
    ImplantationPlan,
    PhenotypeOutput,
)
from neurodev_phase5sol1.resource import (
    ResourceBudget,
    ResourceKind,
    ResourceLedger,
)
from neurodev_phase5sol1.rewards import (
    ConstraintBudget,
    ConstraintObservation,
    ConstraintReport,
    FutureBlockReceipt,
    PairedScoreCurve,
    RewardEvidence,
    RewardStream,
    RewardWeights,
    compute_audited_reward,
    evaluate_constraints,
)
from neurodev_phase5sol1.telemetry import (
    OBSERVATION_FEATURES,
    TelemetryPoint,
    TelemetryWindow,
    module_gradient_rms,
    predictive_entropy,
    tensor_rms,
)
from neurodev_phase5sol1.transactions import (
    RNGSnapshot,
    capture_rng_state,
    restore_rng_state,
    state_sha256,
)


class ControllerCondition(StrEnum):
    NOOP_SAFE = "NOOP_SAFE"
    FIXED_HEURISTIC = "FIXED_HEURISTIC"
    RANDOM_SAFE = "RANDOM_SAFE"
    BANDIT_ONLY = "BANDIT_ONLY"
    LIFECYCLE_CQL = "LIFECYCLE_CQL"
    ALL_ACTIVE = "ALL_ACTIVE"


class RecoveryCondition(StrEnum):
    FULL_INHERITED = "FULL_INHERITED"
    FULL_RESET = "FULL_RESET"
    EXPRESSION_PLAN_ONLY = "EXPRESSION_PLAN_ONLY"
    WEIGHTS_ONLY = "WEIGHTS_ONLY"
    PRIMITIVES_ONLY = "PRIMITIVES_ONLY"
    REGULATOR_ONLY = "REGULATOR_ONLY"


class MemoryMode(StrEnum):
    """Explicit memory semantics; no state is ever carried between unrelated samples."""

    STATELESS_RESET = "STATELESS_RESET"
    EPISODIC_TWO_CHUNK = "EPISODIC_TWO_CHUNK"


@dataclass(frozen=True, slots=True)
class CapabilityPilotConfig:
    pairs_per_capability: int = 24
    controller_probe_pairs: int = 2
    batch_size: int = 32
    updates_per_stage: int = 48
    recovery_updates_per_stage: int = 24
    decision_interval: int = 16
    shadow_updates: int = 8
    phenotype_learning_rate: float = 7e-4
    genome_learning_rate: float = 1.4e-4
    controller_learning_rate: float = 3e-4
    weight_decay: float = 8e-5
    gradient_clip: float = 3.0
    bootstrap_controller_updates: int = 8
    maximum_resident_parameters: int = 100_000
    maximum_active_parameters: int = 100_000
    maximum_training_macs: float = 20_000_000_000.0
    maximum_search_macs: float = 20_000_000_000.0
    maximum_structural_actions: int = 64
    maximum_insertion_shock: float = 0.25
    maximum_forgetting: float = 0.35
    memory_mode: MemoryMode = MemoryMode.STATELESS_RESET

    def __post_init__(self) -> None:
        integers = (
            self.pairs_per_capability,
            self.controller_probe_pairs,
            self.batch_size,
            self.updates_per_stage,
            self.recovery_updates_per_stage,
            self.decision_interval,
            self.shadow_updates,
            self.bootstrap_controller_updates,
            self.maximum_resident_parameters,
            self.maximum_active_parameters,
            self.maximum_structural_actions,
        )
        if any(value < 1 for value in integers):
            raise ValueError("pilot integer settings must be positive")
        if not isinstance(self.memory_mode, MemoryMode):
            raise TypeError("memory_mode must be a MemoryMode")
        scales = (
            self.phenotype_learning_rate,
            self.genome_learning_rate,
            self.controller_learning_rate,
            self.gradient_clip,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in scales):
            raise ValueError("pilot optimization scales must be finite and positive")
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise ValueError("weight decay must be finite and non-negative")
        budgets = (
            self.maximum_training_macs,
            self.maximum_search_macs,
            self.maximum_insertion_shock,
            self.maximum_forgetting,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in budgets):
            raise ValueError("pilot budgets must be finite and non-negative")

    @property
    def stages(self) -> tuple[CurriculumStage, ...]:
        updates = self.updates_per_stage
        return (
            CurriculumStage("A_LOCAL", (Capability.VALUE_COPY, Capability.LOCAL_1D), updates),
            CurriculumStage(
                "B_GEOMETRY", (Capability.LOCAL_2D, Capability.DISTANT_BINDING), updates
            ),
            CurriculumStage(
                "C_STATE", (Capability.DELAYED_MEMORY, Capability.DEEP_RESIDUAL), updates
            ),
            CurriculumStage("D_DRIFT", (Capability.SCALE_SHIFT, Capability.MIXED_ROUTING), updates),
            CurriculumStage("A_REVISIT", (Capability.VALUE_COPY, Capability.LOCAL_1D), updates),
        )

    @property
    def recovery_stages(self) -> tuple[CurriculumStage, ...]:
        updates = self.recovery_updates_per_stage
        return tuple(
            CurriculumStage(stage.name, stage.capabilities, updates) for stage in self.stages
        )


@dataclass(slots=True)
class _PolicyState:
    plans: dict[ArenaLayout, ImplantationPlan]
    previous_plans: dict[ArenaLayout, ImplantationPlan]
    telemetry: TelemetryWindow
    bandit: CausalContextualBandit
    cql: DiscreteCQLController
    cql_optimizer: torch.optim.Optimizer
    transitions: list[OptionTransition]
    actions: list[dict[str, JsonValue]]
    probe_ledger: ProbeConsumptionLedger
    committed_layouts: set[ArenaLayout]
    pending_transition: _PendingTransition | None = None
    decision_count: int = 0


@dataclass(frozen=True, slots=True)
class _PendingTransition:
    observation: DetachedObservation
    action: OptionKind
    reward: float
    behavior_propensity: float
    legal_actions: Tensor
    factual_reward: dict[str, JsonValue]
    reward_audit_sha256: str
    constraint_audit_sha256: str
    constraints_feasible: bool
    start_global_update: int
    base_duration: int
    action_audit_index: int


@dataclass(frozen=True, slots=True)
class _ShadowResult:
    candidate_state: dict[str, Tensor]
    candidate_optimizer_state: dict[str, Any]
    noop_state: dict[str, Tensor]
    noop_optimizer_state: dict[str, Any]
    candidate_score: float
    noop_score: float
    candidate_before: float
    noop_before: float
    candidate_retention: float
    noop_retention: float
    acquisition_auc_delta: float
    retention_delta: float
    reward_total: float
    reward_hash: str
    pair_hash: str
    insertion_shock: float
    forgetting: float
    structural_churn: int
    candidate_branch_sha256: str
    noop_branch_sha256: str


_HEURISTIC_PLANS: Final = {
    ArenaLayout.SET: ImplantationPlan((SkillKind.BOTTLENECK_RESIDUAL, SkillKind.GLOBAL_ATTENTION)),
    ArenaLayout.SEQUENCE: ImplantationPlan(
        (SkillKind.CAUSAL_CONV1D, SkillKind.CAUSAL_ATTENTION, SkillKind.GATED_MEMORY)
    ),
    ArenaLayout.GRID: ImplantationPlan((SkillKind.GRID_CONV2D, SkillKind.BOTTLENECK_RESIDUAL)),
}
_PILOT_REWARD_WEIGHTS: Final = RewardWeights(retention=0.35, shock=0.25, churn=0.1)


def _candidate_plans(layout: ArenaLayout) -> tuple[ImplantationPlan, ...]:
    noop = ImplantationPlan()
    if layout is ArenaLayout.SET:
        return (
            noop,
            ImplantationPlan((SkillKind.BOTTLENECK_RESIDUAL,)),
            ImplantationPlan((SkillKind.GLOBAL_ATTENTION,)),
            ImplantationPlan((SkillKind.GATED_MEMORY,)),
            _HEURISTIC_PLANS[layout],
        )
    if layout is ArenaLayout.SEQUENCE:
        return (
            noop,
            ImplantationPlan((SkillKind.CAUSAL_CONV1D,)),
            ImplantationPlan((SkillKind.CAUSAL_ATTENTION,)),
            ImplantationPlan((SkillKind.GATED_MEMORY,)),
            ImplantationPlan((SkillKind.CAUSAL_CONV1D, SkillKind.CAUSAL_ATTENTION)),
            _HEURISTIC_PLANS[layout],
        )
    return (
        noop,
        ImplantationPlan((SkillKind.GRID_CONV2D,)),
        ImplantationPlan((SkillKind.GLOBAL_ATTENTION,)),
        ImplantationPlan((SkillKind.BOTTLENECK_RESIDUAL,)),
        _HEURISTIC_PLANS[layout],
    )


def _plan_action(plan: ImplantationPlan) -> CandidateAction:
    features = torch.zeros(len(SkillKind) + 2, dtype=torch.float32)
    for kind in plan.skills:
        features[tuple(SkillKind).index(kind)] = 1.0
    features[-2] = len(plan.skills) / len(SkillKind)
    features[-1] = sum(_skill_cost(kind) for kind in plan.skills) / 100_000.0
    if not plan.skills:
        return CandidateAction(NOOP_ACTION_ID, OptionKind.NOOP, features)
    label = "+".join(kind.value for kind in plan.skills)
    return CandidateAction(label, OptionKind.EXPRESS, features)


def _skill_cost(kind: SkillKind) -> float:
    return {
        SkillKind.IDENTITY: 0.0,
        SkillKind.BOTTLENECK_RESIDUAL: 1_200.0,
        SkillKind.CAUSAL_CONV1D: 7_000.0,
        SkillKind.GRID_CONV2D: 23_000.0,
        SkillKind.GLOBAL_ATTENTION: 10_000.0,
        SkillKind.CAUSAL_ATTENTION: 10_000.0,
        SkillKind.GATED_MEMORY: 26_000.0,
    }[kind]


def _plan_edit_distance(left: ImplantationPlan, right: ImplantationPlan) -> int:
    """Levenshtein distance over the ordered, unique skill program."""

    previous = list(range(len(right.skills) + 1))
    for left_index, left_skill in enumerate(left.skills, start=1):
        current = [left_index]
        for right_index, right_skill in enumerate(right.skills, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + int(left_skill is not right_skill),
                )
            )
        previous = current
    return previous[-1]


def _set_seed(seed: int) -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_organism(
    seed: int, device: torch.device, config: CapabilityPilotConfig
) -> tuple[GenomePhenotypeOrganism, torch.optim.Optimizer]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        organism = GenomePhenotypeOrganism(LearnedGenome(), FreshPhenotype(2)).to(device)
    groups = organism.parameter_groups()
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["fresh"], "lr": config.phenotype_learning_rate},
            {"params": groups["heritable"], "lr": config.genome_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    return organism, optimizer


def _clone_organism_and_optimizer(
    organism: GenomePhenotypeOrganism,
    optimizer: torch.optim.Optimizer,
    config: CapabilityPilotConfig,
) -> tuple[GenomePhenotypeOrganism, torch.optim.Optimizer]:
    cloned = copy.deepcopy(organism)
    groups = cloned.parameter_groups()
    cloned_optimizer = torch.optim.AdamW(
        [
            {"params": groups["fresh"], "lr": config.phenotype_learning_rate},
            {"params": groups["heritable"], "lr": config.genome_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    cloned_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    return cloned, cloned_optimizer


def _load_genome_components(
    target: LearnedGenome,
    source: Mapping[str, Tensor],
    *,
    include_skill_weights: bool,
    include_regulator: bool,
    include_prototypes: bool,
) -> tuple[str, ...]:
    target_state = target.state_dict()
    loaded: list[str] = []
    for name, value in source.items():
        authorized = (
            (include_skill_weights and name.startswith("library."))
            or (include_regulator and name in {"genes", "regulation"})
            or (include_regulator and name.startswith("gene_affine."))
            or (include_prototypes and name == "prototypes")
        )
        if authorized:
            if name not in target_state or target_state[name].shape != value.shape:
                raise ValueError(f"incompatible inherited genome tensor: {name}")
            target_state[name] = value.detach().clone().to(target_state[name])
            loaded.append(name)
    target.load_state_dict(target_state, strict=True)
    return tuple(sorted(loaded))


def _new_policy(seed: int, device: torch.device, config: CapabilityPilotConfig) -> _PolicyState:
    observation_dimension = len(OBSERVATION_FEATURES)
    action_dimension = len(SkillKind) + 2
    bandit = CausalContextualBandit(
        observation_dimension,
        action_dimension,
        uncertainty_scale=1.0,
        exploration_scale=1.0,
        temperature=0.5,
        max_importance_weight=10.0,
        device="cpu",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 71)
        cql = DiscreteCQLController(
            observation_dimension,
            hidden_dimension=48,
            ensemble_size=3,
            minimum_action_support=1,
            minimum_observation_support=config.bootstrap_controller_updates,
        ).to(device)
    cql_optimizer = torch.optim.AdamW(cql.parameters(), lr=config.controller_learning_rate)
    empty = {layout: ImplantationPlan() for layout in ArenaLayout}
    return _PolicyState(
        plans=copy.deepcopy(empty),
        previous_plans=copy.deepcopy(empty),
        telemetry=TelemetryWindow(maximum_points=16),
        bandit=bandit,
        cql=cql,
        cql_optimizer=cql_optimizer,
        transitions=[],
        actions=[],
        probe_ledger=ProbeConsumptionLedger(),
        committed_layouts=set(),
    )


def _to_primitive(
    batch: Mapping[str, Tensor], layout: ArenaLayout, device: torch.device
) -> PrimitiveBatch:
    values = batch["tokens"].to(device)
    valid = batch["valid"].to(device)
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
        valid=valid,
        coords=canonical_coords(primitive_layout, values.shape[0], like=values),
    )


def _split_layouts(batch: Mapping[str, Tensor]) -> list[tuple[ArenaLayout, dict[str, Tensor]]]:
    layouts = batch["layout"]
    groups: list[tuple[ArenaLayout, dict[str, Tensor]]] = []
    for raw_layout in sorted(set(layouts.tolist())):
        layout = ArenaLayout(int(raw_layout))
        selected = layouts == raw_layout
        groups.append((layout, {name: value[selected] for name, value in batch.items()}))
    return groups


def _forward_with_memory_mode(
    organism: GenomePhenotypeOrganism,
    subset: Mapping[str, Tensor],
    layout: ArenaLayout,
    plan: ImplantationPlan,
    device: torch.device,
    memory_mode: MemoryMode,
) -> PhenotypeOutput:
    """Forward one independent batch with explicit reset or within-example chunk state."""

    primitive = _to_primitive(subset, layout, device)
    if (
        memory_mode is MemoryMode.STATELESS_RESET
        or layout is not ArenaLayout.SEQUENCE
        or SkillKind.GATED_MEMORY not in plan.skills
    ):
        return organism.forward(primitive, plan, None)

    # Samples in the arena are complete independent episodes.  Episodic mode
    # therefore carries state only between two chronological chunks of the same
    # examples and resets before every batch; it never leaks across samples.
    split = primitive.values.shape[1] // 2
    first_valid = primitive.valid.clone()
    first_valid[:, split:] = False
    second_valid = primitive.valid.clone()
    second_valid[:, :split] = False
    first = PrimitiveBatch(
        primitive.values,
        first_valid,
        primitive.role,
        primitive.layout,
        primitive.coords,
        primitive.source_type,
        first_valid.unsqueeze(-1).to(primitive.values.dtype),
    )
    second = PrimitiveBatch(
        primitive.values,
        second_valid,
        primitive.role,
        primitive.layout,
        primitive.coords,
        primitive.source_type,
        second_valid.unsqueeze(-1).to(primitive.values.dtype),
    )
    first_output = organism.forward(first, plan, None)
    return organism.forward(second, plan, first_output.next_memory)


def _train_batch(
    organism: GenomePhenotypeOrganism,
    optimizer: torch.optim.Optimizer,
    batch: Mapping[str, Tensor],
    plans: Mapping[ArenaLayout, ImplantationPlan],
    device: torch.device,
    gradient_clip: float,
    memory_mode: MemoryMode,
) -> tuple[float, float, float, float, int]:
    organism.train()
    optimizer.zero_grad(set_to_none=True)
    weighted_losses: list[Tensor] = []
    correct = 0
    count = 0
    entropy_total = 0.0
    hidden_rms = 0.0
    for layout, subset in _split_layouts(batch):
        target = subset["target"].to(device)
        output = _forward_with_memory_mode(
            organism, subset, layout, plans[layout], device, memory_mode
        )
        loss = functional.cross_entropy(output.logits, target)
        weighted_losses.append(loss * target.numel())
        correct += int((output.logits.argmax(dim=1) == target).sum().item())
        count += int(target.numel())
        entropy_total += predictive_entropy(output.logits) * target.numel()
        hidden_rms += tensor_rms(output.hidden) * target.numel()
    total_loss = torch.stack(weighted_losses).sum() / count
    torch.autograd.backward(total_loss)
    nn.utils.clip_grad_norm_(organism.parameters(), gradient_clip)
    optimizer.step()
    return (
        float(total_loss.detach().item()),
        correct / count,
        entropy_total / count,
        hidden_rms / count,
        count,
    )


@torch.inference_mode()
def _evaluate(
    organism: GenomePhenotypeOrganism,
    dataset: CapabilityDataset,
    plans: Mapping[ArenaLayout, ImplantationPlan],
    device: torch.device,
    *,
    batch_size: int,
    memory_mode: MemoryMode,
) -> dict[Capability, float]:
    organism.eval()
    scores: dict[Capability, float] = {}
    for capability in Capability:
        indices = [
            index
            for index in range(len(dataset))
            if dataset.metadata(index).capability is capability
        ]
        correct = 0
        count = 0
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            samples = [dataset[index] for index in selected]
            batch = {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}
            layout = ArenaLayout(int(batch["layout"][0].item()))
            logits = _forward_with_memory_mode(
                organism, batch, layout, plans[layout], device, memory_mode
            ).logits
            target = batch["target"].to(device)
            correct += int((logits.argmax(dim=1) == target).sum().item())
            count += target.numel()
        scores[capability] = correct / count
    return scores


@torch.inference_mode()
def _evaluate_skill(
    organism: GenomePhenotypeOrganism,
    dataset: CapabilityDataset,
    plans: Mapping[ArenaLayout, ImplantationPlan],
    device: torch.device,
    *,
    batch_size: int,
    memory_mode: MemoryMode,
) -> dict[Capability, float]:
    """Continuous classification skill used only by internal controller probes."""

    organism.eval()
    scores: dict[Capability, float] = {}
    for capability in Capability:
        indices = [
            index
            for index in range(len(dataset))
            if dataset.metadata(index).capability is capability
        ]
        negative_log_likelihood = 0.0
        count = 0
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            samples = [dataset[index] for index in selected]
            batch = {name: torch.stack([sample[name] for sample in samples]) for name in samples[0]}
            layout = ArenaLayout(int(batch["layout"][0].item()))
            logits = _forward_with_memory_mode(
                organism, batch, layout, plans[layout], device, memory_mode
            ).logits
            target = batch["target"].to(device)
            negative_log_likelihood += float(
                functional.cross_entropy(logits, target, reduction="sum").item()
            )
            count += target.numel()
        scores[capability] = 1.0 - negative_log_likelihood / (count * math.log(2.0))
    return scores


def _mean_score(scores: Mapping[Capability, float], capabilities: Sequence[Capability]) -> float:
    return sum(scores[item] for item in capabilities) / len(capabilities)


def _active_parameters(
    organism: GenomePhenotypeOrganism, plans: Mapping[ArenaLayout, ImplantationPlan]
) -> int:
    fresh = sum(parameter.numel() for parameter in organism.phenotype.parameters())
    common = (
        organism.genome.genes.numel()
        + organism.genome.prototypes.numel()
        + organism.genome.regulation.numel()
        + sum(parameter.numel() for parameter in organism.genome.gene_affine.parameters())
    )
    selected = {kind for plan in plans.values() for kind in plan.skills}
    skill_parameters = sum(
        parameter.numel()
        for kind in selected
        for parameter in organism.genome.library.modules_by_kind[kind.value].parameters()
    )
    return fresh + common + skill_parameters


def _plans_for_fixed_condition(
    condition: ControllerCondition,
    generator: torch.Generator,
) -> dict[ArenaLayout, ImplantationPlan]:
    if condition is ControllerCondition.NOOP_SAFE:
        return {layout: ImplantationPlan() for layout in ArenaLayout}
    if condition is ControllerCondition.FIXED_HEURISTIC:
        return copy.deepcopy(_HEURISTIC_PLANS)
    if condition is ControllerCondition.ALL_ACTIVE:
        return {
            layout: ImplantationPlan(
                tuple(
                    kind
                    for kind in SkillKind
                    if kind is not SkillKind.IDENTITY
                    and any(kind in plan.skills for plan in _candidate_plans(layout))
                )
            )
            for layout in ArenaLayout
        }
    if condition is ControllerCondition.RANDOM_SAFE:
        plans: dict[ArenaLayout, ImplantationPlan] = {}
        for layout in ArenaLayout:
            candidates = _candidate_plans(layout)
            index = int(torch.randint(0, len(candidates), (), generator=generator).item())
            plans[layout] = candidates[index]
        return plans
    return {layout: ImplantationPlan() for layout in ArenaLayout}


def _shadow_compare(
    organism: GenomePhenotypeOrganism,
    optimizer: torch.optim.Optimizer,
    current_plans: Mapping[ArenaLayout, ImplantationPlan],
    candidate_plans: Mapping[ArenaLayout, ImplantationPlan],
    batches: Sequence[Mapping[str, Tensor]],
    prequential_probe: CapabilityDataset,
    retention_probe: CapabilityDataset,
    acquisition_capabilities: Sequence[Capability],
    retained_capabilities: Sequence[Capability],
    device: torch.device,
    config: CapabilityPilotConfig,
    pair_hash: str,
    structural_churn: int,
) -> _ShadowResult:
    candidate, candidate_optimizer = _clone_organism_and_optimizer(organism, optimizer, config)
    noop, noop_optimizer = _clone_organism_and_optimizer(organism, optimizer, config)
    paired_rng = capture_rng_state()
    try:
        restore_rng_state(paired_rng)
        candidate_before_scores = _evaluate_skill(
            candidate,
            prequential_probe,
            candidate_plans,
            device,
            batch_size=config.batch_size,
            memory_mode=config.memory_mode,
        )
        for batch in batches:
            _train_batch(
                candidate,
                candidate_optimizer,
                batch,
                candidate_plans,
                device,
                config.gradient_clip,
                config.memory_mode,
            )
        candidate_scores = _evaluate_skill(
            candidate,
            prequential_probe,
            candidate_plans,
            device,
            batch_size=config.batch_size,
            memory_mode=config.memory_mode,
        )
        candidate_retention_scores = _evaluate_skill(
            candidate,
            retention_probe,
            candidate_plans,
            device,
            batch_size=config.batch_size,
            memory_mode=config.memory_mode,
        )

        restore_rng_state(paired_rng)
        noop_before_scores = _evaluate_skill(
            noop,
            prequential_probe,
            current_plans,
            device,
            batch_size=config.batch_size,
            memory_mode=config.memory_mode,
        )
        for batch in batches:
            _train_batch(
                noop,
                noop_optimizer,
                batch,
                current_plans,
                device,
                config.gradient_clip,
                config.memory_mode,
            )
        noop_scores = _evaluate_skill(
            noop,
            prequential_probe,
            current_plans,
            device,
            batch_size=config.batch_size,
            memory_mode=config.memory_mode,
        )
        noop_retention_scores = _evaluate_skill(
            noop,
            retention_probe,
            current_plans,
            device,
            batch_size=config.batch_size,
            memory_mode=config.memory_mode,
        )
    finally:
        # Shadow trials are counterfactual instruments and must not advance the
        # live process RNG regardless of branch order or failure.
        restore_rng_state(paired_rng)
    acquisition_focus = tuple(acquisition_capabilities)
    candidate_score = _mean_score(candidate_scores, acquisition_focus)
    noop_score = _mean_score(noop_scores, acquisition_focus)
    candidate_before = _mean_score(candidate_before_scores, acquisition_focus)
    noop_before = _mean_score(noop_before_scores, acquisition_focus)
    if retained_capabilities:
        retention_focus = tuple(retained_capabilities)
        candidate_retention = _mean_score(candidate_retention_scores, retention_focus)
        noop_retention = _mean_score(noop_retention_scores, retention_focus)
    else:
        candidate_retention = 0.0
        noop_retention = 0.0
    receipt_pre = FutureBlockReceipt(
        prequential_probe.dataset_hash,
        RewardStream.META_PREQUENTIAL,
        True,
        False,
    )
    receipt_retention = FutureBlockReceipt(
        retention_probe.dataset_hash,
        RewardStream.META_RETENTION,
        True,
        False,
    )
    evidence = RewardEvidence(
        pair_sha256=pair_hash,
        prequential_receipt=receipt_pre,
        retention_receipt=receipt_retention,
        acquisition=PairedScoreCurve(
            (0, len(batches)),
            (candidate_before, candidate_score),
            (noop_before, noop_score),
        ),
        candidate_retention=(candidate_retention,),
        noop_retention=(noop_retention,),
        structural_churn=structural_churn,
    )
    reward = compute_audited_reward(evidence, _PILOT_REWARD_WEIGHTS)
    return _ShadowResult(
        candidate_state={
            name: value.detach().clone() for name, value in candidate.state_dict().items()
        },
        candidate_optimizer_state=copy.deepcopy(candidate_optimizer.state_dict()),
        noop_state={name: value.detach().clone() for name, value in noop.state_dict().items()},
        noop_optimizer_state=copy.deepcopy(noop_optimizer.state_dict()),
        candidate_score=candidate_score,
        noop_score=noop_score,
        candidate_before=candidate_before,
        noop_before=noop_before,
        candidate_retention=candidate_retention,
        noop_retention=noop_retention,
        acquisition_auc_delta=reward.acquisition_auc_delta,
        retention_delta=reward.retention_delta,
        reward_total=reward.total,
        reward_hash=reward.audit_sha256,
        pair_hash=pair_hash,
        insertion_shock=reward.insertion_shock,
        forgetting=max(0.0, noop_retention - candidate_retention),
        structural_churn=structural_churn,
        candidate_branch_sha256=state_sha256(
            {"model": candidate.state_dict(), "optimizer": candidate_optimizer.state_dict()}
        ),
        noop_branch_sha256=state_sha256(
            {"model": noop.state_dict(), "optimizer": noop_optimizer.state_dict()}
        ),
    )


def _legal_option_mask(
    *,
    current: ImplantationPlan,
    previous: ImplantationPlan,
    expression_candidate: ImplantationPlan,
    rollback_available: bool,
) -> Tensor:
    """Only actions with implemented state semantics are exposed to lifecycle RL."""

    mask = torch.zeros(len(DEFAULT_OPTIONS), dtype=torch.bool)
    mask[DEFAULT_OPTIONS.index(OptionKind.NOOP)] = True
    mask[DEFAULT_OPTIONS.index(OptionKind.EXPRESS)] = expression_candidate != current
    has_expression = bool(current.skills)
    mask[DEFAULT_OPTIONS.index(OptionKind.DORMANT)] = has_expression
    mask[DEFAULT_OPTIONS.index(OptionKind.PRUNE)] = has_expression
    mask[DEFAULT_OPTIONS.index(OptionKind.ROLLBACK)] = rollback_available and previous != current
    return mask


def _plan_for_option(
    option: OptionKind,
    *,
    current: ImplantationPlan,
    previous: ImplantationPlan,
    expression_candidate: ImplantationPlan,
) -> ImplantationPlan:
    if option in {
        OptionKind.NOOP,
        OptionKind.REUSE,
        OptionKind.MATURE,
        OptionKind.PROTECT,
    }:
        return current
    if option is OptionKind.EXPRESS:
        return expression_candidate
    if option is OptionKind.DORMANT:
        return ImplantationPlan()
    if option is OptionKind.PRUNE:
        return ImplantationPlan(current.skills[:-1])
    if option is OptionKind.ROLLBACK:
        return previous
    raise AssertionError(option)  # pragma: no cover


def _controller_decision(
    *,
    condition: ControllerCondition,
    policy: _PolicyState,
    observation: DetachedObservation,
    layout: ArenaLayout,
    generator: torch.Generator,
) -> tuple[
    ImplantationPlan,
    CandidateAction,
    float,
    float,
    OptionKind,
    bool,
    BanditDecision,
]:
    candidates = _candidate_plans(layout)
    actions = tuple(_plan_action(plan) for plan in candidates)
    bandit_decision = policy.bandit.select(
        observation, actions, exploratory=True, generator=generator
    )
    plan_by_action = {
        action.action_id: plan for action, plan in zip(actions, candidates, strict=True)
    }
    selected_plan = plan_by_action[bandit_decision.action_id]
    selected_action = next(
        action for action in actions if action.action_id == bandit_decision.action_id
    )
    propensity = bandit_decision.propensity
    option = OptionKind.EXPRESS if selected_plan.skills else OptionKind.NOOP
    if option is OptionKind.EXPRESS:
        option_propensity = sum(
            probability
            for action_id, probability in bandit_decision.policy_probabilities.items()
            if action_id != NOOP_ACTION_ID
        )
    else:
        option_propensity = bandit_decision.policy_probabilities.get(NOOP_ACTION_ID, propensity)
    fallback = bandit_decision.fallback_to_noop
    del condition, policy
    return (
        selected_plan,
        selected_action,
        propensity,
        max(option_propensity, 1e-6),
        option,
        fallback,
        bandit_decision,
    )


def _append_telemetry(
    policy: _PolicyState,
    *,
    loss: float,
    score: float,
    entropy: float,
    hidden_rms: float,
    gradient_rms: float,
    active_parameters: int,
    resident_parameters: int,
    global_update: int,
    total_updates: int,
    structural_churn: float,
) -> None:
    del global_update, total_updates
    policy.telemetry.append(
        TelemetryPoint(
            loss=loss,
            score=score,
            predictive_entropy=max(0.0, min(1.0, entropy)),
            novelty=max(0.0, min(1.0, entropy)),
            activation_rms=hidden_rms,
            gradient_rms=gradient_rms,
            retention_delta=0.0,
            parameter_pressure=active_parameters / max(resident_parameters, 1),
            compute_pressure=active_parameters / max(resident_parameters, 1),
            structural_churn=structural_churn,
            # Fixed curriculum time is a hidden task identifier.  The pilot
            # keeps the frozen feature for ABI stability but ablates its value.
            age_fraction=0.0,
        )
    )


def _observation_payload(observation: DetachedObservation) -> dict[str, JsonValue]:
    vector = [float(value) for value in observation.vector.detach().cpu().tolist()]
    return {
        "schema_sha256": observation.schema_sha256,
        "feature_names": list(observation.feature_names),
        "vector": cast(list[JsonValue], vector),
        "vector_sha256": json_sha256(cast(JsonValue, vector)),
    }


def _legal_actions_payload(mask: Tensor) -> dict[str, JsonValue]:
    return {
        "options": [option.value for option in DEFAULT_OPTIONS],
        "mask": [bool(value) for value in mask.detach().cpu().tolist()],
    }


def _bandit_payload(decision: BanditDecision | None) -> JsonValue:
    if decision is None:
        return None
    return {
        "selected_action": decision.action_id,
        "fallback": decision.fallback_to_noop,
        "exploratory": decision.exploratory,
        "propensity": decision.propensity,
        "estimates": [
            {
                "action_id": estimate.action_id,
                "mean": estimate.mean,
                "uncertainty": estimate.uncertainty,
                "lower_confidence_bound": estimate.lower_confidence_bound,
            }
            for estimate in decision.estimates
        ],
        "policy_probabilities": dict(sorted(decision.policy_probabilities.items())),
    }


def _cql_payload(decision: CQLDecision | None) -> JsonValue:
    if decision is None:
        return None
    lcb = decision.advantage_lower_confidence_bound
    return {
        "selected_option": decision.option.value,
        "fallback": decision.fallback_to_noop,
        "advantage_lcb": lcb if math.isfinite(lcb) else None,
        "out_of_support": decision.out_of_support,
        "selected_action_support": decision.selected_action_support,
        "mean_q": dict(sorted(decision.mean_q.items())),
        "uncertainty_q": dict(sorted(decision.uncertainty_q.items())),
    }


def _constraint_budget(config: CapabilityPilotConfig) -> ConstraintBudget:
    return ConstraintBudget(
        max_resident_parameters=config.maximum_resident_parameters,
        max_active_parameters=config.maximum_active_parameters,
        max_training_macs=int(config.maximum_training_macs),
        max_inference_macs=int(config.maximum_search_macs),
        max_vram_bytes=1_000_000_000,
        max_structural_actions=config.maximum_structural_actions,
        max_insertion_shock=config.maximum_insertion_shock,
        max_forgetting=config.maximum_forgetting,
    )


def _constraint_payload(
    budget: ConstraintBudget,
    observation: ConstraintObservation,
    report: ConstraintReport,
) -> dict[str, JsonValue]:
    return {
        "budget": cast(dict[str, JsonValue], asdict(budget)),
        "observation": cast(dict[str, JsonValue], asdict(observation)),
        "margins": cast(dict[str, JsonValue], dict(report.margins)),
        "violations": [
            cast(dict[str, JsonValue], asdict(violation)) for violation in report.violations
        ],
        "feasible": report.feasible,
        "audit_sha256": report.audit_sha256,
    }


def _reward_payload(
    shadow: _ShadowResult,
    *,
    prequential_block_sha256: str,
    retention_block_sha256: str,
) -> dict[str, JsonValue]:
    return {
        "pair_sha256": shadow.pair_hash,
        "prequential_block_sha256": prequential_block_sha256,
        "retention_block_sha256": retention_block_sha256,
        "candidate_before": shadow.candidate_before,
        "candidate_after": shadow.candidate_score,
        "noop_before": shadow.noop_before,
        "noop_after": shadow.noop_score,
        "candidate_retention": shadow.candidate_retention,
        "noop_retention": shadow.noop_retention,
        "acquisition_auc_delta": shadow.acquisition_auc_delta,
        "retention_delta": shadow.retention_delta,
        "insertion_shock": shadow.insertion_shock,
        "structural_churn": shadow.structural_churn,
        "weights": cast(dict[str, JsonValue], asdict(_PILOT_REWARD_WEIGHTS)),
        "total": shadow.reward_total,
        "audit_sha256": shadow.reward_hash,
    }


def _system_state_sha256(
    organism: GenomePhenotypeOrganism,
    optimizer: torch.optim.Optimizer,
    policy: _PolicyState,
) -> str:
    return state_sha256(
        {
            "model": organism.state_dict(),
            "optimizer": optimizer.state_dict(),
            "plans": {layout.name: plan.to_dict() for layout, plan in policy.plans.items()},
            "previous_plans": {
                layout.name: plan.to_dict() for layout, plan in policy.previous_plans.items()
            },
            "bandit": policy.bandit.state_dict(),
            "cql": policy.cql.state_dict(),
            "cql_optimizer": policy.cql_optimizer.state_dict(),
            "telemetry": policy.telemetry.state_dict(),
            "transitions": policy.transitions,
            "probe_ledger": policy.probe_ledger.state_dict(),
            "committed_layouts": tuple(sorted(layout.name for layout in policy.committed_layouts)),
            "decision_count": policy.decision_count,
        }
    )


def _factual_option_reward(
    shadow: _ShadowResult,
    *,
    executed_action: OptionKind,
    accepted: bool,
) -> dict[str, JsonValue]:
    """Build CQL evidence from only the branch that entered the live state.

    Candidate-minus-NOOP potential outcomes remain exclusive to the causal
    bandit. Lifecycle replay receives the within-branch adaptation change and
    the structural cost that actually occurred; constraints remain separate.
    """

    if accepted:
        score_before = shadow.candidate_before
        score_after = shadow.candidate_score
        structural_churn = shadow.structural_churn
        deployed_branch_sha256 = shadow.candidate_branch_sha256
    else:
        score_before = shadow.noop_before
        score_after = shadow.noop_score
        structural_churn = 0
        deployed_branch_sha256 = shadow.noop_branch_sha256
    adaptation_delta = score_after - score_before
    total = adaptation_delta - _PILOT_REWARD_WEIGHTS.churn * structural_churn
    evidence: dict[str, JsonValue] = {
        "schema_version": "phase5-sol1-factual-option-reward-v2",
        "source": "DEPLOYED_BRANCH_ONLY",
        "executed_action": executed_action.value,
        "accepted": accepted,
        "score_before": score_before,
        "score_after": score_after,
        "adaptation_delta": adaptation_delta,
        "structural_churn": structural_churn,
        "churn_weight": _PILOT_REWARD_WEIGHTS.churn,
        "total": total,
        "deployed_branch_sha256": deployed_branch_sha256,
    }
    evidence["audit_sha256"] = json_sha256(evidence)
    return evidence


def _finalize_pending_transition(
    policy: _PolicyState,
    *,
    next_observation: DetachedObservation,
    next_legal_actions: Tensor,
    global_update: int,
    terminal: bool,
    ledger: ResourceLedger,
    stage: str,
    condition: ControllerCondition,
    config: CapabilityPilotConfig,
) -> None:
    pending = policy.pending_transition
    if pending is None:
        return
    duration = pending.base_duration + max(0, global_update - pending.start_global_update)
    transition = OptionTransition(
        observation=pending.observation,
        action=pending.action,
        reward=pending.reward,
        next_observation=next_observation,
        terminal=terminal,
        duration=duration,
        behavior_propensity=pending.behavior_propensity,
        legal_actions=pending.legal_actions,
        next_legal_actions=next_legal_actions,
        reward_audit_sha256=pending.reward_audit_sha256,
        constraint_audit_sha256=pending.constraint_audit_sha256,
        constraints_feasible=pending.constraints_feasible,
    )
    policy.transitions.append(transition)
    feasible = [item for item in policy.transitions if item.constraints_feasible]
    update_payload: dict[str, JsonValue] | None = None
    if len(feasible) >= config.bootstrap_controller_updates:
        update_batch = (
            feasible if len(feasible) == config.bootstrap_controller_updates else [feasible[-1]]
        )
        stats = policy.cql.update_batch(update_batch, policy.cql_optimizer)
        update_payload = {
            "loss": stats.loss,
            "td_loss": stats.temporal_difference_loss,
            "conservative_penalty": stats.conservative_penalty,
        }
        controller_parameters = sum(parameter.numel() for parameter in policy.cql.parameters())
        ledger.record(
            ResourceKind.CONTROLLER_BACKWARD_MAC,
            float(3 * controller_parameters * len(update_batch)),
            stage=stage,
            condition=condition.value,
        )
    transition_payload: dict[str, JsonValue] = {
        "action": pending.action.value,
        "reward": pending.reward,
        "duration": duration,
        "terminal": terminal,
        "behavior_propensity": pending.behavior_propensity,
        "next_observation_sha256": _observation_payload(next_observation)["vector_sha256"],
        "reward_audit_sha256": pending.reward_audit_sha256,
        "factual_reward": pending.factual_reward,
        "constraint_audit_sha256": pending.constraint_audit_sha256,
        "constraints_feasible": pending.constraints_feasible,
        "cql_update": update_payload,
    }
    policy.actions[pending.action_audit_index]["transition"] = transition_payload
    policy.pending_transition = None


def _counterbalanced_stages(
    acquisition: tuple[CurriculumStage, ...],
    recovery: tuple[CurriculumStage, ...],
    *,
    seed: int,
) -> tuple[tuple[CurriculumStage, ...], tuple[CurriculumStage, ...], tuple[int, ...]]:
    if len(acquisition) != 5 or len(recovery) != 5:
        raise ValueError("the capability pilot requires four stages plus a revisit")
    base = (0, 1, 2, 3)
    rotation = seed % len(base)
    order = base[rotation:] + base[:rotation]
    if (seed // len(base)) % 2:
        order = tuple(reversed(order))

    def reordered(source: tuple[CurriculumStage, ...]) -> tuple[CurriculumStage, ...]:
        body = tuple(source[index] for index in order)
        first = body[0]
        revisit = CurriculumStage(
            name=f"REVISIT_{first.name}",
            capabilities=first.capabilities,
            updates=source[-1].updates,
        )
        return (*body, revisit)

    return reordered(acquisition), reordered(recovery), order


def _run_training_pass(
    organism: GenomePhenotypeOrganism,
    optimizer: torch.optim.Optimizer,
    policy: _PolicyState,
    condition: ControllerCondition,
    stages: tuple[CurriculumStage, ...],
    train_dataset: CapabilityDataset,
    evaluation_dataset: CapabilityDataset,
    device: torch.device,
    seed: int,
    config: CapabilityPilotConfig,
    ledger: ResourceLedger,
    *,
    learn_controller: bool,
    initialize_fixed_plans: bool,
) -> tuple[dict[Capability, list[tuple[int, float]]], int]:
    generator = torch.Generator().manual_seed(seed + 101)
    fixed_condition = condition in {
        ControllerCondition.NOOP_SAFE,
        ControllerCondition.FIXED_HEURISTIC,
        ControllerCondition.RANDOM_SAFE,
        ControllerCondition.ALL_ACTIVE,
    }
    if fixed_condition and initialize_fixed_plans:
        policy.plans = _plans_for_fixed_condition(condition, generator)
        policy.previous_plans = copy.deepcopy(policy.plans)
        policy.committed_layouts.clear()
    curves: dict[Capability, list[tuple[int, float]]] = {
        capability: [] for capability in Capability
    }
    initial = _evaluate(
        organism,
        evaluation_dataset,
        policy.plans,
        device,
        batch_size=config.batch_size,
        memory_mode=config.memory_mode,
    )
    for capability, value in initial.items():
        curves[capability].append((0, value))
    global_update = 0
    total_updates = sum(stage.updates for stage in stages)
    retained: list[Capability] = []

    for stage_index, stage in enumerate(stages):
        view = StageDataset(train_dataset, stage.capabilities)
        stream = CheckpointableBatchStream(
            view,
            dataset_hash=view.dataset_hash,
            batch_size=config.batch_size,
            seed=seed + 10_003 * (stage_index + 1),
        )
        shadow_view = StageDataset(train_dataset, stage.capabilities)
        shadow_stream = CheckpointableBatchStream(
            shadow_view,
            dataset_hash=shadow_view.dataset_hash,
            batch_size=config.batch_size,
            seed=seed + 50_021 * (stage_index + 1),
        )
        for local_update in range(stage.updates):
            batch = cast(Mapping[str, Tensor], stream.next_batch())
            loss, score, entropy, hidden_rms, examples = _train_batch(
                organism,
                optimizer,
                batch,
                policy.plans,
                device,
                config.gradient_clip,
                config.memory_mode,
            )
            global_update += 1
            active = _active_parameters(organism, policy.plans)
            resident = sum(parameter.numel() for parameter in organism.parameters())
            ledger.observe_active_parameters(active)
            mac_proxy = float(3 * active * examples)
            ledger.record(
                ResourceKind.TASK_FORWARD_MAC,
                mac_proxy / 3.0,
                stage=stage.name,
                condition=condition.value,
            )
            ledger.record(
                ResourceKind.TASK_BACKWARD_MAC,
                2.0 * mac_proxy / 3.0,
                stage=stage.name,
                condition=condition.value,
            )
            ledger.record(
                ResourceKind.PARAMETER_STEP,
                float(active),
                stage=stage.name,
                condition=condition.value,
            )
            gradient_rms = module_gradient_rms(list(organism.parameters()))
            _append_telemetry(
                policy,
                loss=loss,
                score=score,
                entropy=entropy,
                hidden_rms=hidden_rms,
                gradient_rms=gradient_rms,
                active_parameters=active,
                resident_parameters=resident,
                global_update=global_update,
                total_updates=total_updates,
                structural_churn=0.0,
            )

            learned_condition = condition in {
                ControllerCondition.BANDIT_ONLY,
                ControllerCondition.LIFECYCLE_CQL,
            }
            if (local_update + 1) % config.decision_interval == 0:
                observation = policy.telemetry.observation()
                layouts = sorted(
                    {ArenaLayout(int(value)) for value in batch["layout"].tolist()},
                    key=int,
                )
                layout = layouts[policy.decision_count % len(layouts)]

                if not learn_controller:
                    if learned_condition:
                        pre_state_sha256 = _system_state_sha256(organism, optimizer, policy)
                        pre_plan_sha256 = policy.plans[layout].sha256()
                        candidates = _candidate_plans(layout)
                        actions = tuple(_plan_action(plan) for plan in candidates)
                        by_action = {
                            action.action_id: plan
                            for action, plan in zip(actions, candidates, strict=True)
                        }
                        bandit_deployment = policy.bandit.select(
                            observation, actions, exploratory=False
                        )
                        controller_forward = policy.bandit.design_dimension * len(actions)
                        expression = by_action[bandit_deployment.action_id]
                        option = (
                            OptionKind.NOOP
                            if bandit_deployment.action_id == NOOP_ACTION_ID
                            else OptionKind.EXPRESS
                        )
                        bandit_fallback = bandit_deployment.fallback_to_noop
                        fallback = bandit_fallback
                        cql_deployment: CQLDecision | None = None
                        expression_for_cql = policy.plans[layout] if bandit_fallback else expression
                        legal = _legal_option_mask(
                            current=policy.plans[layout],
                            previous=policy.previous_plans[layout],
                            expression_candidate=expression_for_cql,
                            rollback_available=layout in policy.committed_layouts,
                        )
                        if condition is ControllerCondition.LIFECYCLE_CQL:
                            cql_deployment = policy.cql.select(observation, legal)
                            controller_forward += sum(
                                parameter.numel() for parameter in policy.cql.parameters()
                            )
                            option = cql_deployment.option
                            fallback = cql_deployment.fallback_to_noop
                            if option is OptionKind.EXPRESS and bandit_fallback:
                                fallback = True
                        candidate_plan = _plan_for_option(
                            option,
                            current=policy.plans[layout],
                            previous=policy.previous_plans[layout],
                            expression_candidate=expression,
                        )
                        proposed_plan = candidate_plan
                        if fallback:
                            proposed_plan = policy.plans[layout]
                        changed = proposed_plan != policy.plans[layout]
                        resource_state = ledger.snapshot()
                        budget = _constraint_budget(config)
                        candidate_observation = ConstraintObservation(
                            resident_parameters=resident,
                            active_parameters=_active_parameters(
                                organism,
                                {**policy.plans, layout: proposed_plan},
                            ),
                            training_macs=int(resource_state.training_macs),
                            inference_macs=int(resource_state.search_macs),
                            vram_bytes=(
                                int(torch.cuda.max_memory_allocated(device))
                                if device.type == "cuda"
                                else 0
                            ),
                            structural_actions=(resource_state.structural_actions + int(changed)),
                            insertion_shock=0.0,
                            forgetting=0.0,
                        )
                        candidate_report = evaluate_constraints(budget, candidate_observation)
                        accept = changed and not fallback and candidate_report.feasible
                        shield_reason = "ACCEPTED"
                        if not accept:
                            if fallback:
                                shield_reason = "LCB_OR_BANDIT_FALLBACK"
                            elif not candidate_report.feasible:
                                shield_reason = "CONSTRAINT_SHIELD"
                            else:
                                shield_reason = "NO_CHANGE"
                            proposed_plan = policy.plans[layout]
                        if accept:
                            policy.previous_plans[layout] = policy.plans[layout]
                            policy.plans[layout] = proposed_plan
                            policy.committed_layouts.add(layout)
                            ledger.record(
                                ResourceKind.STRUCTURAL_ACTION,
                                1.0,
                                stage=stage.name,
                                condition=condition.value,
                            )
                        factual_state = ledger.snapshot()
                        factual_observation = ConstraintObservation(
                            resident_parameters=resident,
                            active_parameters=_active_parameters(organism, policy.plans),
                            training_macs=int(factual_state.training_macs),
                            inference_macs=int(factual_state.search_macs),
                            vram_bytes=(
                                int(torch.cuda.max_memory_allocated(device))
                                if device.type == "cuda"
                                else 0
                            ),
                            structural_actions=factual_state.structural_actions,
                            insertion_shock=0.0,
                            forgetting=0.0,
                        )
                        factual_report = evaluate_constraints(budget, factual_observation)
                        ledger.record(
                            ResourceKind.CONTROLLER_FORWARD_MAC,
                            float(controller_forward),
                            stage=stage.name,
                            condition=condition.value,
                        )
                        post_state_sha256 = _system_state_sha256(organism, optimizer, policy)
                        policy.actions.append(
                            {
                                "schema_version": ACTION_AUDIT_SCHEMA,
                                "decision": policy.decision_count,
                                "pass": "RECOVERY_DEPLOYMENT",
                                "stage": stage.name,
                                "global_update": global_update,
                                "layout": layout.name,
                                "proposal": {
                                    "action_id": bandit_deployment.action_id,
                                    "option": option.value,
                                    "plan_sha256": candidate_plan.sha256(),
                                },
                                "execution": {
                                    "option": (option.value if accept else OptionKind.NOOP.value),
                                    "accepted": accept,
                                    "shield_reason": shield_reason,
                                    "plan_sha256": policy.plans[layout].sha256(),
                                },
                                "observation": _observation_payload(observation),
                                "legal_actions": _legal_actions_payload(legal),
                                "behavior": {
                                    "action_propensity": bandit_deployment.propensity,
                                    "option_propensity": 1.0,
                                    "fallback": fallback,
                                },
                                "reward": None,
                                "constraints": {
                                    "candidate": _constraint_payload(
                                        budget,
                                        candidate_observation,
                                        candidate_report,
                                    ),
                                    "factual": _constraint_payload(
                                        budget,
                                        factual_observation,
                                        factual_report,
                                    ),
                                },
                                "controller": {
                                    "bandit": _bandit_payload(bandit_deployment),
                                    "cql": _cql_payload(cql_deployment),
                                },
                                "state": {
                                    "pre_state_sha256": pre_state_sha256,
                                    "post_state_sha256": post_state_sha256,
                                    "pre_plan_sha256": pre_plan_sha256,
                                    "post_plan_sha256": policy.plans[layout].sha256(),
                                    "candidate_branch_sha256": None,
                                    "noop_branch_sha256": None,
                                    "shadow_batches_sha256": None,
                                    "rng_sha256": None,
                                },
                                "transition": None,
                                "resource_sham": False,
                            }
                        )
                        policy.decision_count += 1
                    continue

                if learned_condition:
                    (
                        expression_plan,
                        selected_action,
                        propensity,
                        option_propensity,
                        option,
                        fallback,
                        bandit_decision,
                    ) = _controller_decision(
                        condition=condition,
                        policy=policy,
                        observation=observation,
                        layout=layout,
                        generator=generator,
                    )
                    ledger.record(
                        ResourceKind.CONTROLLER_FORWARD_MAC,
                        float(policy.bandit.design_dimension * len(_candidate_plans(layout))),
                        stage=stage.name,
                        condition=condition.value,
                    )
                else:
                    expression_plan = policy.plans[layout]
                    selected_action = _plan_action(ImplantationPlan())
                    propensity = 1.0
                    option_propensity = 1.0
                    option = OptionKind.NOOP
                    fallback = False
                    bandit_decision = None

                if selected_action.option is OptionKind.NOOP:
                    expression_plan = policy.plans[layout]
                behavior_fallback = fallback

                legal_before = _legal_option_mask(
                    current=policy.plans[layout],
                    previous=policy.previous_plans[layout],
                    expression_candidate=expression_plan,
                    rollback_available=layout in policy.committed_layouts,
                )
                if condition is ControllerCondition.LIFECYCLE_CQL:
                    _finalize_pending_transition(
                        policy,
                        next_observation=observation,
                        next_legal_actions=legal_before,
                        global_update=global_update,
                        terminal=False,
                        ledger=ledger,
                        stage=stage.name,
                        condition=condition,
                        config=config,
                    )
                cql_deployment_decision: CQLDecision | None = None
                if condition is ControllerCondition.LIFECYCLE_CQL:
                    legal_indices = torch.nonzero(legal_before, as_tuple=False).flatten()
                    behavior_index = int(
                        torch.randint(0, len(legal_indices), (), generator=generator).item()
                    )
                    option_index = int(legal_indices[behavior_index].item())
                    option = DEFAULT_OPTIONS[option_index]
                    option_propensity = 1.0 / len(legal_indices)
                    cql_deployment_decision = policy.cql.select(observation, legal_before)
                    ledger.record(
                        ResourceKind.CONTROLLER_FORWARD_MAC,
                        float(sum(parameter.numel() for parameter in policy.cql.parameters())),
                        stage=stage.name,
                        condition=condition.value,
                    )

                candidate_plan = _plan_for_option(
                    option,
                    current=policy.plans[layout],
                    previous=policy.previous_plans[layout],
                    expression_candidate=expression_plan,
                )
                proposed = dict(policy.plans)
                proposed[layout] = candidate_plan
                shadow_batches = [
                    cast(Mapping[str, Tensor], shadow_stream.next_batch())
                    for _ in range(config.shadow_updates)
                ]
                probe_seed = seed + 700_001 + policy.decision_count * 20_003
                prequential_probe = CapabilityDataset(
                    DiscoverySplit.INNER_PROBE,
                    generation_seed=probe_seed,
                    pairs_per_capability=config.controller_probe_pairs,
                )
                retention_probe = CapabilityDataset(
                    DiscoverySplit.INNER_PROBE,
                    generation_seed=probe_seed + 1,
                    pairs_per_capability=config.controller_probe_pairs,
                )
                policy.probe_ledger.consume(prequential_probe.dataset_hash)
                policy.probe_ledger.consume(retention_probe.dataset_hash)
                pre_state_sha256 = _system_state_sha256(organism, optimizer, policy)
                pre_plan_sha256 = policy.plans[layout].sha256()
                shadow_batches_sha256 = state_sha256(tuple(shadow_batches))
                paired_rng_snapshot: RNGSnapshot = capture_rng_state()
                rng_sha256 = state_sha256(paired_rng_snapshot)
                pair_hash = state_sha256(
                    {
                        "seed": seed,
                        "stage_index": stage_index,
                        "local_update": local_update,
                        "layout": layout.name,
                        "action": selected_action.action_id,
                        "option": option.value,
                        "pre_state_sha256": pre_state_sha256,
                        "pre_plan_sha256": pre_plan_sha256,
                        "candidate_plan_sha256": candidate_plan.sha256(),
                        "shadow_batches_sha256": shadow_batches_sha256,
                        "rng_sha256": rng_sha256,
                        "prequential": prequential_probe.dataset_hash,
                        "retention": retention_probe.dataset_hash,
                    }
                )
                structural_churn = _plan_edit_distance(policy.plans[layout], candidate_plan)
                shadow = _shadow_compare(
                    organism,
                    optimizer,
                    policy.plans,
                    proposed,
                    shadow_batches,
                    prequential_probe,
                    retention_probe,
                    stage.capabilities,
                    tuple(retained),
                    device,
                    config,
                    pair_hash,
                    structural_churn,
                )
                shadow_active = max(active, _active_parameters(organism, proposed))
                ledger.record(
                    ResourceKind.SHADOW_PROBE_MAC,
                    float(2 * config.shadow_updates * shadow_active * config.batch_size * 3),
                    stage=stage.name,
                    condition=condition.value,
                )
                resource_state = ledger.snapshot()
                constraint_budget = _constraint_budget(config)
                candidate_constraint_observation = ConstraintObservation(
                    resident_parameters=resident,
                    active_parameters=shadow_active,
                    training_macs=int(resource_state.training_macs),
                    inference_macs=int(resource_state.search_macs),
                    vram_bytes=(
                        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                    ),
                    structural_actions=(
                        resource_state.structural_actions
                        + int(proposed[layout] != policy.plans[layout])
                    ),
                    insertion_shock=shadow.insertion_shock,
                    forgetting=shadow.forgetting,
                )
                constraint_report = evaluate_constraints(
                    constraint_budget, candidate_constraint_observation
                )

                if (
                    learned_condition
                    and constraint_report.feasible
                    and option is OptionKind.EXPRESS
                    and selected_action.option is not OptionKind.NOOP
                ):
                    outcome = PairedBanditOutcome(
                        observation=observation,
                        candidate=selected_action,
                        candidate_return=shadow.candidate_score,
                        noop_return=shadow.noop_score,
                        behavior_propensity=propensity,
                        pair_hash=pair_hash,
                    )
                    policy.bandit.update(outcome)
                    ledger.record(
                        ResourceKind.CONTROLLER_BACKWARD_MAC,
                        float(policy.bandit.design_dimension**2),
                        stage=stage.name,
                        condition=condition.value,
                    )

                changed = candidate_plan != policy.plans[layout]
                accept = (
                    learned_condition
                    and changed
                    and shadow.reward_total > 0.0
                    and constraint_report.feasible
                )
                if accept:
                    organism.load_state_dict(shadow.candidate_state, strict=True)
                    optimizer.load_state_dict(shadow.candidate_optimizer_state)
                    policy.previous_plans[layout] = policy.plans[layout]
                    policy.plans[layout] = candidate_plan
                    policy.committed_layouts.add(layout)
                    ledger.record(
                        ResourceKind.STRUCTURAL_ACTION,
                        1.0,
                        stage=stage.name,
                        condition=condition.value,
                    )
                else:
                    organism.load_state_dict(shadow.noop_state, strict=True)
                    optimizer.load_state_dict(shadow.noop_optimizer_state)

                factual_resource_state = ledger.snapshot()
                factual_constraint_observation = ConstraintObservation(
                    resident_parameters=resident,
                    active_parameters=_active_parameters(organism, policy.plans),
                    training_macs=int(factual_resource_state.training_macs),
                    inference_macs=int(factual_resource_state.search_macs),
                    vram_bytes=(
                        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                    ),
                    structural_actions=factual_resource_state.structural_actions,
                    insertion_shock=shadow.insertion_shock if accept else 0.0,
                    forgetting=shadow.forgetting if accept else 0.0,
                )
                factual_constraint_report = evaluate_constraints(
                    constraint_budget, factual_constraint_observation
                )

                last = policy.telemetry.points[-1]
                _append_telemetry(
                    policy,
                    loss=last.loss,
                    score=shadow.candidate_score if accept else shadow.noop_score,
                    entropy=last.predictive_entropy,
                    hidden_rms=last.activation_rms,
                    gradient_rms=last.gradient_rms,
                    active_parameters=_active_parameters(organism, policy.plans),
                    resident_parameters=resident,
                    global_update=global_update,
                    total_updates=total_updates,
                    structural_churn=float(accept),
                )
                post_state_sha256 = _system_state_sha256(organism, optimizer, policy)
                shield_reason = "ACCEPTED"
                if not accept:
                    if not learned_condition:
                        shield_reason = "RESOURCE_SHAM_NOOP"
                    elif not constraint_report.feasible:
                        shield_reason = "CONSTRAINT_SHIELD"
                    elif shadow.reward_total <= 0.0:
                        shield_reason = "NONPOSITIVE_REWARD_SHIELD"
                    elif fallback:
                        shield_reason = "CONTROLLER_FALLBACK"
                    else:
                        shield_reason = "NO_CHANGE"
                executed_option = option if accept else OptionKind.NOOP
                action_index = len(policy.actions)
                policy.actions.append(
                    {
                        "schema_version": ACTION_AUDIT_SCHEMA,
                        "decision": policy.decision_count,
                        "pass": "ACQUISITION_DISCOVERY",
                        "stage": stage.name,
                        "global_update": global_update,
                        "layout": layout.name,
                        "proposal": {
                            "action_id": selected_action.action_id,
                            "option": option.value,
                            "plan_sha256": candidate_plan.sha256(),
                        },
                        "execution": {
                            "option": executed_option.value,
                            "accepted": accept,
                            "shield_reason": shield_reason,
                            "plan_sha256": policy.plans[layout].sha256(),
                        },
                        "observation": _observation_payload(observation),
                        "legal_actions": _legal_actions_payload(legal_before),
                        "behavior": {
                            "action_propensity": propensity,
                            "option_propensity": option_propensity,
                            "fallback": behavior_fallback,
                        },
                        "reward": _reward_payload(
                            shadow,
                            prequential_block_sha256=prequential_probe.dataset_hash,
                            retention_block_sha256=retention_probe.dataset_hash,
                        ),
                        "constraints": {
                            "candidate": _constraint_payload(
                                constraint_budget,
                                candidate_constraint_observation,
                                constraint_report,
                            ),
                            "factual": _constraint_payload(
                                constraint_budget,
                                factual_constraint_observation,
                                factual_constraint_report,
                            ),
                        },
                        "controller": {
                            "bandit": _bandit_payload(bandit_decision),
                            "cql": _cql_payload(cql_deployment_decision),
                        },
                        "state": {
                            "pre_state_sha256": pre_state_sha256,
                            "post_state_sha256": post_state_sha256,
                            "pre_plan_sha256": pre_plan_sha256,
                            "post_plan_sha256": policy.plans[layout].sha256(),
                            "candidate_branch_sha256": shadow.candidate_branch_sha256,
                            "noop_branch_sha256": shadow.noop_branch_sha256,
                            "shadow_batches_sha256": shadow_batches_sha256,
                            "rng_sha256": rng_sha256,
                        },
                        "transition": None,
                        "resource_sham": not learned_condition,
                    }
                )
                if condition is ControllerCondition.LIFECYCLE_CQL:
                    factual_reward_payload = _factual_option_reward(
                        shadow,
                        executed_action=executed_option,
                        accepted=accept,
                    )
                    factual_reward = cast(float, factual_reward_payload["total"])
                    factual_reward_hash = cast(str, factual_reward_payload["audit_sha256"])
                    policy.pending_transition = _PendingTransition(
                        observation=observation,
                        action=executed_option,
                        reward=factual_reward,
                        behavior_propensity=(option_propensity if accept else 1.0),
                        legal_actions=legal_before,
                        factual_reward=factual_reward_payload,
                        reward_audit_sha256=factual_reward_hash,
                        constraint_audit_sha256=(factual_constraint_report.audit_sha256),
                        constraints_feasible=factual_constraint_report.feasible,
                        start_global_update=global_update,
                        base_duration=config.shadow_updates,
                        action_audit_index=action_index,
                    )
                policy.decision_count += 1

        retained.extend(item for item in stage.capabilities if item not in retained)
        boundary = _evaluate(
            organism,
            evaluation_dataset,
            policy.plans,
            device,
            batch_size=config.batch_size,
            memory_mode=config.memory_mode,
        )
        for capability, value in boundary.items():
            curves[capability].append((global_update, value))
    if condition is ControllerCondition.LIFECYCLE_CQL and policy.pending_transition is not None:
        terminal_legal = torch.zeros(len(DEFAULT_OPTIONS), dtype=torch.bool)
        terminal_legal[DEFAULT_OPTIONS.index(OptionKind.NOOP)] = True
        _finalize_pending_transition(
            policy,
            next_observation=policy.telemetry.observation(),
            next_legal_actions=terminal_legal,
            global_update=global_update,
            terminal=True,
            ledger=ledger,
            stage=stages[-1].name,
            condition=condition,
            config=config,
        )
    return curves, global_update


def _auc(curve: Sequence[tuple[int, float]]) -> float:
    if len(curve) < 2:
        return curve[0][1]
    area = 0.0
    for (left_step, left), (right_step, right) in pairwise(curve):
        area += (right_step - left_step) * (left + right) / 2.0
    return area / (curve[-1][0] - curve[0][0])


def _steps_to_threshold(curve: Sequence[tuple[int, float]], threshold: float) -> int | None:
    for step, value in curve:
        if value >= threshold:
            return step
    return None


def _source_tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((root / "src" / "neurodev_phase5sol1").glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _json_config_sha256(config: CapabilityPilotConfig) -> str:
    encoded = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def run_capability_pilot(
    *,
    seed: int,
    controller_condition: ControllerCondition,
    recovery_condition: RecoveryCondition,
    device: torch.device | str,
    config: CapabilityPilotConfig | None = None,
    phase_root: Path | None = None,
) -> DiscoveryRunArtifact:
    """Run acquisition, frozen inference and fresh-body recovery.

    The returned artifact remains in memory until the caller explicitly writes it.
    """

    resolved = CapabilityPilotConfig() if config is None else config
    resolved_root = (
        Path(__file__).resolve().parents[2] if phase_root is None else phase_root.resolve()
    )
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    _set_seed(seed)
    source_sha256_start = _source_tree_sha256(resolved_root)
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
        torch.cuda.reset_peak_memory_stats(target_device)
    started = time.perf_counter()
    arena = CapabilityArena(
        generation_seed=seed + 5_910_101,
        pairs_per_capability=resolved.pairs_per_capability,
    )
    arena.audit()
    recovery_train_dataset = CapabilityDataset(
        DiscoverySplit.TRAIN,
        generation_seed=seed + 9_910_103,
        pairs_per_capability=resolved.pairs_per_capability,
    )
    recovery_train_dataset.audit_integrity()
    if recovery_train_dataset.dataset_hash in {
        arena.dataset(split).dataset_hash for split in DiscoverySplit
    }:
        raise RuntimeError("recovery training stream overlaps an arena split hash")
    acquisition_stages, recovery_stages, stage_order = _counterbalanced_stages(
        resolved.stages,
        resolved.recovery_stages,
        seed=seed,
    )
    organism, optimizer = _build_organism(seed + 1_000, target_device, resolved)
    policy = _new_policy(seed + 2_000, target_device, resolved)
    resident = sum(parameter.numel() for parameter in organism.parameters())
    ledger = ResourceLedger(resident)

    acquisition_curves, _ = _run_training_pass(
        organism,
        optimizer,
        policy,
        controller_condition,
        acquisition_stages,
        arena.dataset(DiscoverySplit.TRAIN),
        arena.dataset(DiscoverySplit.ACQUISITION_REPORT),
        target_device,
        seed + 3_000,
        resolved,
        ledger,
        learn_controller=True,
        initialize_fixed_plans=True,
    )
    acquired_genome = organism.genome.heritable_state_dict()
    acquired_plans = copy.deepcopy(policy.plans)
    acquired_policy = copy.deepcopy(policy)

    frozen_before = state_sha256(
        {
            "model": organism.state_dict(),
            "plans": {layout.name: plan.to_dict() for layout, plan in policy.plans.items()},
            "bandit": policy.bandit.state_dict(),
            "cql": policy.cql.state_dict(),
        }
    )
    frozen_scores = _evaluate(
        organism,
        arena.dataset(DiscoverySplit.FROZEN_INFERENCE),
        policy.plans,
        target_device,
        batch_size=resolved.batch_size,
        memory_mode=resolved.memory_mode,
    )
    frozen_after = state_sha256(
        {
            "model": organism.state_dict(),
            "plans": {layout.name: plan.to_dict() for layout, plan in policy.plans.items()},
            "bandit": policy.bandit.state_dict(),
            "cql": policy.cql.state_dict(),
        }
    )
    if frozen_before != frozen_after:
        raise RuntimeError("frozen inference mutated model, plans or controller")

    recovery, recovery_optimizer = _build_organism(seed + 8_000, target_device, resolved)
    recovery_policy = _new_policy(seed + 9_000, target_device, resolved)
    inherited_tensors: tuple[str, ...] = ()
    if recovery_condition is RecoveryCondition.FULL_INHERITED:
        inherited_tensors = _load_genome_components(
            recovery.genome,
            acquired_genome,
            include_skill_weights=True,
            include_regulator=True,
            include_prototypes=True,
        )
    elif recovery_condition in {
        RecoveryCondition.WEIGHTS_ONLY,
        RecoveryCondition.PRIMITIVES_ONLY,
    }:
        inherited_tensors = _load_genome_components(
            recovery.genome,
            acquired_genome,
            include_skill_weights=True,
            include_regulator=False,
            include_prototypes=True,
        )
    elif recovery_condition is RecoveryCondition.REGULATOR_ONLY:
        inherited_tensors = _load_genome_components(
            recovery.genome,
            acquired_genome,
            include_skill_weights=False,
            include_regulator=True,
            include_prototypes=False,
        )
    if recovery_condition in {
        RecoveryCondition.FULL_INHERITED,
        RecoveryCondition.EXPRESSION_PLAN_ONLY,
        RecoveryCondition.PRIMITIVES_ONLY,
    }:
        recovery_policy.plans = copy.deepcopy(acquired_plans)
        recovery_policy.previous_plans = copy.deepcopy(acquired_plans)
        recovery_policy.committed_layouts.clear()
    if recovery_condition in {
        RecoveryCondition.FULL_INHERITED,
        RecoveryCondition.REGULATOR_ONLY,
    }:
        recovery_policy.bandit.load_state_dict(acquired_policy.bandit.state_dict())
        recovery_policy.cql.load_state_dict(acquired_policy.cql.state_dict(), strict=True)

    recovery_curves, _ = _run_training_pass(
        recovery,
        recovery_optimizer,
        recovery_policy,
        controller_condition,
        recovery_stages,
        recovery_train_dataset,
        arena.dataset(DiscoverySplit.FRESH_BODY_RECOVERY),
        target_device,
        seed + 10_000,
        resolved,
        ledger,
        learn_controller=False,
        initialize_fixed_plans=(
            recovery_condition
            not in {
                RecoveryCondition.FULL_INHERITED,
                RecoveryCondition.EXPRESSION_PLAN_ONLY,
                RecoveryCondition.PRIMITIVES_ONLY,
            }
        ),
    )

    capability_metrics: dict[str, CapabilityMetric] = {}
    for capability in Capability:
        acquisition = acquisition_curves[capability]
        recovery_curve = recovery_curves[capability]
        acquisition_endpoint = acquisition[-1][1]
        acquisition_peak_to_final = acquisition_endpoint - max(value for _, value in acquisition)
        frozen_generalization_gap = frozen_scores[capability] - acquisition_endpoint
        recovery_endpoint = recovery_curve[-1][1]
        capability_metrics[capability.value] = CapabilityMetric(
            acquisition_auc=_auc(acquisition),
            acquisition_endpoint=acquisition_endpoint,
            acquisition_peak_to_final_retention=acquisition_peak_to_final,
            frozen_generalization_score=frozen_scores[capability],
            frozen_generalization_gap=frozen_generalization_gap,
            recovery_auc=_auc(recovery_curve),
            recovery_endpoint=recovery_endpoint,
            steps_to_90_percent=_steps_to_threshold(recovery_curve, 0.9 * acquisition_endpoint),
        )
    metrics = RunMetrics(
        macro_acquisition_auc=sum(item.acquisition_auc for item in capability_metrics.values())
        / len(capability_metrics),
        macro_frozen_generalization_score=sum(
            item.frozen_generalization_score for item in capability_metrics.values()
        )
        / len(capability_metrics),
        macro_recovery_auc=sum(item.recovery_auc for item in capability_metrics.values())
        / len(capability_metrics),
        macro_acquisition_peak_to_final_retention=sum(
            item.acquisition_peak_to_final_retention for item in capability_metrics.values()
        )
        / len(capability_metrics),
        macro_frozen_generalization_gap=sum(
            item.frozen_generalization_gap for item in capability_metrics.values()
        )
        / len(capability_metrics),
        maximum_damage=max(
            max(0.0, -item.acquisition_peak_to_final_retention)
            for item in capability_metrics.values()
        ),
        capabilities=capability_metrics,
    )
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    elapsed = time.perf_counter() - started
    peak_vram = (
        int(torch.cuda.max_memory_allocated(target_device)) if target_device.type == "cuda" else 0
    )
    ledger.observe_runtime(
        wall_seconds=elapsed,
        gpu_seconds=elapsed if target_device.type == "cuda" else 0.0,
        peak_vram_bytes=peak_vram,
    )
    final_budget = ResourceBudget(
        maximum_resident_parameters=resolved.maximum_resident_parameters,
        maximum_active_parameters=resolved.maximum_active_parameters,
        maximum_training_macs=resolved.maximum_training_macs,
        maximum_search_macs=resolved.maximum_search_macs,
        maximum_environment_interactions=0,
        maximum_structural_actions=resolved.maximum_structural_actions,
    )
    final_breaches = ledger.breaches(final_budget)
    resource_payload = cast(Mapping[str, JsonValue], ledger.snapshot().to_dict())
    source_sha256_end = _source_tree_sha256(resolved_root)
    if source_sha256_start != source_sha256_end:
        raise RuntimeError("source tree changed during the capability pilot")
    return DiscoveryRunArtifact(
        identity=RunIdentity(
            donor_id=0,
            child_seed=seed,
            condition=recovery_condition.value,
            controller=controller_condition.value,
        ),
        technical_status="PASS" if not final_breaches else "FAILED_TECHNICAL",
        config_sha256=_json_config_sha256(resolved),
        source_sha256=source_sha256_start,
        upstream_sha256={
            "historical_donor": hashlib.sha256(b"NOT_USED_IN_CAPABILITY_PILOT").hexdigest()
        },
        arena_sha256={
            **{split.value: arena.dataset(split).dataset_hash for split in DiscoverySplit},
            "fresh_body_recovery_train": recovery_train_dataset.dataset_hash,
        },
        frozen_state_sha256_before=frozen_before,
        frozen_state_sha256_after=frozen_after,
        metrics=metrics,
        resources=resource_payload,
        actions=tuple(policy.actions + recovery_policy.actions),
        runtime={
            "device": str(target_device),
            "wall_seconds": elapsed,
            "peak_vram_bytes": peak_vram,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "resource_counting": "PROXY_UNMATCHED_NOT_VALID_FOR_EQUAL_COMPUTE_CLAIMS",
            "experiment_scope": "CAPABILITY_PILOT",
            "campaign_claims_allowed": False,
            "memory_mode": resolved.memory_mode.value,
            "memory_scope": (
                "RESET_PER_INDEPENDENT_BATCH"
                if resolved.memory_mode is MemoryMode.STATELESS_RESET
                else "TWO_CHUNKS_WITHIN_SAME_EXAMPLE_RESET_PER_BATCH"
            ),
            "counterbalanced_stage_order": list(stage_order),
            "source_sha256_start": source_sha256_start,
            "source_sha256_end": source_sha256_end,
            "gpu_seconds_method": (
                "SYNCHRONIZED_WALL_PROXY" if target_device.type == "cuda" else "NOT_APPLICABLE"
            ),
            "inherited_genome_tensors": list(inherited_tensors),
            "resource_budget": cast(JsonValue, asdict(final_budget)),
            "resource_budget_breaches": list(final_breaches),
        },
        notes=(
            "CAPABILITY_PILOT only; this is not a SOL.1 campaign run.",
            "Capability arena is retrospective contaminated discovery.",
            "No historical validation/test or external confirmatory suite was accessed.",
            (
                "Memory is reset for every independent batch."
                if resolved.memory_mode is MemoryMode.STATELESS_RESET
                else "Episodic state crosses only two chunks of the same examples and then resets."
            ),
            "Resource accounting is an unmatched analytic proxy; equal-compute claims are forbidden.",
        ),
    )


def write_capability_pilot(
    output_root: Path,
    *,
    seed: int,
    controller_condition: ControllerCondition,
    recovery_condition: RecoveryCondition,
    device: torch.device | str,
    config: CapabilityPilotConfig | None = None,
) -> tuple[Path, str]:
    output = output_root.resolve() / (
        f"seed_{seed}__{recovery_condition.value}__{controller_condition.value}.json"
    )
    if output.exists():
        raise FileExistsError(f"refusing to overwrite discovery artifact: {output}")
    artifact = run_capability_pilot(
        seed=seed,
        controller_condition=controller_condition,
        recovery_condition=recovery_condition,
        device=device,
        config=config,
    )
    return output, artifact.write(output)
