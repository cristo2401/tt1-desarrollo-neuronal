"""Non-neural Gate-U search and factual comparison against AdamW."""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import os
import platform
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from .atlas import AtlasStore
from .contracts import JsonValue, SearchMethod, canonical_json, canonical_sha256
from .promotion import PromotionCandidate, select_long, select_medium
from .provenance import package_source_sha256
from .search import DescriptorGrid, FunctionalDescriptor
from .twins import module_sha256, normalized_auc
from .update_ir import (
    ADAMW_COMPUTE_UNITS_PER_PARAMETER,
    OptimizerUpdateProgram,
    UpdateInputs,
    UpdateInterpreter,
    UpdateNode,
    UpdateOp,
    UpdateResult,
    VerifiedUpdateProgram,
    random_update_program,
    random_update_program_probability,
    verify_update_program,
)


class UpdateFamily(StrEnum):
    ILL_CONDITIONED = "ILL_CONDITIONED"
    IMBALANCED = "IMBALANCED"
    VISION_PROXY = "VISION_PROXY"
    TEMPORAL_PROXY = "TEMPORAL_PROXY"
    TEXT_SPARSE = "TEXT_SPARSE"


@dataclass(frozen=True, slots=True)
class UpdateTwinConfig:
    steps: int = 64
    batch_size: int = 32
    evaluation_interval: int = 16
    learning_rate: float = 1e-3

    def __post_init__(self) -> None:
        if min(self.steps, self.batch_size, self.evaluation_interval) < 1:
            raise ValueError("update twin integer configuration must be positive")
        if self.steps % self.evaluation_interval or self.learning_rate <= 0.0:
            raise ValueError("invalid update twin schedule")


@dataclass(frozen=True, slots=True)
class UpdateMetrics:
    adaptation_auc_delta: float
    endpoint_delta: float
    frozen_delta: float | None
    recovery_auc_delta: float | None
    maximum_damage: float | None
    shield_fraction: float
    nonfinite: bool
    update_macs_ratio_to_adamw: float

    def __post_init__(self) -> None:
        numeric = (
            self.adaptation_auc_delta,
            self.endpoint_delta,
            self.shield_fraction,
            self.update_macs_ratio_to_adamw,
        )
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("update metrics must be finite")
        optional = (self.frozen_delta, self.recovery_auc_delta, self.maximum_damage)
        if any(value is not None and not math.isfinite(value) for value in optional):
            raise ValueError("locked update metrics must be finite or null")
        if any(value is not None for value in optional) and not all(
            value is not None for value in optional
        ):
            raise ValueError("locked update metrics must be entirely present or absent")

    @property
    def qualified(self) -> bool:
        return (
            not self.nonfinite
            and self.update_macs_ratio_to_adamw <= 1.5
            and self.shield_fraction <= 0.25
        )

    @property
    def locked_observed(self) -> bool:
        return self.frozen_delta is not None

    @property
    def final_safe(self) -> bool:
        return bool(
            self.locked_observed
            and self.frozen_delta is not None
            and self.maximum_damage is not None
            and self.frozen_delta >= -0.01
            and self.maximum_damage <= 0.03
            and self.shield_fraction <= 0.05
        )

    @property
    def quality(self) -> float:
        return self.adaptation_auc_delta if self.qualified else -1e9

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "adaptation_auc_delta": self.adaptation_auc_delta,
            "endpoint_delta": self.endpoint_delta,
            "frozen_delta": self.frozen_delta,
            "recovery_auc_delta": self.recovery_auc_delta,
            "maximum_damage": self.maximum_damage,
            "shield_fraction": self.shield_fraction,
            "nonfinite": self.nonfinite,
            "update_macs_ratio_to_adamw": self.update_macs_ratio_to_adamw,
            "qualified": self.qualified,
            "locked_observed": self.locked_observed,
            "final_safe": self.final_safe,
            "quality": self.quality,
        }


@dataclass(frozen=True, slots=True)
class UpdateTwinEvaluation:
    program_sha256: str
    family: UpdateFamily
    parent_state_sha256: str
    stream_sha256: str
    recovery_stream_sha256: str
    candidate_curve: tuple[float, ...]
    adamw_curve: tuple[float, ...]
    candidate_recovery_curve: tuple[float, ...]
    adamw_recovery_curve: tuple[float, ...]
    metrics: UpdateMetrics
    descriptor: FunctionalDescriptor
    evaluation_seed: int
    data_manifests: tuple[dict[str, JsonValue], ...]
    replicate_evaluation_sha256s: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "schema": "phase5-galaxy2-update-twin-v1",
            "program_sha256": self.program_sha256,
            "family": self.family.value,
            "parent_state_sha256": self.parent_state_sha256,
            "stream_sha256": self.stream_sha256,
            "recovery_stream_sha256": self.recovery_stream_sha256,
            "candidate_curve": list(self.candidate_curve),
            "adamw_curve": list(self.adamw_curve),
            "candidate_recovery_curve": list(self.candidate_recovery_curve),
            "adamw_recovery_curve": list(self.adamw_recovery_curve),
            "metrics": self.metrics.to_dict(),
            "descriptor": {
                "interaction_span": self.descriptor.interaction_span,
                "behavior_axis": self.descriptor.behavior_axis,
            },
            "evaluation_seed": self.evaluation_seed,
            "data_manifests": list(self.data_manifests),
            "replicate_evaluation_sha256s": list(self.replicate_evaluation_sha256s),
            "locked_outcomes_observed": self.metrics.locked_observed,
            "task_or_family_id_visible_to_update_program": False,
            "autograd_gradient_is_given": True,
            "torch_deterministic_algorithms": True,
        }
        payload["evaluation_sha256"] = canonical_sha256(payload)
        return payload


class _TinyLearner(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.layers = nn.Sequential(nn.Linear(32, 24), nn.Tanh(), nn.Linear(24, 2))

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.layers(inputs))


class _ProgramOptimizer:
    def __init__(self, verified: VerifiedUpdateProgram, model: nn.Module, learning_rate: float) -> None:
        self.interpreter = UpdateInterpreter(verified)
        self.parameters = tuple(model.parameters())
        self.slot1 = tuple(torch.zeros_like(item) for item in self.parameters)
        self.slot2 = tuple(torch.zeros_like(item) for item in self.parameters)
        self.learning_rate = learning_rate
        self.shielded_steps = 0
        self.tensor_steps = 0

    def step(self, step_fraction: float) -> None:
        next1: list[Tensor] = []
        next2: list[Tensor] = []
        results: list[UpdateResult | None] = []
        for parameter, first, second in zip(
            self.parameters, self.slot1, self.slot2, strict=True
        ):
            if parameter.grad is None:
                results.append(None)
                next1.append(first)
                next2.append(second)
                continue
            result = self.interpreter(
                UpdateInputs(
                    parameter.detach(),
                    parameter.grad.detach(),
                    first,
                    second,
                    step_fraction,
                    self.learning_rate,
                )
            )
            results.append(result)
            next1.append(result.slot1.detach())
            next2.append(result.slot2.detach())
            self.shielded_steps += int(result.shielded)
            self.tensor_steps += 1
        with torch.no_grad():
            for parameter, applied_result in zip(self.parameters, results, strict=True):
                if applied_result is not None:
                    parameter.add_(applied_result.delta)
        self.slot1 = tuple(next1)
        self.slot2 = tuple(next2)


def evaluate_update_twins(
    verified: VerifiedUpdateProgram,
    family: UpdateFamily,
    *,
    seed: int,
    device: torch.device,
    config: UpdateTwinConfig | None = None,
    postfreeze: bool = False,
) -> UpdateTwinEvaluation:
    resolved = UpdateTwinConfig() if config is None else config
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    train_x, train_y = _dataset(family, seed + 101, 512, frozen=False)
    report_x, report_y = _dataset(family, seed + 211, 256, frozen=False)
    frozen_data = _dataset(family, seed + 307, 256, frozen=True) if postfreeze else None
    recovery_data = _dataset(family, seed + 353, 512, frozen=False) if postfreeze else None
    schedule = _schedule(len(train_x), resolved.steps, resolved.batch_size, seed + 401)
    stream_hash = hashlib.sha256(str(schedule).encode()).hexdigest()
    recovery_steps = max(2, resolved.steps // 4) if postfreeze else 0
    recovery_schedule = (
        _schedule(len(recovery_data[0]), recovery_steps, resolved.batch_size, seed + 457)
        if recovery_data is not None
        else ()
    )
    recovery_stream_hash = (
        hashlib.sha256(str(recovery_schedule).encode()).hexdigest()
        if recovery_schedule
        else ""
    )
    parent = _TinyLearner(seed + 503).to(device)
    parent_hash = module_sha256(parent)
    candidate = copy.deepcopy(parent)
    control = copy.deepcopy(parent)
    if module_sha256(candidate) != parent_hash or module_sha256(control) != parent_hash:
        raise RuntimeError("update twins do not share an exact parent")
    candidate_optimizer = _ProgramOptimizer(verified, candidate, resolved.learning_rate)
    adamw = torch.optim.AdamW(control.parameters(), lr=resolved.learning_rate, weight_decay=0.0)
    candidate_curve = [_accuracy(candidate, report_x, report_y, device)]
    control_curve = [_accuracy(control, report_x, report_y, device)]
    for step, indices in enumerate(schedule, start=1):
        inputs = train_x[list(indices)].to(device)
        targets = train_y[list(indices)].to(device)
        candidate.zero_grad(set_to_none=True)
        torch.autograd.backward(functional.cross_entropy(candidate(inputs), targets))
        candidate_optimizer.step(step / resolved.steps)
        adamw.zero_grad(set_to_none=True)
        torch.autograd.backward(functional.cross_entropy(control(inputs), targets))
        adamw.step()
        if step % resolved.evaluation_interval == 0:
            candidate_curve.append(_accuracy(candidate, report_x, report_y, device))
            control_curve.append(_accuracy(control, report_x, report_y, device))
    candidate_frozen: float | None = None
    control_frozen: float | None = None
    candidate_recovery: list[float] = []
    control_recovery: list[float] = []
    if frozen_data is not None and recovery_data is not None:
        frozen_x, frozen_y = frozen_data
        recovery_x, recovery_y = recovery_data
        candidate_frozen = _accuracy(candidate, frozen_x, frozen_y, device)
        control_frozen = _accuracy(control, frozen_x, frozen_y, device)
        candidate_recovery = [_accuracy(candidate, recovery_x, recovery_y, device)]
        control_recovery = [_accuracy(control, recovery_x, recovery_y, device)]
    recovery_interval = max(1, recovery_steps // 4)
    for step, indices in enumerate(recovery_schedule, start=1):
        if recovery_data is None:  # pragma: no cover - schedule is empty
            raise AssertionError("recovery schedule without recovery data")
        recovery_x, recovery_y = recovery_data
        inputs = recovery_x[list(indices)].to(device)
        targets = recovery_y[list(indices)].to(device)
        candidate.zero_grad(set_to_none=True)
        torch.autograd.backward(functional.cross_entropy(candidate(inputs), targets))
        candidate_optimizer.step(1.0)
        adamw.zero_grad(set_to_none=True)
        torch.autograd.backward(functional.cross_entropy(control(inputs), targets))
        adamw.step()
        if step % recovery_interval == 0 or step == recovery_steps:
            candidate_recovery.append(_accuracy(candidate, recovery_x, recovery_y, device))
            control_recovery.append(_accuracy(control, recovery_x, recovery_y, device))
    endpoint_delta = candidate_curve[-1] - control_curve[-1]
    frozen_delta = (
        None
        if candidate_frozen is None or control_frozen is None
        else candidate_frozen - control_frozen
    )
    metrics = UpdateMetrics(
        normalized_auc(candidate_curve) - normalized_auc(control_curve),
        endpoint_delta,
        frozen_delta,
        None
        if not candidate_recovery
        else normalized_auc(candidate_recovery) - normalized_auc(control_recovery),
        None if frozen_delta is None else max(0.0, -frozen_delta),
        candidate_optimizer.shielded_steps / max(1, candidate_optimizer.tensor_steps),
        False,
        verified.estimated_compute_units_per_parameter
        / ADAMW_COMPUTE_UNITS_PER_PARAMETER,
    )
    manifest_items = [("train", (train_x, train_y)), ("report", (report_x, report_y))]
    if frozen_data is not None:
        manifest_items.append(("frozen", frozen_data))
    if recovery_data is not None:
        manifest_items.append(("recovery", recovery_data))
    return UpdateTwinEvaluation(
        verified.program_sha256,
        family,
        parent_hash,
        stream_hash,
        recovery_stream_hash,
        tuple(candidate_curve),
        tuple(control_curve),
        tuple(candidate_recovery),
        tuple(control_recovery),
        metrics,
        update_descriptor(verified, seed=seed + 607, device=device),
        seed,
        tuple(
            _update_data_manifest(family, label, x, y, seed)
            for label, (x, y) in manifest_items
        ),
    )


def update_descriptor(
    verified: VerifiedUpdateProgram,
    *,
    seed: int,
    device: torch.device,
) -> FunctionalDescriptor:
    generator = torch.Generator().manual_seed(seed)
    parameter = (torch.randn((64,), generator=generator) + 2.0).to(device)
    gradient = torch.randn((64,), generator=generator).to(device)
    zeros = torch.zeros_like(parameter)
    random_slot = torch.randn((64,), generator=generator).to(device)
    interpreter = UpdateInterpreter(verified)
    base = interpreter(UpdateInputs(parameter, gradient, zeros, zeros, 0.5, 1e-3)).delta
    slotted = interpreter(
        UpdateInputs(parameter, gradient, random_slot, -random_slot, 0.5, 1e-3)
    ).delta
    scaled = interpreter(UpdateInputs(parameter, gradient * 10.0, zeros, zeros, 0.5, 1e-3)).delta
    slot_dependence = float((slotted - base).norm().item() / (slotted.norm().item() + base.norm().item() + 1e-12))
    scale_ratio = float(scaled.norm().item() / (base.norm().item() + 1e-12))
    scale_adaptivity = 1.0 - math.exp(-abs(math.log(max(scale_ratio, 1e-12))))
    return FunctionalDescriptor(min(1.0, slot_dependence), min(1.0, scale_adaptivity))


@dataclass(frozen=True, slots=True)
class UpdateLineageConfig:
    seed: int
    method: SearchMethod
    maximum_proposals: int = 4_096
    short_unique: int = 512
    short_steps: int = 64
    medium_top: int = 64
    medium_audit: int = 32
    medium_steps: int = 256
    medium_seeds: int = 3
    long_top: int = 8
    long_audit: int = 8
    long_steps: int = 1_024
    long_seeds: int = 5

    @classmethod
    def smoke(
        cls,
        seed: int = 62_021_001,
        method: SearchMethod = SearchMethod.UNIFORM_RANDOM_P0,
    ) -> UpdateLineageConfig:
        return cls(seed, method, 32, 4, 2, 2, 1, 2, 1, 1, 1, 2, 1)

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "seed": self.seed,
            "method": self.method.value,
            "maximum_proposals": self.maximum_proposals,
            "short_unique": self.short_unique,
            "short_steps": self.short_steps,
            "medium_top": self.medium_top,
            "medium_audit": self.medium_audit,
            "medium_steps": self.medium_steps,
            "medium_seeds": self.medium_seeds,
            "long_top": self.long_top,
            "long_audit": self.long_audit,
            "long_steps": self.long_steps,
            "long_seeds": self.long_seeds,
        }

    @property
    def canonical_scale(self) -> bool:
        return (
            self.maximum_proposals == 4_096
            and self.short_unique == 512
            and self.short_steps == 64
            and self.medium_steps == 256
            and self.long_steps == 1_024
        )

    @classmethod
    def from_funnel(
        cls,
        *,
        seed: int,
        method: SearchMethod,
        funnel: dict[str, int],
    ) -> UpdateLineageConfig:
        return cls(seed, method, **funnel)


@dataclass(slots=True)
class _UpdateCandidate:
    program: OptimizerUpdateProgram
    verified: VerifiedUpdateProgram
    metrics: UpdateMetrics
    descriptor: FunctionalDescriptor
    birth: int
    medium: UpdateMetrics | None = None
    long: UpdateMetrics | None = None
    frozen: UpdateMetrics | None = None


class _UpdatePolicy:
    def __init__(self, method: SearchMethod, seed: int) -> None:
        self.method = method
        self.generator = torch.Generator().manual_seed(seed)
        self.births = 0
        self.population: list[_UpdateCandidate] = []
        self.cells: dict[tuple[int, int], _UpdateCandidate] = {}
        self.grid = DescriptorGrid.uniform()

    def propose(
        self, index: int
    ) -> tuple[OptimizerUpdateProgram, str | None, float, bool, dict[str, JsonValue] | None]:
        if self.method is SearchMethod.ENUMERATIVE_P0:
            generator = torch.Generator().manual_seed(index)
            return random_update_program(generator), None, 1.0, False, None
        if self.method is SearchMethod.UNIFORM_RANDOM_P0 or not self.population:
            program = random_update_program(self.generator)
            return program, None, random_update_program_probability(program), True, None
        explore = self.method in {
            SearchMethod.AGING_EVOLUTION,
            SearchMethod.MAP_ELITES,
            SearchMethod.MAP_DESCRIPTOR_CONTROL,
        } and float(torch.rand((), generator=self.generator).item()) < 0.2
        if explore:
            program = random_update_program(self.generator)
            return (
                program,
                None,
                0.2 * random_update_program_probability(program),
                True,
                None,
            )
        parent, parent_probability = self._parent()
        program, mutation_probability, trace = _mutate_update(parent.program, self.generator)
        route = (
            0.8
            if self.method
            in {
                SearchMethod.AGING_EVOLUTION,
                SearchMethod.MAP_ELITES,
                SearchMethod.MAP_DESCRIPTOR_CONTROL,
            }
            else 1.0
        )
        return (
            program,
            parent.verified.program_sha256,
            route * parent_probability * mutation_probability,
            False,
            trace,
        )

    def observe(self, candidate: _UpdateCandidate) -> None:
        self.births += 1
        candidate.birth = self.births
        self.population.append(candidate)
        if len(self.population) > 64:
            self.population.pop(0)
        if self.method is SearchMethod.MAP_DESCRIPTOR_CONTROL:
            digest = bytes.fromhex(candidate.verified.program_sha256)
            cell = digest[0] % 8, digest[1] % 8
        else:
            cell = self.grid.cell(candidate.descriptor)
        incumbent = self.cells.get(cell)
        if incumbent is None or candidate.metrics.quality > incumbent.metrics.quality:
            self.cells[cell] = candidate

    def _parent(self) -> tuple[_UpdateCandidate, float]:
        if self.method is SearchMethod.RANDOM_MUTATION_WALK:
            return self.population[-1], 1.0
        if self.method is SearchMethod.AGING_EVOLUTION:
            count = min(16, len(self.population))
            order = torch.randperm(len(self.population), generator=self.generator)[:count]
            contestants = [self.population[int(item.item())] for item in order]
            parent = max(contestants, key=_update_quality_key)
            ranked = sorted(self.population, key=_update_quality_key, reverse=True)
            rank = ranked.index(parent)
            lower = len(ranked) - rank - 1
            probability = (
                math.comb(lower, count - 1) / math.comb(len(ranked), count)
                if lower >= count - 1
                else 0.0
            )
            return parent, probability
        cells = sorted(self.cells)
        if not cells:
            raise RuntimeError("update MAP policy has no occupied cells")
        cell = cells[int(torch.randint(len(cells), (), generator=self.generator).item())]
        return self.cells[cell], 1.0 / len(cells)


def run_update_search_lineage(
    config: UpdateLineageConfig,
    output_root: Path,
    *,
    update_certification_sha256: str,
    device: torch.device,
    campaign_config_sha256: str | None = None,
) -> dict[str, JsonValue]:
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / "run.json"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite update search: {output}")
    if config.canonical_scale and campaign_config_sha256 is None:
        raise ValueError("canonical Gate-U lineages require a preregistered campaign hash")
    atlas = AtlasStore(output_root / "atlas")
    policy = _UpdatePolicy(config.method, config.seed)
    family_order = tuple(UpdateFamily)
    rotation = config.seed % len(family_order)
    rotated_families = family_order[rotation:] + family_order[:rotation]
    candidates: dict[str, _UpdateCandidate] = {}
    attempts = 0
    while attempts < config.maximum_proposals and len(candidates) < config.short_unique:
        program, parent_sha, proposal_probability, exploration, mutation = policy.propose(
            attempts
        )
        attempts += 1
        proposal_audit: dict[str, JsonValue] = {
            "index": attempts - 1,
            "method": config.method.value,
            "parent_sha256": parent_sha,
            "policy_probability": proposal_probability,
            "policy_probability_is_exact_for_serialized_program": True,
            "exploration": exploration,
            "mutation": mutation,
        }
        try:
            verified = verify_update_program(program)
        except (TypeError, ValueError) as error:
            proposal_audit["accepted"] = False
            proposal_audit["reason"] = type(error).__name__
            atlas.append("UPDATE_PROPOSAL", proposal_audit)
            continue
        if verified.program_sha256 in candidates:
            proposal_audit["accepted"] = False
            proposal_audit["reason"] = "DUPLICATE_CANONICAL"
            proposal_audit["canonical_program_sha256"] = verified.program_sha256
            atlas.append("UPDATE_PROPOSAL", proposal_audit)
            continue
        evaluation = _evaluate_update_macro(
            verified,
            rotated_families[:2],
            config.seed + 10_000,
            device,
            steps=config.short_steps,
            seeds=1,
            postfreeze=False,
        )
        candidate = _UpdateCandidate(program, verified, evaluation.metrics, evaluation.descriptor, 0)
        candidates[verified.program_sha256] = candidate
        policy.observe(candidate)
        atlas.put_program(
            verified.program_sha256,
            {
                "schema": "phase5-galaxy2-update-atlas-program-v1",
                "physics_id": "optimizer-update-ir-v1",
                "canonical_program_sha256": verified.program_sha256,
                "verified": verified.to_dict(),
            },
        )
        proposal_audit["accepted"] = True
        proposal_audit["reason"] = None
        proposal_audit["canonical_program_sha256"] = verified.program_sha256
        atlas.append("UPDATE_PROPOSAL", proposal_audit)
        atlas.append("UPDATE_TWIN", evaluation.to_dict())
    promotion = [
        PromotionCandidate(sha, item.metrics.quality, policy.grid.cell(item.descriptor))
        for sha, item in candidates.items()
    ]
    medium_records = select_medium(
        promotion,
        global_top=min(config.medium_top // 2, len(promotion)),
        niche_top=min(config.medium_top - config.medium_top // 2, len(promotion)),
        audit_count=min(config.medium_audit, len(promotion)),
        seed=config.seed + 701,
    )
    medium_families = rotated_families[:4]
    for record in medium_records:
        item = candidates[record.canonical_sha256]
        evaluation = _evaluate_update_macro(
            item.verified,
            medium_families,
            config.seed + 20_000,
            device,
            steps=config.medium_steps,
            seeds=config.medium_seeds,
            postfreeze=False,
        )
        item.medium = evaluation.metrics
        atlas.append("UPDATE_PROMOTION", record.to_dict())
        atlas.append("UPDATE_TWIN", evaluation.to_dict())
    medium_candidates = [
        PromotionCandidate(sha, item.medium.quality, policy.grid.cell(item.descriptor))
        for sha, item in candidates.items()
        if item.medium is not None
    ]
    long_records = select_long(
        medium_candidates,
        top_count=min(config.long_top, len(medium_candidates)),
        audit_count=min(config.long_audit, len(medium_candidates)),
        seed=config.seed + 907,
    )
    for record in long_records:
        item = candidates[record.canonical_sha256]
        evaluation = _evaluate_update_macro(
            item.verified,
            tuple(UpdateFamily),
            config.seed + 30_000,
            device,
            steps=config.long_steps,
            seeds=config.long_seeds,
            postfreeze=False,
        )
        item.long = evaluation.metrics
        atlas.append("UPDATE_PROMOTION", record.to_dict())
        atlas.append("UPDATE_TWIN", evaluation.to_dict())
    for record in long_records:
        item = candidates[record.canonical_sha256]
        evaluation = _evaluate_update_macro(
            item.verified,
            tuple(UpdateFamily),
            config.seed + 40_000,
            device,
            steps=config.long_steps,
            seeds=config.long_seeds,
            postfreeze=True,
        )
        item.frozen = evaluation.metrics
        atlas.append("UPDATE_LOCKED_TWIN", evaluation.to_dict())
    snapshot = atlas.snapshot(dependency_lock_sha256=update_certification_sha256)
    canonical = config.canonical_scale
    complete = (
        len(candidates) == config.short_unique
        and len(medium_records) == min(
            len(candidates), config.medium_top + config.medium_audit
        )
        and len(long_records) == min(
            len(medium_candidates), config.long_top + config.long_audit
        )
        and all(candidates[item.canonical_sha256].frozen is not None for item in long_records)
    )
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-update-search-lineage-v1",
        "status": (
            "DISCOVERY_NOT_CONFIRMATORY"
            if canonical and complete
            else "INCOMPLETE_CANONICAL_LINEAGE"
            if canonical
            else "TECHNICAL_SMOKE_ONLY"
        ),
        "config": config.to_dict(),
        "config_sha256": canonical_sha256(config.to_dict()),
        "campaign_config_sha256": campaign_config_sha256,
        "update_certification_sha256": update_certification_sha256,
        "galaxy2_source_tree_sha256": package_source_sha256(),
        "runtime_environment": _runtime_environment(device),
        "attempted_proposals": attempts,
        "safe_unique_short": len(candidates),
        "medium_evaluated": len(medium_records),
        "long_evaluated": len(long_records),
        "lineage_complete": complete,
        "common_random_panels": True,
        "family_order": [item.value for item in rotated_families],
        "atlas_snapshot": snapshot,
        "candidates": [
            {
                "canonical_program_sha256": sha,
                "descriptor": {
                    "interaction_span": item.descriptor.interaction_span,
                    "behavior_axis": item.descriptor.behavior_axis,
                    "cell": list(policy.grid.cell(item.descriptor)),
                },
                "short": item.metrics.to_dict(),
                "medium": None if item.medium is None else item.medium.to_dict(),
                "long": None if item.long is None else item.long.to_dict(),
                "frozen": None if item.frozen is None else item.frozen.to_dict(),
            }
            for sha, item in sorted(candidates.items())
        ],
        "autograd_gradient_is_given": True,
        "architecture_cosearched": False,
        "frozen_or_external_outcomes_visible_to_search": False,
        "advance_allowed": False,
    }
    payload["run_sha256"] = canonical_sha256(payload)
    _write_exclusive(output, canonical_json(payload) + "\n")
    return payload


def _evaluate_update_macro(
    verified: VerifiedUpdateProgram,
    families: tuple[UpdateFamily, ...],
    seed: int,
    device: torch.device,
    *,
    steps: int,
    seeds: int,
    postfreeze: bool,
) -> UpdateTwinEvaluation:
    observations: list[UpdateTwinEvaluation] = []
    interval = max(1, steps // 4)
    for repeat, family in itertools.product(range(seeds), families):
        observations.append(
            evaluate_update_twins(
                verified,
                family,
                seed=seed + repeat * 1009 + tuple(UpdateFamily).index(family) * 7919,
                device=device,
                config=UpdateTwinConfig(steps, 32 if steps >= 32 else 8, interval),
                postfreeze=postfreeze,
            )
        )
    first = observations[0]
    count = len(observations)
    frozen_values = [
        item.metrics.frozen_delta
        for item in observations
        if item.metrics.frozen_delta is not None
    ]
    recovery_values = [
        item.metrics.recovery_auc_delta
        for item in observations
        if item.metrics.recovery_auc_delta is not None
    ]
    damage_values = [
        item.metrics.maximum_damage
        for item in observations
        if item.metrics.maximum_damage is not None
    ]
    metrics = UpdateMetrics(
        sum(item.metrics.adaptation_auc_delta for item in observations) / count,
        sum(item.metrics.endpoint_delta for item in observations) / count,
        None if not frozen_values else sum(frozen_values) / len(frozen_values),
        None if not recovery_values else sum(recovery_values) / len(recovery_values),
        None if not damage_values else max(damage_values),
        sum(item.metrics.shield_fraction for item in observations) / count,
        any(item.metrics.nonfinite for item in observations),
        max(item.metrics.update_macs_ratio_to_adamw for item in observations),
    )
    descriptor = FunctionalDescriptor(
        sum(item.descriptor.interaction_span for item in observations) / count,
        sum(item.descriptor.behavior_axis for item in observations) / count,
    )
    replicate_hashes = tuple(
        str(item.to_dict()["evaluation_sha256"]) for item in observations
    )
    manifests = tuple(
        manifest for item in observations for manifest in item.data_manifests
    )
    return UpdateTwinEvaluation(
        verified.program_sha256,
        first.family,
        first.parent_state_sha256,
        canonical_sha256({"streams": [item.stream_sha256 for item in observations]}),
        canonical_sha256(
            {"streams": [item.recovery_stream_sha256 for item in observations]}
        ),
        first.candidate_curve,
        first.adamw_curve,
        first.candidate_recovery_curve,
        first.adamw_recovery_curve,
        metrics,
        descriptor,
        seed,
        manifests,
        replicate_hashes,
    )


def _mutate_update(
    program: OptimizerUpdateProgram,
    generator: torch.Generator,
) -> tuple[OptimizerUpdateProgram, float, dict[str, JsonValue]]:
    nodes = list(program.nodes)
    mutable = [index for index, node in enumerate(nodes) if node.inputs]
    if not mutable:
        replacement = random_update_program(generator)
        return (
            replacement,
            random_update_program_probability(replacement),
            {"kind": "RANDOM_RESTART", "index": None, "before": None, "after": None},
        )
    index = mutable[int(torch.randint(len(mutable), (), generator=generator).item())]
    node = nodes[index]
    choice_probability: float
    if len(node.inputs) == 1 and node.op not in {UpdateOp.RMS, UpdateOp.MEAN, UpdateOp.BROADCAST}:
        unary_choices = (
            UpdateOp.NEGATE,
            UpdateOp.ABS,
            UpdateOp.SIGN,
            UpdateOp.SQRT_ABS,
            UpdateOp.TANH,
        )
        nodes[index] = UpdateNode(
            node.name,
            unary_choices[
                int(torch.randint(len(unary_choices), (), generator=generator).item())
            ],
            node.inputs,
        )
        choice_probability = 1.0 / len(unary_choices)
    elif len(node.inputs) == 2:
        binary_choices = (
            UpdateOp.ADD,
            UpdateOp.SUBTRACT,
            UpdateOp.MULTIPLY,
            UpdateOp.DIVIDE_SAFE,
        )
        nodes[index] = UpdateNode(
            node.name,
            binary_choices[
                int(torch.randint(len(binary_choices), (), generator=generator).item())
            ],
            node.inputs,
        )
        choice_probability = 1.0 / len(binary_choices)
    elif node.op in {UpdateOp.RMS, UpdateOp.MEAN}:
        nodes[index] = UpdateNode(node.name, UpdateOp.MEAN if node.op is UpdateOp.RMS else UpdateOp.RMS, node.inputs)
        choice_probability = 1.0
    else:
        replacement = random_update_program(generator)
        return (
            replacement,
            (1.0 / len(mutable)) * random_update_program_probability(replacement),
            {
                "kind": "RANDOM_RESTART_UNSUPPORTED_NODE",
                "index": index,
                "before": node.op.value,
                "after": None,
            },
        )
    mutated = OptimizerUpdateProgram(
        "mutated_update", tuple(nodes), program.delta_output, program.slot1_output, program.slot2_output
    )
    return (
        mutated,
        (1.0 / len(mutable)) * choice_probability,
        {
            "kind": "LOCAL_OPCODE",
            "index": index,
            "before": node.op.value,
            "after": nodes[index].op.value,
        },
    )


def _update_quality_key(candidate: _UpdateCandidate) -> tuple[float, int, str]:
    return candidate.metrics.quality, -candidate.birth, candidate.verified.program_sha256


def _dataset(
    family: UpdateFamily,
    seed: int,
    examples: int,
    *,
    frozen: bool,
) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    scale = 1.3 if frozen else 1.0
    inputs = torch.randn((examples, 32), generator=generator) * scale
    if family is UpdateFamily.ILL_CONDITIONED:
        weights = torch.logspace(0, -3, 32)
        score = (inputs * weights).sum(dim=1)
    elif family is UpdateFamily.IMBALANCED:
        score = inputs[:, :4].sum(dim=1) - 1.0
    elif family is UpdateFamily.VISION_PROXY:
        grid = inputs.reshape(examples, 4, 8)
        score = (grid[:, :, 1:] * grid[:, :, :-1]).sum(dim=(1, 2))
    elif family is UpdateFamily.TEMPORAL_PROXY:
        seq = inputs.reshape(examples, 8, 4)
        score = (seq[:, 1:, 0] * seq[:, :-1, 1]).sum(dim=1)
    else:
        sparse = inputs * (inputs.abs() > 1.0)
        score = sparse[:, ::3].sum(dim=1) - sparse[:, 1::3].sum(dim=1)
    threshold = (
        torch.quantile(score, 0.90)
        if family is UpdateFamily.IMBALANCED
        else torch.median(score)
    )
    targets = (score > threshold).long()
    return inputs.contiguous(), targets.contiguous()


def _update_data_manifest(
    family: UpdateFamily,
    split: str,
    inputs: Tensor,
    targets: Tensor,
    evaluation_seed: int,
) -> dict[str, JsonValue]:
    digest = hashlib.sha256()
    for name, tensor in (("inputs", inputs), ("targets", targets)):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    payload: dict[str, JsonValue] = {
        "schema": "phase5-galaxy2-update-dataset-v1",
        "family": family.value,
        "split": split,
        "evaluation_seed": evaluation_seed,
        "examples": len(inputs),
        "positive_examples": int(targets.sum().item()),
        "dataset_sha256": digest.hexdigest(),
    }
    payload["manifest_sha256"] = canonical_sha256(payload)
    return payload


def _schedule(length: int, steps: int, batch_size: int, seed: int) -> tuple[tuple[int, ...], ...]:
    generator = torch.Generator().manual_seed(seed)
    pool: list[int] = []
    result: list[tuple[int, ...]] = []
    while len(result) < steps:
        if len(pool) < batch_size:
            pool.extend(torch.randperm(length, generator=generator).tolist())
        result.append(tuple(pool[:batch_size]))
        del pool[:batch_size]
    return tuple(result)


@torch.inference_mode()
def _accuracy(model: nn.Module, inputs: Tensor, targets: Tensor, device: torch.device) -> float:
    model.eval()
    observed = targets.to(device)
    predicted = model(inputs.to(device)).argmax(dim=1)
    recalls: list[Tensor] = []
    for label in (0, 1):
        mask = observed == label
        if bool(mask.any()):
            recalls.append((predicted[mask] == observed[mask]).float().mean())
    return float(torch.stack(recalls).mean().item())


def _write_exclusive(path: Path, text: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _runtime_environment(device: torch.device) -> dict[str, JsonValue]:
    cuda_device: dict[str, JsonValue] | None = None
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        properties = torch.cuda.get_device_properties(index)
        cuda_device = {
            "index": index,
            "name": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": [properties.major, properties.minor],
        }
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),  # type: ignore[no-untyped-call]
        "device": str(device),
        "cuda_device": cuda_device,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
