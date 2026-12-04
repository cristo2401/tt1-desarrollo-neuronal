"""Reward causal auditable y restricciones ortogonales para SOL.1."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum


class RewardStream(StrEnum):
    """Unicos streams autorizados para actualizar el controlador."""

    META_PREQUENTIAL = "META_PREQUENTIAL"
    META_RETENTION = "META_RETENTION"


@dataclass(frozen=True, slots=True)
class FutureBlockReceipt:
    """Prueba de que el bloque futuro fue puntuado antes de ser entrenado."""

    block_sha256: str
    stream: RewardStream
    consumed_once: bool
    trained_before_scoring: bool

    def __post_init__(self) -> None:
        if len(self.block_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.block_sha256
        ):
            raise ValueError("block_sha256 must be a lowercase SHA-256 digest")
        if not self.consumed_once:
            raise ValueError("reward blocks must be consumed exactly once")
        if self.trained_before_scoring:
            raise ValueError("prequential blocks cannot be trained before scoring")


@dataclass(frozen=True, slots=True)
class PairedScoreCurve:
    """Curvas candidato/NOOP sobre exactamente los mismos horizontes."""

    steps: tuple[int, ...]
    candidate_scores: tuple[float, ...]
    noop_scores: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.steps) < 2:
            raise ValueError("paired score curves require at least two horizons")
        if len(self.steps) != len(self.candidate_scores) or len(self.steps) != len(
            self.noop_scores
        ):
            raise ValueError("paired score curves must have matching lengths")
        if self.steps[0] < 0 or any(
            right <= left for left, right in zip(self.steps, self.steps[1:])
        ):
            raise ValueError("paired score horizons must be strictly increasing")
        if not all(math.isfinite(value) for value in (*self.candidate_scores, *self.noop_scores)):
            raise ValueError("paired scores must be finite")


@dataclass(frozen=True, slots=True)
class RewardWeights:
    retention: float = 0.5
    shock: float = 0.25
    churn: float = 0.01

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(value) or value < 0.0
            for value in (self.retention, self.shock, self.churn)
        ):
            raise ValueError("reward weights must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class RewardEvidence:
    pair_sha256: str
    prequential_receipt: FutureBlockReceipt
    retention_receipt: FutureBlockReceipt
    acquisition: PairedScoreCurve
    candidate_retention: tuple[float, ...]
    noop_retention: tuple[float, ...]
    structural_churn: int

    def __post_init__(self) -> None:
        if len(self.pair_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.pair_sha256
        ):
            raise ValueError("pair_sha256 must be a lowercase SHA-256 digest")
        if self.prequential_receipt.stream is not RewardStream.META_PREQUENTIAL:
            raise ValueError("acquisition reward requires a META_PREQUENTIAL receipt")
        if self.retention_receipt.stream is not RewardStream.META_RETENTION:
            raise ValueError("retention reward requires a META_RETENTION receipt")
        if not self.candidate_retention or len(self.candidate_retention) != len(
            self.noop_retention
        ):
            raise ValueError("retention probes must be paired and non-empty")
        if not all(
            math.isfinite(value) for value in (*self.candidate_retention, *self.noop_retention)
        ):
            raise ValueError("retention scores must be finite")
        if self.structural_churn < 0:
            raise ValueError("structural_churn cannot be negative")


@dataclass(frozen=True, slots=True)
class AuditedReward:
    pair_sha256: str
    acquisition_auc_delta: float
    retention_delta: float
    insertion_shock: float
    structural_churn: int
    total: float
    weights: RewardWeights
    audit_sha256: str


def _normalized_trapezoid_delta(curve: PairedScoreCurve) -> float:
    area = 0.0
    for index in range(len(curve.steps) - 1):
        width = curve.steps[index + 1] - curve.steps[index]
        left = curve.candidate_scores[index] - curve.noop_scores[index]
        right = curve.candidate_scores[index + 1] - curve.noop_scores[index + 1]
        area += width * (left + right) / 2.0
    horizon = curve.steps[-1] - curve.steps[0]
    return area / horizon


def compute_audited_reward(
    evidence: RewardEvidence, weights: RewardWeights | None = None
) -> AuditedReward:
    """Calcula reward sin incorporar ni ocultar violaciones de presupuesto."""

    resolved_weights = RewardWeights() if weights is None else weights
    acquisition = _normalized_trapezoid_delta(evidence.acquisition)
    retention = sum(
        candidate - noop
        for candidate, noop in zip(
            evidence.candidate_retention, evidence.noop_retention, strict=True
        )
    ) / len(evidence.candidate_retention)
    shock = max(
        0.0,
        evidence.acquisition.noop_scores[0] - evidence.acquisition.candidate_scores[0],
    )
    total = (
        acquisition
        + resolved_weights.retention * retention
        - resolved_weights.shock * shock
        - resolved_weights.churn * evidence.structural_churn
    )
    audit_payload = {
        "schema": "phase5-sol.1-audited-reward-v1",
        "pair_sha256": evidence.pair_sha256,
        "prequential_receipt": asdict(evidence.prequential_receipt),
        "retention_receipt": asdict(evidence.retention_receipt),
        "acquisition": asdict(evidence.acquisition),
        "candidate_retention": evidence.candidate_retention,
        "noop_retention": evidence.noop_retention,
        "structural_churn": evidence.structural_churn,
        "weights": asdict(resolved_weights),
        "components": {
            "acquisition_auc_delta": acquisition,
            "retention_delta": retention,
            "insertion_shock": shock,
            "total": total,
        },
    }
    canonical = json.dumps(
        audit_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    audit_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return AuditedReward(
        pair_sha256=evidence.pair_sha256,
        acquisition_auc_delta=acquisition,
        retention_delta=retention,
        insertion_shock=shock,
        structural_churn=evidence.structural_churn,
        total=total,
        weights=resolved_weights,
        audit_sha256=audit_hash,
    )


def classification_skill(*, negative_log_likelihood: float, classes: int) -> float:
    """Skill comparable entre problemas: 1-NLL/log(C)."""

    if classes < 2 or negative_log_likelihood < 0.0 or not math.isfinite(negative_log_likelihood):
        raise ValueError("invalid classification skill inputs")
    return 1.0 - negative_log_likelihood / math.log(classes)


def regression_skill(*, mean_squared_error: float, target_variance: float) -> float:
    """Skill comparable para regresion: 1-NMSE."""

    if (
        mean_squared_error < 0.0
        or target_variance <= 0.0
        or not math.isfinite(mean_squared_error)
        or not math.isfinite(target_variance)
    ):
        raise ValueError("invalid regression skill inputs")
    return 1.0 - mean_squared_error / target_variance


def control_skill(
    *, observed_return: float, random_reference: float, expert_reference: float
) -> float:
    """Retorno normalizado usando referencias congeladas en development."""

    if (
        not all(
            math.isfinite(value) for value in (observed_return, random_reference, expert_reference)
        )
        or expert_reference <= random_reference
    ):
        raise ValueError("invalid control skill references")
    return (observed_return - random_reference) / (expert_reference - random_reference)


@dataclass(frozen=True, slots=True)
class ConstraintBudget:
    max_resident_parameters: int | None = None
    max_active_parameters: int | None = None
    max_training_macs: int | None = None
    max_inference_macs: int | None = None
    max_vram_bytes: int | None = None
    max_structural_actions: int | None = None
    max_insertion_shock: float | None = None
    max_forgetting: float | None = None

    def __post_init__(self) -> None:
        integer_limits = (
            self.max_resident_parameters,
            self.max_active_parameters,
            self.max_training_macs,
            self.max_inference_macs,
            self.max_vram_bytes,
            self.max_structural_actions,
        )
        if any(value is not None and value < 0 for value in integer_limits):
            raise ValueError("integer constraint limits cannot be negative")
        float_limits = (self.max_insertion_shock, self.max_forgetting)
        if any(
            value is not None and (value < 0.0 or not math.isfinite(value))
            for value in float_limits
        ):
            raise ValueError("floating constraint limits must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ConstraintObservation:
    resident_parameters: int
    active_parameters: int
    training_macs: int
    inference_macs: int
    vram_bytes: int
    structural_actions: int
    insertion_shock: float
    forgetting: float

    def __post_init__(self) -> None:
        integers = (
            self.resident_parameters,
            self.active_parameters,
            self.training_macs,
            self.inference_macs,
            self.vram_bytes,
            self.structural_actions,
        )
        if any(value < 0 for value in integers):
            raise ValueError("constraint observations cannot be negative")
        if any(
            value < 0.0 or not math.isfinite(value)
            for value in (self.insertion_shock, self.forgetting)
        ):
            raise ValueError("shock and forgetting must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ConstraintViolation:
    name: str
    observed: float
    limit: float
    excess: float


@dataclass(frozen=True, slots=True)
class ConstraintReport:
    feasible: bool
    margins: dict[str, float]
    violations: tuple[ConstraintViolation, ...]
    audit_sha256: str


def evaluate_constraints(
    budget: ConstraintBudget, observation: ConstraintObservation
) -> ConstraintReport:
    """Evalua restricciones sin modificar el reward ni usar una suma compensable."""

    pairs: tuple[tuple[str, float, float | int | None], ...] = (
        ("resident_parameters", observation.resident_parameters, budget.max_resident_parameters),
        ("active_parameters", observation.active_parameters, budget.max_active_parameters),
        ("training_macs", observation.training_macs, budget.max_training_macs),
        ("inference_macs", observation.inference_macs, budget.max_inference_macs),
        ("vram_bytes", observation.vram_bytes, budget.max_vram_bytes),
        ("structural_actions", observation.structural_actions, budget.max_structural_actions),
        ("insertion_shock", observation.insertion_shock, budget.max_insertion_shock),
        ("forgetting", observation.forgetting, budget.max_forgetting),
    )
    margins: dict[str, float] = {}
    violations: list[ConstraintViolation] = []
    for name, observed, raw_limit in pairs:
        if raw_limit is None:
            continue
        limit = float(raw_limit)
        margin = limit - float(observed)
        margins[name] = margin
        if margin < 0.0:
            violations.append(
                ConstraintViolation(
                    name=name,
                    observed=float(observed),
                    limit=limit,
                    excess=-margin,
                )
            )
    payload = {
        "schema": "phase5-sol.1-constraint-report-v1",
        "budget": asdict(budget),
        "observation": asdict(observation),
        "margins": margins,
        "violations": [asdict(item) for item in violations],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    audit_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ConstraintReport(
        feasible=not violations,
        margins=margins,
        violations=tuple(violations),
        audit_sha256=audit_hash,
    )
