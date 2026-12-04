"""Genoma de control: arbitraje costo-consciente entre políticas congeladas."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

POLICY_CANDIDATES = ("P485_FINAL", "P485_OFFLINE", "P48", "P475")


@dataclass(frozen=True, slots=True)
class CandidateEvidence:
    candidate: str
    family: str
    profile: str
    n: int
    mean_fitness_delta: float
    mean_cost_ratio_delta: float
    mean_adjusted_gain: float
    standard_error: float
    risk_adjusted_gain: float
    positive_fraction: float


@dataclass(frozen=True, slots=True)
class RouteDecision:
    family: str
    profile: str
    candidate: str
    development_seen: bool
    donor_families: tuple[str, ...]
    effective_families: float
    risk_adjusted_gain: float
    reason: str


@dataclass(slots=True)
class ControllerGenome:
    """Alelos de política aprendidos a nivel familia y regla de transferencia OOD."""

    evidence: tuple[CandidateEvidence, ...]
    routes: dict[str, dict[str, RouteDecision]]
    family_descriptors: dict[str, tuple[float, float, float]]
    config: dict[str, Any]

    @classmethod
    def fit(
        cls,
        rows: list[dict[str, Any]],
        families: dict[str, dict[str, Any]],
        config: dict[str, Any],
        target_families: list[str],
    ) -> ControllerGenome:
        if not rows:
            raise ValueError("controller genome requires frozen development lives")
        baseline = str(config["baseline_candidate"])
        descriptors = {name: family_descriptor(spec) for name, spec in families.items()}
        evidence: list[CandidateEvidence] = []
        by_key: dict[tuple[str, str, str], CandidateEvidence] = {}
        profiles = {
            "g20_learning": dict(config["candidates_g20"]),
            "neutral": dict(config["candidates_neutral"]),
        }
        for profile, mapping in profiles.items():
            baseline_condition = str(mapping[baseline])
            development_families = sorted(
                {str(row["family"]) for row in rows if str(row["condition"]) == baseline_condition}
            )
            for family in development_families:
                for candidate, condition_value in mapping.items():
                    item = _paired_evidence(
                        rows,
                        family=family,
                        profile=profile,
                        candidate=str(candidate),
                        condition=str(condition_value),
                        baseline_condition=baseline_condition,
                        dual_weight=float(config["dual_parameter_steps_weight"]),
                        uncertainty_beta=float(config["uncertainty_beta"]),
                    )
                    evidence.append(item)
                    by_key[(profile, family, str(candidate))] = item
        routes: dict[str, dict[str, RouteDecision]] = {}
        for profile, mapping in profiles.items():
            profile_routes: dict[str, RouteDecision] = {}
            seen = {
                family for candidate_profile, family, _ in by_key if candidate_profile == profile
            }
            for family in target_families:
                if family in seen:
                    profile_routes[family] = _direct_route(
                        family, profile, tuple(str(value) for value in mapping), by_key, config
                    )
                else:
                    profile_routes[family] = _transfer_route(
                        family,
                        profile,
                        tuple(str(value) for value in mapping),
                        seen,
                        descriptors,
                        by_key,
                        config,
                    )
            routes[profile] = profile_routes
        return cls(tuple(evidence), routes, descriptors, dict(config))

    def route(self, family: str, profile: str) -> RouteDecision:
        try:
            return self.routes[profile][family]
        except KeyError as error:
            raise ValueError(f"no frozen route for {family}/{profile}") from error

    def audit_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "4.86.0",
            "algorithm": "cost_aware_controller_genome",
            "evidence": [asdict(item) for item in self.evidence],
            "routes": {
                profile: {family: asdict(route) for family, route in sorted(values.items())}
                for profile, values in sorted(self.routes.items())
            },
            "family_descriptors": {
                key: list(value) for key, value in sorted(self.family_descriptors.items())
            },
            "config": self.config,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ControllerGenome:
        evidence = tuple(CandidateEvidence(**item) for item in payload["evidence"])
        routes = {
            str(profile): {
                str(family): RouteDecision(
                    **{
                        **item,
                        "donor_families": tuple(str(value) for value in item["donor_families"]),
                    }
                )
                for family, item in values.items()
            }
            for profile, values in payload["routes"].items()
        }
        descriptors: dict[str, tuple[float, float, float]] = {}
        for key, values in payload["family_descriptors"].items():
            if len(values) != 3:
                raise ValueError("invalid frozen family descriptor")
            descriptors[str(key)] = (
                float(values[0]),
                float(values[1]),
                float(values[2]),
            )
        return cls(evidence, routes, descriptors, dict(payload["config"]))


def family_descriptor(spec: dict[str, Any]) -> tuple[float, float, float]:
    return (
        math.log1p(int(spec["input_features"])) / 10.0,
        math.log1p(int(spec["classes"])) / 5.0,
        int(spec["task_groups"]) / 10.0,
    )


def _paired_evidence(
    rows: list[dict[str, Any]],
    *,
    family: str,
    profile: str,
    candidate: str,
    condition: str,
    baseline_condition: str,
    dual_weight: float,
    uncertainty_beta: float,
) -> CandidateEvidence:
    selected = [row for row in rows if str(row["family"]) == family]
    cells: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    for row in selected:
        cell = (int(row["source_seed"]), int(row["evaluation_seed"]))
        cells.setdefault(cell, {})[str(row["condition"])] = row
    fitness: list[float] = []
    cost: list[float] = []
    adjusted: list[float] = []
    for conditions in cells.values():
        if condition not in conditions or baseline_condition not in conditions:
            continue
        current = conditions[condition]
        reference = conditions[baseline_condition]
        fitness_delta = float(current["metrics"]["scalar_control"]) - float(
            reference["metrics"]["scalar_control"]
        )
        reference_steps = max(1.0, float(reference["detail"]["parameter_steps"]))
        cost_delta = float(current["detail"]["parameter_steps"]) / reference_steps - 1.0
        fitness.append(fitness_delta)
        cost.append(cost_delta)
        adjusted.append(fitness_delta - dual_weight * cost_delta)
    if not adjusted:
        raise ValueError(f"missing paired evidence for {family}/{candidate}/{profile}")
    values = np.asarray(adjusted, dtype=np.float64)
    standard_error = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
    mean = float(values.mean())
    return CandidateEvidence(
        candidate=candidate,
        family=family,
        profile=profile,
        n=len(values),
        mean_fitness_delta=float(np.mean(fitness)),
        mean_cost_ratio_delta=float(np.mean(cost)),
        mean_adjusted_gain=mean,
        standard_error=standard_error,
        risk_adjusted_gain=mean - uncertainty_beta * standard_error,
        positive_fraction=float(np.mean(values > 0.0)),
    )


def _direct_route(
    family: str,
    profile: str,
    candidates: tuple[str, ...],
    evidence: dict[tuple[str, str, str], CandidateEvidence],
    config: dict[str, Any],
) -> RouteDecision:
    baseline = str(config["baseline_candidate"])
    best = max(candidates, key=lambda value: evidence[(profile, family, value)].risk_adjusted_gain)
    gain = evidence[(profile, family, best)].risk_adjusted_gain
    threshold = float(config["minimum_risk_adjusted_gain"])
    if best == baseline or gain < threshold:
        best = baseline
        gain = 0.0
        reason = "CONSERVATIVE_BASELINE"
    else:
        reason = "DIRECT_RISK_ADJUSTED_WINNER"
    return RouteDecision(family, profile, best, True, (family,), 1.0, gain, reason)


def _transfer_route(
    family: str,
    profile: str,
    candidates: tuple[str, ...],
    seen: set[str],
    descriptors: dict[str, tuple[float, float, float]],
    evidence: dict[tuple[str, str, str], CandidateEvidence],
    config: dict[str, Any],
) -> RouteDecision:
    target = np.asarray(descriptors[family], dtype=np.float64)
    donors = sorted(seen)
    temperature = float(config["descriptor_temperature"])
    distances = np.asarray(
        [
            np.linalg.norm(target - np.asarray(descriptors[donor], dtype=np.float64))
            for donor in donors
        ]
    )
    weights = np.exp(-distances / max(1e-9, temperature))
    weights /= weights.sum()
    effective = float(1.0 / np.square(weights).sum())
    baseline = str(config["baseline_candidate"])
    best = baseline
    best_gain = 0.0
    for candidate in candidates:
        items = [evidence[(profile, donor, candidate)] for donor in donors]
        means = np.asarray([item.mean_adjusted_gain for item in items], dtype=np.float64)
        errors = np.asarray([item.standard_error for item in items], dtype=np.float64)
        mean = float(weights @ means)
        uncertainty = float(
            math.sqrt(np.sum(np.square(weights) * (np.square(errors) + np.square(means - mean))))
        )
        gain = mean - float(config["uncertainty_beta"]) * uncertainty
        if gain > best_gain:
            best = candidate
            best_gain = gain
    enough = effective >= float(config["minimum_transfer_effective_families"])
    threshold = float(config["minimum_risk_adjusted_gain"])
    if not enough or best_gain < threshold:
        best = str(config["unknown_family_fallback"])
        best_gain = 0.0
        reason = "UNKNOWN_CONSERVATIVE_FALLBACK"
    else:
        reason = "DESCRIPTOR_TRANSFER_WINNER"
    material = tuple(donor for donor, weight in zip(donors, weights, strict=True) if weight >= 0.10)
    return RouteDecision(family, profile, best, False, material, effective, best_gain, reason)
