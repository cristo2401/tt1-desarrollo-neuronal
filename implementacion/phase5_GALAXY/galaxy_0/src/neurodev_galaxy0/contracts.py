"""Closed contracts for the GALAXY.0 bridge experiment."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Final

from neurodev_phase5sol.primitives import PrimitiveLayout
from neurodev_phase5sol1.contracts import SkillABI, SkillKind

SCHEMA: Final = "phase5-galaxy0-discovery-v1"


class ActionKind(StrEnum):
    NOOP = "NOOP"
    BOTTLENECK_RESIDUAL = "BOTTLENECK_RESIDUAL"
    CAUSAL_CONV1D = "CAUSAL_CONV1D"
    GRID_CONV2D = "GRID_CONV2D"
    GLOBAL_ATTENTION = "GLOBAL_ATTENTION"
    CAUSAL_ATTENTION = "CAUSAL_ATTENTION"
    GATED_MEMORY = "GATED_MEMORY"


class SelectionCondition(StrEnum):
    NOOP = "NOOP"
    RANDOM_SAFE = "RANDOM_SAFE"
    FIXED_LAYOUT = "FIXED_LAYOUT"
    SUPPORT_RANKER = "SUPPORT_RANKER"
    ORACLE_DIAGNOSTIC = "ORACLE_DIAGNOSTIC"


ACTION_ORDER: Final = tuple(ActionKind)
ACTION_INDEX: Final = {action: index for index, action in enumerate(ACTION_ORDER)}


def action_skill(action: ActionKind) -> SkillKind | None:
    if action is ActionKind.NOOP:
        return None
    return SkillKind(action.value)


def legal_actions(layout: PrimitiveLayout) -> tuple[ActionKind, ...]:
    """Return semantically useful single-skill actions, failing closed by ABI."""

    abi = SkillABI.reference()
    actions = [ActionKind.NOOP]
    for action in ACTION_ORDER[1:]:
        skill = action_skill(action)
        if skill is None:
            continue
        descriptor = abi.descriptor(skill)
        if layout not in descriptor.allowed_layouts:
            continue
        # Memory is meaningful here only on a chronological sequence.  Likewise,
        # non-causal attention is excluded from sequential controller choices.
        if skill is SkillKind.GATED_MEMORY and layout is not PrimitiveLayout.SEQUENCE:
            continue
        if layout is PrimitiveLayout.SEQUENCE and not descriptor.causal:
            continue
        actions.append(action)
    return tuple(actions)


def action_cost(action: ActionKind) -> int:
    return {
        ActionKind.NOOP: 0,
        ActionKind.BOTTLENECK_RESIDUAL: 1_308,
        ActionKind.CAUSAL_CONV1D: 7_056,
        ActionKind.GRID_CONV2D: 23_232,
        ActionKind.GLOBAL_ATTENTION: 9_504,
        ActionKind.CAUSAL_ATTENTION: 9_504,
        ActionKind.GATED_MEMORY: 23_568,
    }[action]


@dataclass(frozen=True, slots=True)
class Galaxy0Config:
    discovery_seeds: tuple[int, ...] = tuple(range(59_700, 59_710))
    evaluation_seeds: tuple[int, ...] = tuple(range(59_800, 59_806))
    pairs_per_split: int = 32
    batch_size: int = 64
    updates: int = 64
    evaluation_interval: int = 16
    phenotype_learning_rate: float = 2e-3
    genome_learning_rate: float = 1e-3
    weight_decay: float = 8e-5
    gradient_clip: float = 3.0
    activation_gain: float = 0.25
    utility_auc_weight: float = 0.35
    utility_cost_weight: float = 0.0025
    ensemble_size: int = 5
    controller_hidden: int = 64
    controller_epochs: int = 700
    controller_learning_rate: float = 2e-3
    minimum_action_support: int = 8
    uncertainty_scale: float = 0.25
    deployment_margin: float = 0.0
    commit_margin: float = 0.005
    maximum_endpoint_damage: float = 0.03
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 59_700_031
    schema: str = SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError(f"unsupported GALAXY.0 config schema: {self.schema}")
        if not self.discovery_seeds or not self.evaluation_seeds:
            raise ValueError("discovery and evaluation seeds must be non-empty")
        if set(self.discovery_seeds) & set(self.evaluation_seeds):
            raise ValueError("discovery and evaluation seeds must be disjoint")
        if len(set(self.discovery_seeds)) != len(self.discovery_seeds):
            raise ValueError("discovery seeds must be unique")
        if len(set(self.evaluation_seeds)) != len(self.evaluation_seeds):
            raise ValueError("evaluation seeds must be unique")
        positive_ints = (
            self.pairs_per_split,
            self.batch_size,
            self.updates,
            self.evaluation_interval,
            self.ensemble_size,
            self.controller_hidden,
            self.controller_epochs,
            self.minimum_action_support,
            self.bootstrap_replicates,
        )
        if any(value < 1 for value in positive_ints):
            raise ValueError("integer configuration values must be positive")
        if self.updates % self.evaluation_interval != 0:
            raise ValueError("updates must be divisible by evaluation_interval")
        positive = (
            self.phenotype_learning_rate,
            self.genome_learning_rate,
            self.gradient_clip,
            self.controller_learning_rate,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("learning rates and gradient clip must be finite and positive")
        bounded = (
            self.activation_gain,
            self.utility_auc_weight,
            self.uncertainty_scale,
            self.maximum_endpoint_damage,
        )
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in bounded):
            raise ValueError("bounded configuration values must lie in [0,1]")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight decay must be finite and non-negative")
        if not math.isfinite(self.utility_cost_weight) or self.utility_cost_weight < 0.0:
            raise ValueError("utility cost weight must be finite and non-negative")
        if not math.isfinite(self.deployment_margin) or not math.isfinite(self.commit_margin):
            raise ValueError("decision margins must be finite")

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["discovery_seeds"] = list(self.discovery_seeds)
        payload["evaluation_seeds"] = list(self.evaluation_seeds)
        return payload

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
