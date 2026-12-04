"""Support-aware supervised utility ensemble for safe structural selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from .arena import FEATURE_NAMES, ProbeSignature
from .contracts import ACTION_INDEX, ACTION_ORDER, ActionKind, Galaxy0Config

CONTROLLER_SCHEMA: Final = "phase5-galaxy0-support-ranker-v1"


class UtilityNetwork(nn.Module):
    def __init__(self, feature_dimension: int, hidden_dimension: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dimension, hidden_dimension),
            nn.SiLU(),
            nn.LayerNorm(hidden_dimension),
            nn.Linear(hidden_dimension, hidden_dimension),
            nn.SiLU(),
            nn.Linear(hidden_dimension, len(ActionKind)),
        )

    def forward(self, features: Tensor) -> Tensor:
        return cast(Tensor, self.network(features))


@dataclass(frozen=True, slots=True)
class ControllerDecision:
    action: ActionKind
    predicted_advantage: float
    lower_confidence_bound: float
    uncertainty: float
    ood: bool
    fallback: bool
    reason: str
    support: int
    predictions: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action.value,
            "predicted_advantage": self.predicted_advantage,
            "lower_confidence_bound": self.lower_confidence_bound,
            "uncertainty": self.uncertainty,
            "ood": self.ood,
            "fallback": self.fallback,
            "reason": self.reason,
            "support": self.support,
            "predictions": list(self.predictions),
        }


@dataclass(frozen=True, slots=True)
class TrainingExample:
    signature: ProbeSignature
    advantages: tuple[float, ...]
    legal: tuple[bool, ...]

    def __post_init__(self) -> None:
        if len(self.advantages) != len(ActionKind) or len(self.legal) != len(ActionKind):
            raise ValueError("training target dimension mismatch")
        if not self.legal[ACTION_INDEX[ActionKind.NOOP]]:
            raise ValueError("NOOP must always be legal")
        values = torch.tensor(self.advantages)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("training advantages must be finite")


class SupportAwareController:
    """Ensemble that abstains outside support or without positive conservative value."""

    def __init__(self, config: Galaxy0Config, *, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.models = nn.ModuleList(
            UtilityNetwork(len(FEATURE_NAMES), config.controller_hidden)
            for _ in range(config.ensemble_size)
        ).to(device)
        self.feature_mean = torch.zeros(len(FEATURE_NAMES), device=device)
        self.feature_std = torch.ones(len(FEATURE_NAMES), device=device)
        self.feature_min = torch.zeros(len(FEATURE_NAMES), device=device)
        self.feature_max = torch.zeros(len(FEATURE_NAMES), device=device)
        self.action_support = torch.zeros(len(ActionKind), dtype=torch.long, device=device)
        self.fitted = False

    def fit(self, examples: list[TrainingExample], *, seed: int) -> dict[str, object]:
        if len(examples) < 2:
            raise ValueError("controller fitting requires at least two episodes")
        features = torch.stack([example.signature.tensor() for example in examples]).to(self.device)
        targets = torch.tensor([example.advantages for example in examples], device=self.device)
        legal = torch.tensor([example.legal for example in examples], device=self.device)
        self.feature_mean = features.mean(dim=0)
        self.feature_std = features.std(dim=0, unbiased=False).clamp_min(1e-6)
        self.feature_min = features.amin(dim=0)
        self.feature_max = features.amax(dim=0)
        standardized = (features - self.feature_mean) / self.feature_std
        self.action_support = legal.sum(dim=0)
        losses: list[float] = []
        for member, model in enumerate(self.models):
            generator = torch.Generator(device="cpu").manual_seed(seed + 10_007 * member)
            indices = torch.randint(0, len(examples), (len(examples),), generator=generator)
            indices = indices.to(self.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=self.config.controller_learning_rate, weight_decay=1e-4
            )
            for _ in range(self.config.controller_epochs):
                prediction = model(standardized[indices])
                selected_legal = legal[indices]
                squared = (prediction - targets[indices]).square()
                regression = squared[selected_legal].mean()
                masked_prediction = prediction.masked_fill(~selected_legal, -1e9)
                masked_target = targets[indices].masked_fill(~selected_legal, -1e9)
                best = masked_target.argmax(dim=1)
                ranking = functional.cross_entropy(masked_prediction, best)
                loss = regression + 0.15 * ranking
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        self.fitted = True
        return {
            "schema": CONTROLLER_SCHEMA,
            "episodes": len(examples),
            "losses": losses,
            "action_support": {
                action.value: int(self.action_support[ACTION_INDEX[action]].item())
                for action in ACTION_ORDER
            },
        }

    @torch.inference_mode()
    def select(
        self,
        signature: ProbeSignature,
        legal_actions: tuple[ActionKind, ...],
    ) -> ControllerDecision:
        if not self.fitted:
            raise RuntimeError("controller must be fitted before selection")
        if ActionKind.NOOP not in legal_actions or len(set(legal_actions)) != len(legal_actions):
            raise ValueError("legal actions must be unique and contain NOOP")
        raw = signature.tensor().to(self.device)
        standardized = (raw - self.feature_mean) / self.feature_std
        span = self.feature_max - self.feature_min
        tolerance = 0.5 * span + 0.1 * self.feature_std
        outside_range = (raw < self.feature_min - tolerance) | (raw > self.feature_max + tolerance)
        ood = bool(outside_range.any() or (standardized.abs() > 8.0).any())
        if ood:
            return self._fallback("OOD_FALLBACK_NOOP", ood=True)

        ensemble = torch.stack([model(standardized.unsqueeze(0))[0] for model in self.models])
        means = ensemble.mean(dim=0)
        uncertainties = ensemble.std(dim=0, unbiased=False)
        noop_mean = means[ACTION_INDEX[ActionKind.NOOP]]
        advantages = means - noop_mean
        lower = advantages - self.config.uncertainty_scale * uncertainties
        legal_set = set(legal_actions)
        eligible: list[ActionKind] = []
        for action in legal_actions:
            support = int(self.action_support[ACTION_INDEX[action]].item())
            if support >= self.config.minimum_action_support:
                eligible.append(action)
        if ActionKind.NOOP not in eligible:
            return self._fallback("NOOP_SUPPORT_MISSING", ood=False)
        candidates = [action for action in eligible if action is not ActionKind.NOOP]
        if not candidates:
            return self._fallback("NO_SUPPORTED_STRUCTURAL_ACTION", ood=False)
        best = max(candidates, key=lambda action: float(lower[ACTION_INDEX[action]].item()))
        index = ACTION_INDEX[best]
        if best not in legal_set:
            raise RuntimeError("controller selected an illegal action")
        if float(lower[index].item()) <= self.config.deployment_margin:
            return self._fallback(
                "LOWER_CONFIDENCE_BOUND_NOT_POSITIVE",
                ood=False,
                predictions=tuple(float(value.item()) for value in advantages),
            )
        return ControllerDecision(
            action=best,
            predicted_advantage=float(advantages[index].item()),
            lower_confidence_bound=float(lower[index].item()),
            uncertainty=float(uncertainties[index].item()),
            ood=False,
            fallback=False,
            reason="SUPPORTED_POSITIVE_LCB",
            support=int(self.action_support[index].item()),
            predictions=tuple(float(value.item()) for value in advantages),
        )

    def checkpoint(self) -> dict[str, object]:
        if not self.fitted:
            raise RuntimeError("cannot checkpoint an unfitted controller")
        return {
            "schema": CONTROLLER_SCHEMA,
            "config_sha256": self.config.sha256(),
            "feature_names": list(FEATURE_NAMES),
            "models": self.models.state_dict(),
            "feature_mean": self.feature_mean.detach().cpu(),
            "feature_std": self.feature_std.detach().cpu(),
            "feature_min": self.feature_min.detach().cpu(),
            "feature_max": self.feature_max.detach().cpu(),
            "action_support": self.action_support.detach().cpu(),
        }

    def _fallback(
        self,
        reason: str,
        *,
        ood: bool,
        predictions: tuple[float, ...] | None = None,
    ) -> ControllerDecision:
        noop = ACTION_INDEX[ActionKind.NOOP]
        values = predictions if predictions is not None else tuple(0.0 for _ in ActionKind)
        return ControllerDecision(
            action=ActionKind.NOOP,
            predicted_advantage=0.0,
            lower_confidence_bound=0.0,
            uncertainty=0.0,
            ood=ood,
            fallback=True,
            reason=reason,
            support=int(self.action_support[noop].item()),
            predictions=values,
        )
