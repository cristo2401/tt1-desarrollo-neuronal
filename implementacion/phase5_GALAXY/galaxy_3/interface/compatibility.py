"""Read-only consultation interface; never inserts, trains or deploys a patch."""

from __future__ import annotations

import time

import numpy as np
from galaxy2_r14.core import verified_from
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.common import ART, TARGETS, assert_freeze
from galaxy3.features import compute
from galaxy3.learning import clean, predict
from galaxy3.models import load_predictor


class CompatibilityEvaluator:
    def __init__(self):
        assert_freeze("reserved")
        self.names = load_json(ART / "learning/feature_contract.json")["names"]
        self.calibration = load_json(ART / "learning/summary.json")
        self.models = load_predictor(ART / "learning/learned/model.json")
        self.model_sha256 = file_sha256(ART / "learning/learned/model.json")

    def query(
        self,
        description,
        parent,
        support,
        *,
        piece_seed,
        lesion_seed,
        resource_limits=None,
        profile="acquisition",
    ):
        """Support contains only a_qual and b_train. Inputs are CPU, B×8×48.

        d_* probes represent an actually lesioned clone and inform only the repair head.
        A positive score permits consideration in a shadow trial, never automatic insertion.
        """
        if profile not in ("acquisition", "conservation"):
            raise ValueError("unknown need profile")
        started = time.perf_counter()
        program = verified_from(description)
        costs = program.cost.to_dict()
        limits = resource_limits or {}
        for name, bound in limits.items():
            if name not in costs or not isinstance(costs[name], (int, float)) or bound < 0:
                raise ValueError("unknown or invalid resource constraint")
        violations = [name for name, bound in limits.items() if costs[name] > bound]
        base = {
            "program_sha256": program.program_sha256,
            "model_sha256": self.model_sha256,
            "exact_costs": costs,
            "automatic_deployment_allowed": False,
            "scope": "PROCEDURAL_CARRIER_8x48_ADAMW_256_UPDATES_EXPLORATORY",
            "profile": profile,
            "hard_valid": not violations,
            "resource_violations": violations,
        }
        if violations:
            return {**base, "recommendation": "REJECT_RESOURCE_LIMIT", "effects": None}
        features, failure = compute(description, parent, support, piece_seed, lesion_seed)
        if failure:
            return {
                **base,
                "recommendation": "REJECT_NUMERICAL_PROBE",
                "reason": failure,
                "effects": None,
            }
        if set(features) != set(self.names):
            raise ValueError("feature schema differs from the frozen model")
        x = np.array([[features[k] for k in self.names]])
        mean = predict(self.models, x)[0]
        radius = self.calibration["interval_radius"]
        distance = float(np.max(np.abs((x - self.models[0].mean) / self.models[0].scale)))
        ood = distance > self.calibration["ood_distance_threshold"]
        effects = {}
        for k, name in enumerate(TARGETS):
            effects[name] = {
                "mean": mean[k],
                "calibrated": radius[k] is not None,
                "interval90": None
                if radius[k] is None
                else [max(-1, mean[k] - radius[k]), min(1, mean[k] + radius[k])],
            }
        safe = (
            not ood
            and radius[0] is not None
            and radius[1] is not None
            and mean[0] - radius[0] > 0
            and mean[1] - radius[1] >= -0.01
        )
        recommend = (mean[0] > 0 and not ood) if profile == "acquisition" else safe
        return clean(
            {
                **base,
                "effects": effects,
                "ood": ood,
                "support_distance": distance,
                "recommendation": "CONSIDER_SHADOW_TRIAL" if recommend else "NOOP_ABSTAIN",
                "conservative_eligible": safe,
                "seconds": time.perf_counter() - started,
                "receptor_mutated": False,
                "new_training_performed": False,
            }
        )
