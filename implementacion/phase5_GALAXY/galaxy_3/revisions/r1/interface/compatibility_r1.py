"""Consult the sealed R1 predictor without training or inserting a candidate."""

import math
import time

import numpy as np
from galaxy2_r14.core import CarrierModel, verified_from
from galaxy3r1.common import ART, assert_freeze
from galaxy3r1.data import noop_features
from galaxy3r1.features import compute
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import TwinBranch

from galaxy3.common import TARGETS
from galaxy3.learning import clean
from galaxy3.models import load_predictor


class CompatibilityEvaluatorR1:
    def __init__(self):
        assert_freeze("reserved")
        self.names = load_json(ART / "learning/feature_contract.json")["names"]
        self.summary = load_json(ART / "learning/summary.json")
        self.model = load_predictor(ART / "learning/learned/model.json")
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
        if profile not in ("acquisition", "balanced", "conservative"):
            raise ValueError("unknown need profile")
        if not isinstance(parent, CarrierModel) or parent.block is not None:
            raise ValueError("only the studied pristine CarrierModel is supported")
        if (
            parent.branch != TwinBranch.NOOP_RESOURCE_SHAM
            or float(parent.active_gain.detach()) != 0
        ):
            raise ValueError("receiver is not a pristine NOOP carrier")
        if any(p.device.type != "cpu" for p in parent.parameters()):
            raise ValueError("the frozen R1 query contract requires CPU tensors")
        width = parent.head["body"][0].out_features
        if (width, parent.insertion) not in ((16, "PRE_BODY"), (32, "POST_BODY")):
            raise ValueError("receiver outside the studied width/insertion pairs")
        if (description["width"], description["insertion"]) != (width, parent.insertion):
            raise ValueError("description does not match receiver")
        started = time.perf_counter()
        program = verified_from(description)
        costs = program.cost.to_dict()
        limits = resource_limits or {}
        for name, bound in limits.items():
            if (
                name not in costs
                or not isinstance(costs[name], (int, float))
                or not isinstance(bound, (int, float))
                or not math.isfinite(bound)
                or bound < 0
            ):
                raise ValueError("unknown or invalid resource constraint")
        violations = [name for name, bound in limits.items() if costs[name] > bound]
        base = {
            "program_sha256": program.program_sha256,
            "model_sha256": self.model_sha256,
            "exact_costs": costs,
            "automatic_deployment_allowed": False,
            "scope": "PROCEDURAL_8x48_ADAMW_256_EXPLORATORY",
            "profile": profile,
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
            raise ValueError("features differ from the frozen schema")
        noop = noop_features(features)
        x = np.asarray([[f[k] for k in self.names] for f in (features, noop)])
        mean, score = self.model.predict(x)
        mean[1] = 0
        if self.model.config["kind"] == "regression":
            score[1] = 0
        support_indices = self.summary["support_indices"]
        distance = float(
            np.max(
                np.abs(
                    (x[0, support_indices] - self.summary["support_center"])
                    / self.summary["support_scale"]
                )
            )
        )
        ood = distance > self.summary["ood_limit"]
        radii = self.summary["calibration_radius"]
        effects = {
            name: {
                "mean": mean[0, k],
                "interval90": None
                if radii[k] is None
                else [max(-1, mean[0, k] - radii[k]), min(1, mean[0, k] + radii[k])],
            }
            for k, name in enumerate(TARGETS)
        }
        balanced = mean[0, 0] - self.summary["balanced_lambda"] * max(0, -mean[0, 1] - 0.01)
        safe = (
            not ood
            and radii[0] is not None
            and radii[1] is not None
            and mean[0, 0] - radii[0] > 0
            and mean[0, 1] - radii[1] >= -0.01
        )
        consider = {
            "acquisition": score[0] > score[1],
            "balanced": balanced > 0,
            "conservative": safe,
        }[profile] and not ood
        return clean(
            {
                **base,
                "effects": effects,
                "rank_score": score[0],
                "rank_margin_vs_noop": score[0] - score[1],
                "balanced_score": balanced,
                "support_distance": distance,
                "ood": ood,
                "conservative_eligible": safe,
                "recommendation": "CONSIDER_SHADOW_TRIAL" if consider else "NOOP_ABSTAIN",
                "requires_inner_verification": True,
                "receptor_mutated": False,
                "optimizer_steps": 0,
                "seconds": time.perf_counter() - started,
            }
        )
