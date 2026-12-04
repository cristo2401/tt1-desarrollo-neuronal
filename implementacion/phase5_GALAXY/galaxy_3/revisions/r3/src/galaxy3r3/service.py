"""Fail-closed base consultation. No training, patch execution, or version promotion."""

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from galaxy2_r14.core import CarrierModel, LinearAnchor, accuracy, verified_from
from galaxy3r1.common import ART as R1
from galaxy3r1.common import assert_freeze
from galaxy3r1.features import compute
from neurodev_galaxy2.arena import ArenaSplit, MechanisticDataset, _dataset_sha256
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import TwinBranch

from galaxy3.catalog import queries
from galaxy3.common import ART as V1
from galaxy3.common import TARGETS, query_key
from galaxy3.dataset import columns
from galaxy3.features import historical_queries
from galaxy3.models import load_predictor

from .uncertainty import SupportGeometry


class FrozenPredictor:
    def __init__(self, version):
        if version not in ("v1", "r1"):
            raise ValueError("explicit frozen v1/r1 required; R2 has no promoted model")
        assert_freeze("reserved")
        self.version = version
        root = V1 if version == "v1" else R1
        self.sha256 = file_sha256(root / "learning/learned/model.json")
        self.summary = load_json(root / "learning/summary.json")
        models = load_predictor(root / "learning/learned/model.json")
        if version == "v1":
            self.members = models
            self.radii = self.summary["interval_radius"]
            model = models[0]
            ix = [i for i, n in enumerate(model.names) if not n.startswith("d_")]
            self.support_names = [model.names[i] for i in ix]
            self.center, self.scale = model.mean[ix], model.scale[ix]
            # Original calibration features only, never reserved outcomes or future lesion.
            catalog = load_json(root / "catalog.json")
            paths = [
                root / "historical/features" / (q["job"] + ".json")
                for q in historical_queries(catalog)
            ]
            paths += [
                root / "development/features" / (query_key(q) + ".json")
                for q in queries(catalog, "development")
            ]
            cal = load_json(root / "learning/partitions.json")["calibration"]
            self.calibration_feature_files = [str(paths[i]) for i in cal]
            self.legacy_limit = self.summary["ood_distance_threshold"]
        else:
            if models.config["kind"] != "regression":
                raise ValueError("review adapter only supports the sealed R1 regression winner")
            self.members = [models.effects]
            self.radii = self.summary["calibration_radius"]
            self.support_names = [models.names[i] for i in self.summary["support_indices"]]
            self.center, self.scale = self.summary["support_center"], self.summary["support_scale"]
            self.legacy_limit = self.summary["ood_limit"]
            self.calibration_feature_files = [
                str(p) for p in sorted((R1 / "calibration/features").glob("*.json"))
            ]
        if any(n.startswith("d_") for n in self.support_names):
            raise ValueError("lesion features in acquisition support")
        self.geometry = SupportGeometry(
            self.support_names,
            self.center,
            self.scale,
            [load_json(Path(p))["features"] for p in self.calibration_feature_files],
        )
        self.limit = self.geometry.limit

    def distance(self, features):
        return self.geometry.score(features)["distance"]

    def predict(self, features):
        """Repair is not evaluated: no fabricated damaged-receiver inputs."""
        result = []
        for target in range(6):
            estimates = []
            if target != 3:
                for model in self.members:
                    if model.kind != "trees":
                        raise ValueError("adapter must be reviewed for a different model kind")
                    if not model.available[target]:
                        continue
                    ix = columns(model.names, model.mode, target)
                    names = [model.names[i] for i in ix]
                    if any(n.startswith("d_") for n in names):
                        raise ValueError("future lesion entered a pre-lesion prediction")
                    x = np.asarray([features[n] for n in names])
                    if not np.isfinite(x).all():
                        raise ValueError("nonfinite predictor features")
                    z = ((x - model.mean[ix]) / model.scale[ix]).clip(-20, 20)
                    estimates.append(float(model.estimators[target].predict(z[None])[0]))
            result.append(float(np.clip(np.mean(estimates), -1, 1)) if estimates else None)
        return result


def validate_support(support, layout):
    if set(support) != {"a_qual", "b_train"}:
        raise ValueError("only predecision a_qual and b_train support permitted")
    a, b = support["a_qual"], support["b_train"]
    if type(a) is not LinearAnchor or a.manifest()["role"] != "a_qual":
        raise ValueError("A support must be the qualification panel, not a final panel")
    if type(b) is not MechanisticDataset or b.split != ArenaSplit.SEARCH_TRAIN:
        raise ValueError("B support must be training support, not an inner/final panel")
    for panel in (a, b):
        if panel.manifest()["layout"] != layout:
            raise ValueError("support and program layouts differ")
        x, y, resets = panel.device_tensors(torch.device("cpu"))
        if x.dtype != torch.float32 or x.ndim != 3 or tuple(x.shape[1:]) != (8, 48) or len(x) < 64:
            raise ValueError("support requires float32 N>=64 by 8 by 48")
        if y.dtype != torch.int64 or y.shape != (len(x),) or not ((y == 0) | (y == 1)).all():
            raise ValueError("binary int64 support targets required")
        if resets.dtype != torch.bool or resets.shape != y.shape or not torch.isfinite(x).all():
            raise ValueError("invalid support resets or nonfinite inputs")
        if panel.sha256 != _dataset_sha256(x, y, resets):
            raise ValueError("support tensors no longer match their provenance hash")


def validate_receiver(description, parent):
    if type(parent) is not CarrierModel or parent.block is not None or parent.is_program:
        raise ValueError("only a pristine CarrierModel receiver is supported")
    if parent.branch != TwinBranch.NOOP_RESOURCE_SHAM or float(parent.active_gain.detach()) != 0:
        raise ValueError("receiver must have the neutral NOOP branch")
    if any(
        p.device.type != "cpu" or p.dtype != torch.float32 or not torch.isfinite(p).all()
        for p in parent.parameters()
    ):
        raise ValueError("finite CPU float32 receiver required")
    if set(parent.head) != {"body", "readout"}:
        raise ValueError("receiver architecture differs from the trained domain")
    body, readout = parent.head["body"], parent.head["readout"]
    if [type(m) for m in body] != [torch.nn.Linear, torch.nn.GELU, torch.nn.Linear] or [
        type(m) for m in readout
    ] != [torch.nn.LayerNorm, torch.nn.Linear]:
        raise ValueError("receiver architecture differs from the trained domain")
    width = body[0].out_features
    if (width, parent.insertion) not in ((16, "PRE_BODY"), (32, "POST_BODY")):
        raise ValueError("receiver outside evaluated width/insertion pairs")
    if (
        (body[0].in_features, body[2].in_features, body[2].out_features) != (48, width, 48)
        or tuple(readout[0].normalized_shape) != (48,)
        or (readout[1].in_features, readout[1].out_features) != (48, 2)
    ):
        raise ValueError("receiver tensor interfaces differ")
    if (description["width"], description["insertion"]) != (width, parent.insertion):
        raise ValueError("description does not match receiver")


class CompatibilityService:
    def __init__(self, version):
        self.predictor = FrozenPredictor(version)

    def query(
        self,
        description,
        parent,
        support,
        *,
        piece_seed,
        resource_limits=None,
        adaptation_updates=256,
        optimizer="AdamW",
        profile="acquisition",
    ):
        started = time.perf_counter()
        if profile not in ("acquisition", "conservation"):
            raise ValueError("unsupported profile; actual damaged-receiver repair remains separate")
        if adaptation_updates != 256 or optimizer != "AdamW":
            raise ValueError("training budget/optimizer outside fitted domain")
        if type(piece_seed) is not int or piece_seed < 0:
            raise ValueError("nonnegative integer piece seed required")
        validate_receiver(description, parent)
        program = verified_from(description)
        costs = program.cost.to_dict()
        limits = {} if resource_limits is None else resource_limits
        for name, bound in limits.items():
            if (
                name not in costs
                or type(costs[name]) not in (int, float)
                or type(bound) not in (int, float)
                or not math.isfinite(bound)
                or bound < 0
            ):
                raise ValueError("unknown or invalid finite resource limit")
        base = {
            "schema": "galaxy3-reviewed-consultation-v1",
            "version": self.predictor.version,
            "program_sha256": program.program_sha256,
            "model_sha256": self.predictor.sha256,
            "exact_costs": costs,
            "optimizer_steps": 0,
            "automatic_deployment_allowed": False,
            "requires_inner_verification": True,
            "receptor_mutated": False,
            "scope": "LEARNED_A_CPU_FLOAT32_8x48_FIXED_ADAMW_256_SINGLE_PIECE",
            "profile": profile,
        }
        violations = [n for n, bound in limits.items() if costs[n] > bound]
        if violations:
            return {
                **base,
                "hard_valid": False,
                "effects": None,
                "recommendation": "REJECT_RESOURCE_LIMIT",
                "violations": violations,
            }
        validate_support(support, description["genome"]["layout"])
        shadow = copy.deepcopy(parent)
        qualification = accuracy(shadow, support["a_qual"], torch.device("cpu"))
        if qualification < 0.85:
            return {
                **base,
                "hard_valid": True,
                "effects": None,
                "recommendation": "ABSTAIN_UNQUALIFIED_ANCHOR",
                "A_qualification": qualification,
            }
        # Cloning and fork_rng preserve caller weights, buffers, gradients and RNG on failure too.
        with torch.random.fork_rng(devices=[]):
            features, failure = compute(description, shadow, support, piece_seed, 0)
        features = {k: v for k, v in features.items() if not k.startswith("d_")}
        if failure:
            return {
                **base,
                "hard_valid": True,
                "effects": None,
                "recommendation": "REJECT_NUMERICAL_PROBE",
                "reason": failure,
            }
        mean = self.predictor.predict(features)
        support_status = self.predictor.geometry.status(features)
        distance, ood = support_status["distance"], support_status["ood"]
        episodic = support["b_train"].mechanism.episodic and bool(program.physical_program.states)
        effects = {}
        for i, name in enumerate(TARGETS):
            reason = (
                "REQUIRES_EXPLICIT_DAMAGED_RECEIVER"
                if i == 3
                else ("NO_EPISODIC_STATE_SUPPORT" if i >= 4 and not episodic else None)
            )
            value = None if reason else mean[i]
            radius = self.predictor.radii[i] if value is not None else None
            effects[name] = {
                "mean": value,
                "available": value is not None,
                "unavailable_reason": reason,
                "calibrated": radius is not None,
                "calibration_scope": "HISTORICAL_MARGINAL_NOT_OOD_OR_SELECTED_RISK",
                "interval90": None
                if radius is None
                else [max(-1, value - radius), min(1, value + radius)],
            }
        b, a = effects["B_delta"], effects["retention_delta"]
        safe = (
            not ood
            and b["interval90"] is not None
            and a["interval90"] is not None
            and b["interval90"][0] > 0
            and a["interval90"][0] >= -0.01
        )
        consider = not ood and b["mean"] is not None and b["mean"] > 0
        if profile == "conservation":
            consider = safe
        return {
            **base,
            "hard_valid": True,
            "effects": effects,
            "support_distance": distance,
            "support_limit": self.predictor.limit,
            "novel_constant_features": support_status["novel_constant_features"],
            "ood": ood,
            "ood_is_empirical_alarm_not_guarantee": True,
            "conservative_eligible": safe,
            "recommendation": "CONSIDER_SHADOW_TRIAL" if consider else "NOOP_ABSTAIN",
            "seconds": time.perf_counter() - started,
        }
