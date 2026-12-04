"""Read-only development consultation. No calibrated or autonomous recommendation."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
from galaxy2_r14.core import verified_from
from neurodev_galaxy2.durability import load_checkpoint, load_json
from neurodev_galaxy2.provenance import file_sha256

from .common import capture_rng, restore_rng, verify_freeze
from .features import compute, validate_receiver
from .graph import encode
from .learning import predict_exported
from .models import CONFIGS, PairPredictor, ablate, descriptors, graph_batch
from .training import measure


class ShadowService:
    """A named OOF ensemble for debugging only, not a validated final model."""

    def __init__(self, root, *, config="ridge", fold=0):
        if type(fold) is not int or fold not in range(3):
            raise ValueError("unknown development fold")
        root = Path(root)
        manifest = load_json(root / "freeze.json")
        verify_freeze(root.parent)
        if file_sha256(root.parent / "freeze.json") != manifest["data_freeze"]:
            raise ValueError("predictor data freeze changed")
        for path, digest in manifest["files"].items():
            if file_sha256(Path(path)) != digest:
                raise ValueError("predictor source no longer matches freeze")
        configs = {c["name"]: c for c in CONFIGS}
        if config not in configs:
            raise ValueError("unknown predictor configuration")
        self.config, self.members, self.fold = configs[config], [], fold
        for index in range(3):
            directory = root / config / f"fold_{fold}_member_{index}"
            predictions = load_json(directory / "predictions.json")
            if self.config["kind"] in ("additive", "ridge", "tree"):
                record = load_json(directory / "model.json")
                center, scale = (
                    record["normalizer"]["center"],
                    record["normalizer"]["scale"],
                )
                model = record["estimator"]
            else:
                record = load_checkpoint(
                    directory / "checkpoint.json", device=torch.device("cpu")
                )
                rng = capture_rng()
                try:
                    model = PairPredictor(self.config, **record["dimensions"])
                    model.load_state_dict(record["model"])
                    model.eval()
                finally:
                    restore_rng(rng)
                center, scale = record["center"].numpy(), record["scale"].numpy()
            if record["identity"] != predictions["identity"]:
                raise ValueError("model/prediction identity mismatch")
            self.members.append(
                {
                    "model": model,
                    "center": np.asarray(center),
                    "scale": np.asarray(scale),
                    "train_identity": record["identity"]["train"],
                    "artifact": str(directory),
                }
            )

    @torch.inference_mode()
    def query(
        self,
        q,
        p,
        candidates,
        parent,
        support,
        *,
        resource_limits=None,
        horizon=256,
        budget=2,
    ):
        if (
            type(horizon) is not int
            or horizon != 256
            or type(budget) is not int
            or budget != 2
        ):
            raise ValueError(
                "development domain is 256 updates and two candidate probes"
            )
        if q.get("regime") != "F":
            raise ValueError("no established-P predictor has been fitted")
        if len(candidates) != 4:
            raise ValueError("exactly four candidates required")
        validate_receiver(parent, q)
        if set(parent.head) != {"body", "readout"} or any(
            float(v.detach()) != 0 for v in parent.gates.values()
        ):
            raise ValueError("F receiver must have the trained neutral topology")
        if any(p.device.type != "cpu" for p in parent.parameters()):
            raise ValueError("shadow consultation uses an explicit CPU receiver")
        if [type(m) for m in parent.head["body"]] != [
            torch.nn.Linear,
            torch.nn.GELU,
            torch.nn.Linear,
        ]:
            raise ValueError("receiver topology outside fitted domain")
        if (
            parent.head["body"][0].in_features,
            parent.head["body"][0].out_features,
            parent.head["body"][2].in_features,
            parent.head["body"][2].out_features,
        ) != (48, 16, 16, 48):
            raise ValueError("receiver topology outside fitted domain")
        readout = parent.head["readout"]
        if (
            [type(m) for m in readout] != [torch.nn.LayerNorm, torch.nn.Linear]
            or tuple(readout[0].normalized_shape) != (48,)
            or (readout[1].in_features, readout[1].out_features) != (48, 2)
        ):
            raise ValueError("receiver readout outside fitted domain")
        rows, costs = [], []
        for row in [p, *candidates]:
            verified = verified_from(row)
            if row["genome"]["layout"] != q["layout"]:
                raise ValueError("mixed layouts")
            checked = {
                **copy.deepcopy(row),
                "graph": encode(row),
                "program_sha256": verified.program_sha256,
            }
            rows.append(checked)
            costs.append(verified.cost.to_dict())
        if len({r["program_sha256"] for r in rows}) != 5:
            raise ValueError("development domain requires five distinct pieces")
        if resource_limits is not None and type(resource_limits) is not dict:
            raise ValueError("resource limits must be a mapping")
        limits = {} if resource_limits is None else resource_limits
        for key, bound in limits.items():
            if (
                key not in costs[0]
                or type(costs[0][key]) not in (float, int)
                or type(bound) not in (float, int)
                or not math.isfinite(bound)
                or bound < 0
            ):
                raise ValueError("unknown or nonfinite resource limit")
        # Limits apply to Q's incremental verified cost. Host/P costs are not hidden as free.
        violations = [
            [key for key, bound in limits.items() if cost[key] > bound]
            for cost in costs[1:]
        ]
        features = compute(q, rows[0], rows[1:], parent, support)
        if measure(parent, support["a_qual"], torch.device("cpu"))["accuracy"] < 0.85:
            raise ValueError("unqualified receiver")
        pool = {"p_program": rows[0], "features": features}
        vectors, spans = [], {}
        for i, row in enumerate(rows[1:]):
            vector = []
            for key, value in descriptors(
                pool, {"program": row, "features": features["candidates"][i]}
            ).items():
                spans[key] = (len(vector), len(vector) + len(value))
                vector += value
            vectors.append(vector)
        x = ablate(np.asarray(vectors, np.float32), spans, self.config)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite predecision features")
        graph = graph_batch([(rows[0]["graph"], r["graph"]) for r in rows[1:]])
        predictions = []
        for member in self.members:
            center, scale = member["center"], member["scale"]
            if x.shape[1] != len(center):
                raise ValueError("feature schema changed")
            z = (x - center) / scale
            # No fitted OOD/calibration head: do not manufacture a radius or accept flag.
            model = member["model"]
            predictions.append(
                model(torch.tensor(z, dtype=torch.float32), graph).numpy()
                if isinstance(model, torch.nn.Module)
                else predict_exported(model, z)
            )
        predicted = np.mean(predictions, axis=0) / 100
        effects = [
            {
                "marginal_B": float(v[0] + v[1]),
                "interaction_B": float(v[1]),
                "marginal_A": float(v[2]),
                "interval": None,
                "hard_valid": not violations[i],
                "violations": violations[i],
            }
            for i, v in enumerate(predicted)
        ]
        ranking = sorted(
            [i for i in range(4) if not violations[i]],
            key=lambda i: (-effects[i]["marginal_B"], i),
        )
        return {
            "status": "SHADOW_DEVELOPMENT_ONLY",
            "effects": effects,
            "ranking": ranking,
            "config": self.config["name"],
            "fold": self.fold,
            "members": 3,
            "exact_incremental_Q_costs": costs[1:],
            "exact_P_costs": costs[0],
            "host_parameter_count": sum(v.numel() for v in parent.parameters()),
            "optimizer_steps": 0,
            "receiver_mutated": False,
            "memory_head": None,
            "repair_head": None,
            "ood_calibration": None,
            "calibrated_intervals": None,
            "automatic_deployment_allowed": False,
            "required_operational_adaptations": 3,
            "no_addition_is_P": True,
            "requires_fresh_validation": True,
            "features": features,
        }
