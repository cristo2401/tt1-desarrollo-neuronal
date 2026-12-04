from __future__ import annotations

import time
from collections import Counter, defaultdict

import numpy as np
from neurodev_galaxy2.durability import load_json, save_json

from .common import ART, TARGETS, put, settings
from .dataset import arrays, assemble, partitions
from .models import Predictor, load_predictor, save_predictor


def clean(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    return value


def configurations():
    configs = [
        {"name": "zero", "kind": "zero", "mode": "full", "value": 1},
        {"name": "mean", "kind": "mean", "mode": "full", "value": 1},
    ]
    for mode in ("resources", "program", "context", "no_functional"):
        configs.append({"name": mode + "_ridge", "kind": "ridge", "mode": mode, "value": 10})
    for alpha in (0.1, 10, 100):
        configs.append({"name": f"ridge_{alpha}", "kind": "ridge", "mode": "full", "value": alpha})
    for depth in (3, 6):
        configs.append({"name": f"trees_{depth}", "kind": "trees", "mode": "full", "value": depth})
    configs.append({"name": "neighbors", "kind": "knn", "mode": "program", "value": 5})
    for width in (32, 64):
        configs.append({"name": f"mlp_{width}", "kind": "mlp", "mode": "full", "value": width})
    return configs


def fit_model(config, x, y, names, rows, indices, directory):
    path = directory / "model.json"
    if path.exists():
        return load_predictor(path)
    counts = Counter(rows[i]["seed_group"] for i in indices)
    weights = np.array([1 / counts[rows[i]["seed_group"]] for i in indices])
    weights *= len(weights) / weights.sum()
    members = []
    for seed in (731, 732, 733) if config["kind"] == "mlp" else (731,):
        model = Predictor(config["kind"], config["mode"], config["value"], seed)
        model.fit(
            x[indices],
            y[indices],
            names,
            weights,
            checkpoint=directory / f"member_{seed}.json",
            epochs=settings()["predictor_epochs"],
        )
        members.append(model)
    save_predictor(path, members)
    return members


def predict(members, x):
    estimates = np.stack([m.predict(x) for m in members])
    # Missing heads remain missing, not zero effects.
    valid = np.isfinite(estimates)
    return np.divide(
        np.where(valid, estimates, 0).sum(0),
        valid.sum(0),
        out=np.full(estimates.shape[1:], np.nan),
        where=valid.sum(0) > 0,
    )


def grouped_mae(y, p, groups):
    values = defaultdict(list)
    for target, estimate, group in zip(y, p, groups):
        if np.isfinite(target) and np.isfinite(estimate):
            values[group].append(abs(target - estimate))
    return float(np.mean([np.mean(v) for v in values.values()])) if values else None


def learn(catalog):
    rows = assemble(catalog)
    names, x, y = arrays(rows)
    split = partitions(rows, catalog)
    root = ART / "learning"
    put(
        root / "feature_contract.json",
        {
            "names": names,
            "targets": list(TARGETS),
            "d_prefix_only_target_3": True,
            "forbidden_inputs": [
                "effects",
                "absolute",
                "state",
                "method",
                "selection",
                "seed",
                "mechanism_id",
            ],
            "numeric_failure_head": "NOT_TRAINED_NO_NEGATIVE_CLASS_SUPPORT",
        },
    )
    scores = []
    for config in configurations():
        path = root / "cv" / config["name"] / "score.json"
        if path.exists():
            scores.append(load_json(path))
            continue
        started = time.perf_counter()
        predicted = np.full_like(y, np.nan)
        for f, fold in enumerate(split["folds"]):
            members = fit_model(
                config, x, y, names, rows, fold["fit"], root / "cv" / config["name"] / str(f)
            )
            predicted[fold["validation"]] = predict(members, x[fold["validation"]])
        metrics = [
            grouped_mae(
                y[split["train"], k],
                predicted[split["train"], k],
                [rows[i]["seed_group"] for i in split["train"]],
            )
            for k in range(6)
        ]
        result = {"config": config, "mae": metrics, "seconds": time.perf_counter() - started}
        put(path, result)
        scores.append(result)
        save_json(
            root / "live_status.json",
            {
                "status": "CROSS_VALIDATING",
                "completed": len(scores),
                "expected": len(configurations()),
                "last": config["name"],
            },
        )
        print({"model": config["name"], "grouped_MAE_B": metrics[0]}, flush=True)
    eligible = [
        s
        for s in scores
        if s["config"]["mode"] == "full" and s["config"]["kind"] not in ("zero", "mean")
    ]
    winner = min(eligible, key=lambda r: (r["mae"][0], r["config"]["name"]))
    baseline_names = {"zero", "mean", "resources_ridge", "program_ridge", "neighbors"}
    baseline = min(
        [s for s in scores if s["config"]["name"] in baseline_names],
        key=lambda r: (r["mae"][0], r["config"]["name"]),
    )
    final_models = {}
    for label, record in (("learned", winner), ("baseline", baseline)):
        final_models[label] = fit_model(
            record["config"], x, y, names, rows, split["train"], root / label
        )
    cal = split["calibration"]
    pred = predict(final_models["learned"], x[cal])
    groups = [rows[i]["seed_group"] for i in cal]
    intervals, errors = [], []
    for k in range(6):
        residuals = defaultdict(list)
        for i, group, p in zip(cal, groups, pred[:, k]):
            if np.isfinite(y[i, k]) and np.isfinite(p):
                residuals[group].append(float(y[i, k] - p))
        errors.append([float(np.mean(v)) for v in residuals.values()])
        if len(residuals) < settings()["minimum_calibration_groups"]:
            intervals.append(None)
        else:
            # Group-max calibration; finite-sample rank, no OOD coverage promise.
            absolute = sorted(max(abs(a) for a in v) for v in residuals.values())
            index = min(len(absolute) - 1, int(np.ceil((len(absolute) + 1) * 0.90)) - 1)
            intervals.append(float(absolute[index]))
    summary = {
        "status": "DEVELOPMENT_COMPLETE_RESERVED_UNOPENED",
        "selected_model": winner,
        "selected_baseline": baseline,
        "scores": scores,
        "training_rows": len(split["train"]),
        "calibration_rows": len(cal),
        "purged_rows": len(split["purged"]),
        "calibration_groups": len(set(groups)),
        "interval_radius": intervals,
        "calibration_signed_group_residuals": errors,
        "uncertainty_scope": "GROUPED_DEVELOPMENT_CALIBRATION_NOT_OOD_GUARANTEE",
        "heads_without_calibration": [TARGETS[k] for k, v in enumerate(intervals) if v is None],
        "rows_with_missing_candidate_outcomes": int(np.isnan(y[:, 0]).sum()),
        "historical_gate_unchanged": True,
        "ood_distance_threshold": max(
            5.0,
            float(
                np.quantile(
                    np.max(
                        np.abs(
                            (x[cal] - final_models["learned"][0].mean)
                            / final_models["learned"][0].scale
                        ),
                        axis=1,
                    ),
                    0.95,
                )
            ),
        ),
    }
    put(root / "summary.json", clean(summary))
    return summary
