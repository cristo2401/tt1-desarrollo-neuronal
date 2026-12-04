import time
from collections import defaultdict

import numpy as np
from neurodev_galaxy2.durability import load_json, save_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.learning import clean
from galaxy3.models import load_predictor

from .common import ART, V1, put, query_key
from .data import arrays, load_rows
from .models import configurations, fit, frozen_v1
from .policy import baseline_scores, decide, utility


def calibrated_intervals(rows, y, mean):
    radii, counts = [], []
    for k in range(6):
        grouped = defaultdict(list)
        for r, target, estimate in zip(rows, y[:, k], mean[:, k]):
            if r["noop"] or not np.isfinite(target) or not np.isfinite(estimate):
                continue
            q = r["query"]
            grouped[q["mechanism"], q["replica"]].append(abs(target - estimate))
        counts.append(len(grouped))
        if len(grouped) < 8:
            radii.append(None)
        else:
            values = sorted(max(v) for v in grouped.values())
            index = min(len(values) - 1, int(np.ceil((len(values) + 1) * 0.9)) - 1)
            radii.append(float(values[index]))
    return radii, counts


def learn(catalog, deadline=float("inf"), stopped=None):
    root = ART / "learning"
    if (root / "summary.json").exists():
        return load_json(root / "summary.json")
    rows = load_rows(catalog, "reused") + load_rows(catalog, "development")
    inputs = list((ART / "reused/features").glob("*.json"))
    for cohort in ("development", "calibration"):
        inputs += list((ART / cohort / "features").glob("*.json"))
        inputs += list((ART / cohort / "contexts").glob("*/result.json"))
    inputs += [
        V1 / r["query"]["cohort"] / "contexts" / query_key(r["query"]) / "result.json"
        for r in rows
        if r["fold"] == -1 and not r["noop"]
    ]
    put(root / "input_manifest.json", {"files": {str(p): file_sha256(p) for p in inputs}})
    names, x, y = arrays(rows)
    splits = []
    for f in range(3):
        val = [i for i, r in enumerate(rows) if r["fold"] == f]
        train = [i for i, r in enumerate(rows) if r["fold"] != f]
        assert not ({rows[i]["group"] for i in train} & {rows[i]["group"] for i in val})
        for field in ("family", "source_lineage"):
            assert not (
                {rows[i]["query"][field] for i in train if not rows[i]["noop"]}
                & {rows[i]["query"][field] for i in val if not rows[i]["noop"]}
            )
        splits.append({"train": train, "validation": val})
    put(
        root / "splits.json",
        {
            "folds": splits,
            "heldout_pools_have_eight_candidates": True,
            "validation_never_includes_reused_v1": True,
        },
    )
    put(
        root / "feature_contract.json",
        {
            "names": names,
            "gradient_probes_are_predecision": True,
            "d_prefix_only_repair_head": True,
            "no_final_panel_features": True,
        },
    )
    configs = configurations()
    scores = []
    for config in configs + [
        {"name": n} for n in ("uniform", "small", "large", "noop", "v1_frozen")
    ]:
        if stopped or time.perf_counter() >= deadline:
            save_json(
                root / "live_status.json", {"status": "PAUSED_RESUMABLE", "completed": len(scores)}
            )
            return None
        path = root / "cv" / config["name"] / "score.json"
        if path.exists():
            scores.append(load_json(path))
            continue
        started = time.perf_counter()
        fold_metrics, balances = [], defaultdict(list)
        for f, split in enumerate(splits):
            train, val = split["train"], split["validation"]
            validation = [rows[i] for i in val]
            if "kind" in config:
                model = fit(
                    config,
                    x[train],
                    y[train],
                    names,
                    [rows[i] for i in train],
                    root / "cv" / config["name"] / str(f),
                )
                means, rank = model.predict(x[val])
            elif config["name"] == "v1_frozen":
                means, rank = frozen_v1(x[val], names)
            else:
                means, rank = np.zeros((len(val), 6)), np.zeros(len(val))
            rank = baseline_scores(config["name"], validation, means, rank)
            means[[i for i, r in enumerate(validation) if r["noop"]]] = 0.0
            if "kind" not in config or config.get("kind") == "regression":
                rank[[i for i, r in enumerate(validation) if r["noop"]]] = 0.0
            fold_metrics.append(
                utility(
                    validation, decide(validation, means, rank, noop_only=config["name"] == "noop")
                )
            )
            if config.get("mode") in ("rich", "no_gradient"):
                for lam in (0.5, 1.0, 2.0, 4.0):
                    balances[str(lam)].append(
                        utility(validation, decide(validation, means, rank, balanced=lam))
                    )
        metrics = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0]}
        result = {
            "config": config,
            "utility": metrics,
            "folds": fold_metrics,
            "balanced": {
                lam: {k: float(np.mean([m[k] for m in values])) for k in values[0]}
                for lam, values in balances.items()
            },
            "seconds": time.perf_counter() - started,
        }
        put(path, result)
        scores.append(result)
        save_json(
            root / "live_status.json",
            {
                "status": "CROSS_VALIDATING_DECISION_UTILITY",
                "completed": len(scores),
                "expected": 17,
            },
        )
        print(
            {"model": config["name"], "selected_B": metrics["B"], "direct_B": metrics["direct_B"]},
            flush=True,
        )
    full = [s for s in scores if s["config"].get("mode") in ("rich", "no_gradient")]
    baseline_pool = [s for s in scores if s not in full]
    winner = min(full, key=lambda s: (-s["utility"]["B"], s["config"]["name"]))
    baseline = min(baseline_pool, key=lambda s: (-s["utility"]["B"], s["config"]["name"]))
    # The same selected effect model supplies an explicitly different protection policy.
    lam = min(winner["balanced"], key=lambda k: (-winner["balanced"][k]["B"], float(k)))
    selected_models = {}
    final_seconds = {}
    for label, selection in (("learned", winner), ("baseline", baseline)):
        started = time.perf_counter()
        if "kind" in selection["config"]:
            selected_models[label] = fit(selection["config"], x, y, names, rows, root / label)
        final_seconds[label] = time.perf_counter() - started
    cal_rows = load_rows(catalog, "calibration")
    _, cx, cy = arrays(cal_rows, names)
    model = selected_models["learned"]
    mean, _ = model.predict(cx)
    radii, counts = calibrated_intervals(cal_rows, cy, mean)
    support = [i for i, n in enumerate(names) if not n.startswith("d_")]
    center, scale = x[:, support].mean(0), x[:, support].std(0).clip(1e-6)
    distances = np.abs((cx[:, support] - center) / scale).max(1)
    limit = max(5.0, float(np.quantile(distances[[not r["noop"] for r in cal_rows]], 0.95)))
    return put(
        root / "summary.json",
        clean(
            {
                "winner": winner,
                "baseline": baseline,
                "scores": scores,
                "balanced_lambda": float(lam),
                "calibration_radius": radii,
                "calibration_cells": counts,
                "calibration_programs": 24,
                "calibration_selection_used": False,
                "support_indices": support,
                "support_center": center,
                "support_scale": scale,
                "ood_limit": limit,
                "train_rows_with_noop": len(rows),
                "training_contexts": sum(not r["noop"] for r in rows),
                "final_fit_seconds": final_seconds,
                "reserved_outcomes_used": False,
            }
        ),
    )


def predict_all(rows, summary, names):
    _, x, _ = arrays(rows, names)
    outputs = {}
    for label, config in (
        ("learned", summary["winner"]["config"]),
        ("baseline", summary["baseline"]["config"]),
    ):
        if "kind" in config:
            mean, score = load_predictor(ART / "learning" / label / "model.json").predict(x)
        elif config["name"] == "v1_frozen":
            mean, score = frozen_v1(x, names)
        else:
            mean, score = np.zeros((len(rows), 6)), np.zeros(len(rows))
        score = baseline_scores(config["name"], rows, mean, score)
        for i, r in enumerate(rows):
            if r["noop"]:
                mean[i] = 0.0
                if config.get("kind") not in ("linear", "mlp"):
                    score[i] = 0.0
        outputs[label] = {"mean": mean, "score": score, "noop_only": config["name"] == "noop"}
    mean, score = frozen_v1(x, names)
    for i, r in enumerate(rows):
        if r["noop"]:
            mean[i] = 0.0
            score[i] = 0.0
    outputs["v1_frozen"] = {"mean": mean, "score": score, "noop_only": False}
    for label in ("uniform", "small", "large", "noop"):
        outputs[label] = {
            "mean": np.zeros((len(rows), 6)),
            "score": baseline_scores(label, rows, mean, score),
            "noop_only": label == "noop",
        }
    return outputs, x
