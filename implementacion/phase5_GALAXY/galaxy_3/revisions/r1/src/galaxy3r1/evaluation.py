from collections import defaultdict

import numpy as np
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from scipy.stats import spearmanr

from galaxy3.learning import clean

from .common import ART, put, query_key, settings
from .data import groups, load_rows
from .learning import predict_all
from .policy import decide, utility
from .trials import labels


def interval(cells):
    x = np.asarray([v for _, v in sorted(cells.items())])
    assert x.shape == (12, 4)
    rng = np.random.default_rng(settings()["bootstrap_seed"])
    n = settings()["bootstrap_replicates"]
    m, s = rng.integers(12, size=(n, 12)), rng.integers(4, size=(n, 12, 4))
    sampled = x[m[:, :, None], s].mean((1, 2))
    return {
        "mean": float(x.mean()),
        "interval95": np.quantile(sampled, [0.025, 0.975]).tolist(),
        "independent_data_cells": 48,
        "conditional_on_fixed_catalog": True,
    }


def predictions(catalog):
    path = ART / "reserved/predictions.json"
    if path.exists():
        return load_json(path)
    if list((ART / "reserved/contexts").glob("*/result.json")):
        raise ValueError("reserved outcomes already exist without predictions")
    summary = load_json(ART / "learning/summary.json")
    names = load_json(ART / "learning/feature_contract.json")["names"]
    rows = load_rows(catalog, "reserved", with_results=False)
    outputs, x = predict_all(rows, summary, names)
    support = summary["support_indices"]
    distances = np.abs((x[:, support] - summary["support_center"]) / summary["support_scale"]).max(
        1
    )
    radius = summary["calibration_radius"]
    mean = outputs["learned"]["mean"]
    eligible = np.zeros(len(rows), dtype=bool)
    if radius[0] is not None and radius[1] is not None:
        eligible = (
            (mean[:, 0] - radius[0] > 0)
            & (mean[:, 1] - radius[1] >= -0.01)
            & (distances <= summary["ood_limit"])
        )
    packed = [
        {k: v for k, v in r.items() if k not in ("features", "labels", "inner")} for r in rows
    ]
    return put(
        path,
        clean(
            {
                "rows": packed,
                "outputs": outputs,
                "conservative_eligible": eligible,
                "ood_distances": distances,
                "balanced_lambda": summary["balanced_lambda"],
                "radius": radius,
                "feature_hashes": {
                    r["key"]: file_sha256(ART / "reserved/features" / (r["key"] + ".json"))
                    for r in rows
                    if not r["noop"]
                },
                "outer_used": False,
            }
        ),
    )


def commit():
    path = ART / "reserved/choices.json"
    if path.exists():
        return load_json(path)
    p = load_json(ART / "reserved/predictions.json")
    rows = p["rows"]
    for r in rows:
        r["inner"] = {"B": 0.0, "A": 0.0} if r["noop"] else None
        if r["noop"]:
            continue
        inner = load_json(
            ART / "reserved/contexts" / query_key(r["query"]) / "selection_inner.json"
        )["arms"]
        if "CANDIDATE" in inner:
            r["inner"] = {k: inner["CANDIDATE"][k] - inner["NOOP"][k] for k in ("B", "A")}
    choices = {}
    for label, o in p["outputs"].items():
        choices[label] = decide(
            rows, np.asarray(o["mean"]), np.asarray(o["score"]), noop_only=o["noop_only"]
        )
    o = p["outputs"]["learned"]
    choices["balanced"] = decide(
        rows, np.asarray(o["mean"]), np.asarray(o["score"]), balanced=p["balanced_lambda"]
    )
    choices["conservative"] = decide(
        rows,
        np.asarray(o["mean"]),
        np.asarray(o["score"]),
        balanced=p["balanced_lambda"],
        eligible=p["conservative_eligible"],
    )
    assert all(len(d["revealed"]) <= 2 for v in choices.values() for d in v)
    return put(
        path,
        {
            "choices": choices,
            "outer_used": False,
            "prediction_sha256": file_sha256(ART / "reserved/predictions.json"),
        },
    )


def analyze():
    p = load_json(ART / "reserved/predictions.json")
    choices = load_json(ART / "reserved/choices.json")["choices"]
    rows = p["rows"]
    records = {}
    for r in rows:
        if r["noop"]:
            r["labels"] = [0.0] * 6
        else:
            record = load_json(ART / "reserved/contexts" / query_key(r["query"]) / "result.json")
            records[r["key"]] = record
            r["labels"] = labels(record)
            if not record["mastered_anchor"]:
                r["labels"][1:3] = [None, None]
            if not record["informative_lesion"]:
                r["labels"][3] = None
    summaries, values = {}, {}
    for name, decisions in choices.items():
        summaries[name] = utility(rows, decisions)
        accepted = [rows[d["chosen"]] for d in decisions if not rows[d["chosen"]]["noop"]]
        valid = [r for r in accepted if r["labels"][1] is not None]
        summaries[name].update(
            accepted_harm_rate=float(np.mean([r["labels"][1] < -0.01 for r in valid]))
            if valid
            else None,
            accepted_data_cells=len(
                {(r["query"]["mechanism"], r["query"]["replica"]) for r in valid}
            ),
        )
        values[name] = {d["group"]: rows[d["chosen"]]["labels"][0] for d in decisions}
    paired = {}
    for competitor in ("baseline", "uniform", "v1_frozen"):
        cells = defaultdict(lambda: defaultdict(list))
        for d in choices["learned"]:
            q = rows[d["chosen"]]["query"]
            cells[q["mechanism"]][q["replica"]].append(
                values["learned"][d["group"]] - values[competitor][d["group"]]
            )
        paired[competitor] = interval(
            {m: [float(np.mean(v[s])) for s in range(4)] for m, v in cells.items()}
        )
    means = np.asarray(p["outputs"]["learned"]["mean"], dtype=float)
    accuracy = []
    for k in range(6):
        available = [
            (i, r["labels"][k])
            for i, r in enumerate(rows)
            if not r["noop"] and r["labels"][k] is not None and np.isfinite(means[i, k])
        ]
        errors = [abs(v - means[i, k]) for i, v in available]
        radius = p["radius"][k]
        accuracy.append(
            {
                "n": len(errors),
                "MAE": float(np.mean(errors)) if errors else None,
                "coverage": float(np.mean([e <= radius for e in errors]))
                if errors and radius is not None
                else None,
                "radius": radius,
            }
        )
    correlations, regrets = [], []
    for group, indices in groups(rows).items():
        valid = [i for i in indices if not rows[i]["noop"] and rows[i]["labels"][0] is not None]
        a = [p["outputs"]["learned"]["score"][i] for i in valid]
        b = [rows[i]["labels"][0] for i in valid]
        if len(set(a)) > 1 and len(set(b)) > 1:
            correlations.append(float(spearmanr(a, b).statistic))
        regrets.append(max([0.0] + b) - values["learned"][group])
    controlled = defaultdict(list)
    for r in records.values():
        if "CANDIDATE" in r["arms"]:
            for control in ("NOOP", "PARAMETER_STATIC", "MAC_STATIC"):
                controlled[control].append(
                    r["arms"]["CANDIDATE"]["outer"]["B"] - r["arms"][control]["outer"]["B"]
                )
    result = {
        "status": "COMPLETE_REQUIRES_REVIEW",
        "contexts": len(records),
        "policies": summaries,
        "contrasts": paired,
        "prediction": accuracy,
        "mean_spearman": float(np.mean(correlations)) if correlations else None,
        "mean_regret": float(np.mean(regrets)),
        "candidate_vs_static_descriptive": {k: float(np.mean(v)) for k, v in controlled.items()},
        "robust_selection_passed": paired["baseline"]["mean"] >= 0.01
        and paired["baseline"]["interval95"][0] > 0
        and paired["uniform"]["interval95"][0] > 0,
        "numerical_rejections": sum(bool(r["failures"]) for r in records.values()),
        "automatic_deployment_allowed": False,
        "galaxy4_advance_allowed": False,
        "prior_results_unchanged": True,
    }
    return put(ART / "reserved/analysis.json", clean(result))
