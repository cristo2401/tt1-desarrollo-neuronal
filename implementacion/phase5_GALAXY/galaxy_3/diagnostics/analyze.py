"""Supplemental descriptive diagnostics, never used to choose the primary model."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256
from scipy.stats import spearmanr

from galaxy3.common import ART, TARGETS, assert_freeze, initialize, parent_key, put, query_key
from galaxy3.dataset import arrays, assemble
from galaxy3.learning import clean, grouped_mae
from galaxy3.models import Predictor
from galaxy3.selection import interval
from galaxy3.trials import labels

HERE = Path(__file__).resolve().parent


def seal():
    path = ART / "diagnostics/freeze.json"
    inputs = [HERE / "analyze.py", HERE / "PROTOCOL.md", ART / "implementation_freeze.json"]
    payload = {"files": {str(p): file_sha256(p) for p in inputs}, "changes_primary": False}
    if not path.exists() and (ART / "reserved/predictions.json").exists():
        raise ValueError("supplemental preregistration must precede the reservation")
    put(path, payload)
    assert_freeze("implementation")


def development():
    rows = assemble(load_json(ART / "catalog.json"))
    names, x, y = arrays(rows)
    split = load_json(ART / "learning/partitions.json")
    specifications = {}
    keep = [i for i, n in enumerate(names) if not n.startswith("f_")]
    specifications["additive_program_context"] = ([names[i] for i in keep], x[:, keep])
    extras, values = [], []
    for key in ("mechanism", "method", "category", "selection"):
        categories = sorted({str(r["query"].get(key, "missing")) for r in rows})
        for category in categories:
            extras.append("c_privileged_" + key + "_" + category)
            values.append([float(str(r["query"].get(key, "missing")) == category) for r in rows])
    specifications["privileged_task_and_provenance"] = (
        names + extras,
        np.column_stack([x, np.asarray(values).T]),
    )
    results = {}
    for name, (columns, features) in specifications.items():
        pred = np.full_like(y, np.nan)
        for fold in split["folds"]:
            fit, val = fold["fit"], fold["validation"]
            counts = Counter(rows[i]["seed_group"] for i in fit)
            weights = np.array([1 / counts[rows[i]["seed_group"]] for i in fit])
            weights *= len(weights) / weights.sum()
            model = Predictor("ridge", "full", 10).fit(features[fit], y[fit], columns, weights)
            pred[val] = model.predict(features[val])
        ix = split["train"]
        results[name] = {
            "grouped_MAE": [
                grouped_mae(y[ix, k], pred[ix, k], [rows[i]["seed_group"] for i in ix])
                for k in range(6)
            ],
            "used_to_select_primary": False,
        }
    return put(ART / "diagnostics/development.json", clean(results))


def qualified(record, k):
    return not (
        (k in (1, 2) and not record["mastered_anchor"])
        or (k == 3 and not record["informative_lesion"])
    )


def grouped_interval(rows, field):
    grouped = defaultdict(lambda: defaultdict(list))
    for q, value in rows:
        grouped[q["mechanism"]][q["replica"]].append(value[field])
    if len(grouped) != 12 or any(len(v) != 4 for v in grouped.values()):
        return {"interval95": None, "reason": "INSUFFICIENT_TASK_SEED_SUPPORT"}
    return interval({m: [float(np.mean(v[s])) for s in range(4)] for m, v in grouped.items()})


def reserved():
    assert_freeze("reserved")
    predictions = load_json(ART / "reserved/predictions.json")["rows"]
    decisions = load_json(ART / "reserved/choices.json")["choices"]
    records = {
        query_key(p["query"]): load_json(
            ART / "reserved/contexts" / query_key(p["query"]) / "result.json"
        )
        for p in predictions
    }
    groups = defaultdict(list)
    for p in predictions:
        groups[parent_key(p["query"])].append(p)
    metrics = {}
    for k, target in enumerate(TARGETS):
        rows = []
        for p in predictions:
            r = records[query_key(p["query"])]
            actual, estimate = labels(r)[k], p["mean"]["learned"][k]
            if actual is None or estimate is None or not qualified(r, k):
                continue
            radius = p["interval_radius"][k]
            rows.append(
                (
                    p["query"],
                    {
                        "error": abs(actual - estimate),
                        "sign_error": float(np.sign(actual) != np.sign(estimate)),
                        "covered": float(abs(actual - estimate) <= radius)
                        if radius is not None
                        else None,
                    },
                )
            )
        metrics[target] = {
            "n": len(rows),
            "MAE": grouped_interval(rows, "error"),
            "sign_error": grouped_interval(rows, "sign_error"),
        }
        covered = [(q, v) for q, v in rows if v["covered"] is not None]
        metrics[target]["coverage"] = grouped_interval(covered, "covered")
    ranking = []
    for rows in groups.values():
        pairs = [(p["mean"]["learned"][0], labels(records[query_key(p["query"])])[0]) for p in rows]
        pairs = [p for p in pairs if p[1] is not None]
        if len(pairs) > 2 and len({p[0] for p in pairs}) > 1 and len({p[1] for p in pairs}) > 1:
            ranking.append(float(spearmanr(*zip(*pairs)).statistic))
    first, selected = defaultdict(list), defaultdict(dict)
    for d in decisions:
        ref = records[query_key(groups[d["group"]][0]["query"])]["arms"]["NOOP"]
        key = d["first_ranked"]
        c = records[key]["arms"].get("CANDIDATE", ref) if key else ref
        first[d["policy"]].append(c["outer"]["B"] - ref["outer"]["B"])
        key = d["chosen"]
        c = records[key]["arms"]["CANDIDATE"] if key else ref
        selected[d["group"]][d["policy"]] = c["outer"]["B"] - ref["outer"]["B"]
    by_layout = defaultdict(list)
    for g, policies in selected.items():
        layout = groups[g][0]["query"]["genome"]["layout"]
        by_layout[layout].append(policies["learned"] - policies["baseline"])
    by_program = defaultdict(list)
    for p in predictions:
        value = labels(records[query_key(p["query"])])[0]
        if value is not None:
            by_program[p["query"]["program_sha256"]].append(value)
    risks, opportunities, missed = [], 0, 0
    for threshold in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        subset = []
        for p in predictions:
            r = records[query_key(p["query"])]
            actual = labels(r)[1]
            probability = p["predicted_damage_probability"]
            if (
                actual is not None
                and r["mastered_anchor"]
                and probability is not None
                and probability <= threshold
            ):
                subset.append(
                    (
                        p["query"],
                        {
                            "harm": float(actual < -0.01),
                            "calibration_gap": float(actual < -0.01) - probability,
                        },
                    )
                )
        risks.append(
            {
                "probability_threshold": threshold,
                "candidate_coverage": len(subset) / len(predictions),
                "risk": grouped_interval(subset, "harm"),
                "calibration_gap": grouped_interval(subset, "calibration_gap"),
            }
        )
    for p in predictions:
        effect = labels(records[query_key(p["query"])])
        if effect[0] is not None and effect[0] > 0 and effect[1] >= -0.01:
            opportunities += 1
            missed += not p["conservative_eligible"]
    return put(
        ART / "diagnostics/reserved.json",
        clean(
            {
                "prediction": metrics,
                "within_context_spearman_mean": float(np.mean(ranking)) if ranking else None,
                "ranking_contexts": len(ranking),
                "first_recommendation_B": {k: float(np.mean(v)) for k, v in first.items()},
                "primary_by_layout": {k: float(np.mean(v)) for k, v in by_layout.items()},
                "candidate_B_by_program": {k: float(np.mean(v)) for k, v in by_program.items()},
                "candidate_risk_coverage_not_selected_policy": risks,
                "acceptable_candidate_opportunities": opportunities,
                "conservative_rejected_opportunities": missed,
                "rescues_primary": False,
            }
        ),
    )


def costs():
    totals = {}
    for cohort in ("development", "noise", "reserved", "ambiguity"):
        training = []
        for p in (ART / cohort).glob("**/result.json"):
            r = load_json(p)
            if p.parent.parent.name == "parents":
                training.append(r["training"])
            elif p.parent.parent.name == "references":
                training += [r[k] for k in ("acquisition", "return_A", "repair_A")]
            elif (
                p.parent.name in ("CANDIDATE", "PARAMETER_STATIC", "MAC_STATIC")
                and r["status"] == "COMPLETE"
            ):
                training += [r["metrics"][k] for k in ("acquisition", "return_A", "repair_A")]
        features = [load_json(p)["seconds"] for p in (ART / cohort / "features").glob("*.json")]
        totals[cohort] = {
            "unique_completed_training_trajectories": len(training),
            "summed_worker_training_seconds": sum(t["seconds_this_invocation"] for t in training),
            "summed_probe_seconds": sum(features),
            "updates": sum(t["updates"] for t in training),
            "parallel_seconds_not_wall_time": True,
        }
    return put(ART / "diagnostics/costs.json", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("development", "reserved", "costs"))
    args = parser.parse_args()
    initialize()
    seal()
    print({"development": development, "reserved": reserved, "costs": costs}[args.stage]())
