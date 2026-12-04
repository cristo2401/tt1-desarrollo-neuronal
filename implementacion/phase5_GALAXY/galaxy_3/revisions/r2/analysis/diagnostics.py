"""Post-hoc descriptive diagnostics; never feed these back to frozen training/selection."""

from collections import defaultdict

import numpy as np
from galaxy3r2.common import ART, put, verify
from galaxy3r2.learning import groups
from neurodev_galaxy2.durability import load_json

from galaxy3.learning import clean


def mean(values):
    return float(np.mean(values)) if len(values) else None


def correlation(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and min(np.std(x), np.std(y)) > 0 else None


def main():
    verify()
    rows = load_json(ART / "learning/rows.json")["rows"]
    result = {
        "status": "POSTHOC_DESCRIPTIVE_NOT_PREREGISTERED",
        "used_for_model_selection_or_training": False,
        "prediction": {},
        "opportunity": {},
        "by_mechanism": {},
    }
    models = load_json(ART / "learning/summary.json")["models"]
    for name in models:
        path = ART / "learning" / name / "result.json"
        output = load_json(path)
        if "OOF_mean" not in output:
            continue
        effects, scores = np.asarray(output["OOF_mean"]), np.asarray(output["OOF_scores"])
        result["prediction"][name] = {}
        for regime in ("scratch", "transfer"):
            indices = [
                i for i, r in enumerate(rows) if not r["noop"] and r["query"]["regime"] == regime
            ]
            index_set = set(indices)
            metrics = {}
            for head, target in enumerate(("B", "A", "noise_B")):
                valid = [i for i in indices if rows[i]["labels"][head] is not None]
                y = np.asarray([rows[i]["labels"][head] for i in valid])
                p = effects[valid, head]
                metrics[target] = {
                    "n": len(y),
                    "MAE": mean(np.abs(p - y)),
                    "zero_predictor_MAE": mean(np.abs(y)),
                    "correlation": correlation(p, y),
                }
            signs = []
            for group in groups(rows).values():
                selected = [i for i in group if i in index_set and rows[i]["labels"][0] is not None]
                for a, i in enumerate(selected):
                    for j in selected[a + 1 :]:
                        d = rows[i]["labels"][0] - rows[j]["labels"][0]
                        if abs(d) > 0.005:
                            signs.append(
                                0.5
                                if scores[i] == scores[j]
                                else float((scores[i] - scores[j]) * d > 0)
                            )
            metrics["within_pool_pair_accuracy_above_half_pp"] = {
                "n": len(signs),
                "accuracy": mean(signs),
            }
            result["prediction"][name][regime] = metrics
    for regime in ("scratch", "transfer"):
        chosen_rows = [r for r in rows if r["query"]["regime"] == regime]
        valid = [r for r in chosen_rows if not r["noop"] and r["labels"][0] is not None]
        oracle, full_inner = [], []
        for indices in groups(chosen_rows).values():
            candidates = [
                chosen_rows[i] for i in indices if chosen_rows[i]["labels"][0] is not None
            ]
            oracle.append(max(r["labels"][0] for r in candidates))
            inner = max(candidates, key=lambda r: (r["innerB"], r["noop"]))
            full_inner.append(inner["labels"][0])
        result["opportunity"][regime] = {
            "valid_candidates": len(valid),
            "better_than_noop_over_half_pp": sum(r["labels"][0] > 0.005 for r in valid),
            "worse_than_noop_over_half_pp": sum(r["labels"][0] < -0.005 for r in valid),
            "oracle_outer_B_upper_bound_not_usable_policy": mean(oracle),
            "full_four_internal_trials_B_not_equal_budget": mean(full_inner),
        }
        by_task = defaultdict(list)
        for r in valid:
            by_task[r["query"]["mechanism"]].append(r["labels"][0])
        result["by_mechanism"][regime] = {
            task: {"n": len(values), "delta_NOOP": mean(values)}
            for task, values in sorted(by_task.items())
        }
    timings, counts, updates, curves = {}, {}, {}, {}
    for kind in ("parents", "controls", "contexts"):
        seconds, examples, auc, endpoints = [], [], [], []
        paths = list((ART / kind).glob("*/result.json"))
        counts[kind] = len(paths)
        for path in paths:
            r = load_json(path)
            r = r.get("candidate", r)
            training = None if r is None else r.get("training")
            if training:
                seconds.append(training["seconds_this_invocation"])
                examples.append(training["updates"])
                auc.append(training["auc"])
                endpoints.append(training["endpoint"])
        timings[kind] = sum(seconds)
        updates[kind] = sum(examples)
        curves[kind] = {
            "n": len(auc),
            "mean_internal_AUC": mean(auc),
            "mean_internal_endpoint": mean(endpoints),
        }
    timings["features"] = sum(load_json(p)["seconds"] for p in (ART / "features").glob("*.json"))
    result.update(
        {
            "counts": counts,
            "accumulated_worker_seconds_not_wall_time": timings,
            "optimizer_updates": updates,
            "learning_curves_internal_descriptive": curves,
            "limitations": [
                "Post-hoc, descriptive, correlated contexts; no additional hypothesis test.",
                "Oracle uses final outcomes and cannot be deployed; four trials exceed the policy budget of two.",
                "OOF correlations and point errors do not establish calibrated uncertainty or safe deployment.",
                "Timings are worker durations, not exact FLOPs; controls are trained once when identical.",
            ],
        }
    )
    print(put(ART / "posthoc_diagnostics.json", clean(result)))


if __name__ == "__main__":
    main()
