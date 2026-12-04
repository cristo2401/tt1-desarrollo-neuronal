from __future__ import annotations

import numpy as np
from galaxy35.analysis import choose, uniform
from galaxy35r1.analysis import size_order
from galaxy35r2.analysis import interval, weighted_mean
from neurodev_galaxy2.durability import load_json
from .common import ART, PRIOR, NAMES, SEEDS, put
from .data import load_base


def predictions(name):
    values = np.full((3, 6912, 2), np.nan)
    altered = np.full_like(values, np.nan)
    for fold in range(3):
        for si, seed in enumerate(SEEDS):
            prior = name.startswith("C")
            path = (PRIOR / "learning" if prior else ART / "fits") / f"{name}_fold{fold}_seed{seed}/result.json"
            row = load_json(path)
            if row["status"] != "COMPLETE":
                raise ValueError("incomplete fit")
            ix = row["indices"] if prior else row["source_indices"]
            values[si, ix] = row["predictions_pp"]
            if not prior and row["permuted_predictions_pp"] is not None:
                altered[si, ix] = row["permuted_predictions_pp"]
    return values.mean(0).reshape(1728, 4, 2), altered.mean(0).reshape(1728, 4, 2)


def compare(a, b, pools, role="B"):
    delta = [x[role] - y[role] for x, y in zip(a, b, strict=True)]
    result = interval(delta, pools)
    result["fold_means"] = {str(f): weighted_mean([v for v, p in zip(delta, pools) if p["query"]["fold"] == f],
                                                  [p for p in pools if p["query"]["fold"] == f]) for f in range(3)}
    result["layout_means"] = {l: weighted_mean([v for v, p in zip(delta, pools) if p["query"]["layout"] == l],
                                               [p for p in pools if p["query"]["layout"] == l]) for l in sorted({p["query"]["layout"] for p in pools})}
    return result


def passes(value):
    return value["mean"] >= .005 and value["ci95"][0] > 0 and all(v > 0 for v in value["fold_means"].values())


def analyze():
    _, all_pools = load_base()
    baselines = {name: predictions(name)[0] for name in ("C1", "C4", "C10")}
    reports, choices_by_name = {}, {}
    for name in NAMES:
        pred, altered = predictions(name)
        indices = [i for i, p in enumerate(all_pools) if not name.startswith("G_") or p["query"]["layout"] == "GRID"]
        pools = [all_pools[i] for i in indices]
        scores = pred[indices]
        if not np.isfinite(scores).all():
            raise ValueError("missing OOF predictions")
        orders = [sorted(range(4), key=lambda j: (-s[j, 0], j)) for s in scores]
        # Persist predecision ordering separately from post-adaptation replay outcomes.
        put(ART / f"{name}_OOF_rankings.json", {"records": [{"query": p["query"], "order": o, "prediction_pp": s.tolist()} for p, o, s in zip(pools, orders, scores)],
                                               "heldout_labels_used_for_ranking": False})
        choices = [choose(p, order) for p, order in zip(pools, orders)]
        choices_by_name[name] = choices
        refs = {"SIZE": [choose(p, size_order(p)) for p in pools],
                "UNIFORM": [uniform(p) for p in pools],
                "P": [{r: p["P"]["outer"][r]["accuracy"] for r in ("B", "A")} for p in pools]}
        for old, values in baselines.items():
            refs[old] = [choose(p, sorted(range(4), key=lambda j: (-values[i, j, 0], j))) for i, p in zip(indices, pools)]
        report = {"pools": len(pools), "independent_blocks": len({p["query"]["block"] for p in pools}),
                  "B": weighted_mean([c["B"] for c in choices], pools),
                  "comparisons_B": {key: compare(choices, values, pools) for key, values in refs.items()},
                  "additional_A_vs_P": compare(choices, refs["P"], pools, "A"),
                  "acceptance_fraction": weighted_mean([c["choice"] is not None for c in choices], pools)}
        report["candidate_for_new_confirmatory_plan"] = passes(report["comparisons_B"]["C10"])
        for label in ("PARAMETER_STATIC", "MAC_STATIC"):
            comparisons, covered = [], []
            for p, order, choice in zip(pools, orders, choices):
                statics = [p["candidates"][j]["static"][label] for j in order[:2]]
                if any(x is None for x in statics):
                    continue
                best = p["P"]
                for item in statics:
                    if item["inner"]["accuracy"] > best["inner"]["accuracy"]:
                        best = item
                comparisons.append(choice["B"] - best["outer"]["B"]["accuracy"])
                covered.append(p)
            report[label] = {"coverage": len(covered), "difference": interval(comparisons, covered)}
        if name in ("G_MLP", "G_CNN"):
            different = [choose(p, sorted(range(4), key=lambda j: (-altered[i, j, 0], j))) for i, p in zip(indices, pools)]
            report["natural_vs_permuted_maps"] = compare(choices, different, pools)
            report["map_intervention_can_change_distribution"] = True
        reports[name] = report
    grid = [p for p in all_pools if p["query"]["layout"] == "GRID"]
    reports["G_MLP"]["new_information_vs_G_BASE"] = compare(choices_by_name["G_MLP"], choices_by_name["G_BASE"], grid)
    reports["G_CNN"]["architecture_vs_G_MLP"] = compare(choices_by_name["G_CNN"], choices_by_name["G_MLP"], grid)
    reports["G_CNN"]["cnn_specific_gate"] = passes(reports["G_CNN"]["architecture_vs_G_MLP"])
    candidate = [k for k, v in reports.items() if v["candidate_for_new_confirmatory_plan"]]
    result = {"status": "COMPLETE_EXPLORATORY", "models": reports, "new_fits": 45,
              "confirmatory": False, "reserve_opened": False, "automatic_promotion": False,
              "candidates_for_new_confirmatory_plan": candidate}
    return put(ART / "analysis.json", result)
