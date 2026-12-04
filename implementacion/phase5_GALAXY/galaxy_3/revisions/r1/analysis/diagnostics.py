"""Read-only diagnostics after locked decisions; not a model-selection stage."""

from collections import Counter, defaultdict

import numpy as np
from galaxy3r1.common import ART, assert_freeze, parent_key, put, settings
from galaxy3r1.evaluation import interval
from galaxy3r1.trials import labels
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.common import TARGETS
from galaxy3.learning import clean


def protection_uncertainty(selected):
    mechanisms = sorted({r["query"]["mechanism"] for r in selected})
    assert len(mechanisms) == 12
    accepted = np.zeros((12, 4))
    harmed = np.zeros((12, 4))
    for r in selected:
        if not r["noop"] and r["labels"][1] is not None:
            m, s = mechanisms.index(r["query"]["mechanism"]), r["query"]["replica"]
            accepted[m, s] += 1
            harmed[m, s] += r["labels"][1] < -0.01
    if not accepted.sum():
        return {"accepted": 0, "harm_rate": None, "interval95": None, "cells": 0}
    rng = np.random.default_rng(settings()["bootstrap_seed"])
    n = settings()["bootstrap_replicates"]
    m, s = rng.integers(12, size=(n, 12)), rng.integers(4, size=(n, 12, 4))
    a, h = accepted[m[:, :, None], s].sum((1, 2)), harmed[m[:, :, None], s].sum((1, 2))
    rates = h[a > 0] / a[a > 0]
    return {
        "accepted": int(accepted.sum()),
        "harmed": int(harmed.sum()),
        "harm_rate": float(harmed.sum() / accepted.sum()),
        "interval95": np.quantile(rates, [0.025, 0.975]).tolist(),
        "cells": int((accepted > 0).sum()),
        "resampling": "mechanism_then_data_seed_both_receivers_together",
        "undefined_bootstrap_draws": int((a == 0).sum()),
    }


def describe(rows):
    return {
        target: {
            "mean": float(np.mean(values)) if values else None,
            "n": len(values),
        }
        for k, target in enumerate(TARGETS)
        for values in [[r["labels"][k] for r in rows if r["labels"][k] is not None]]
    }


def main():
    assert_freeze("reserved")
    prediction_path = ART / "reserved/predictions.json"
    predictions = load_json(prediction_path)
    choices_file = load_json(ART / "reserved/choices.json")
    assert choices_file["prediction_sha256"] == file_sha256(prediction_path)
    rows = predictions["rows"]
    records, failures = {}, Counter()
    for r in rows:
        if r["noop"]:
            r["labels"] = [0.0] * 6
            continue
        path = ART / "reserved/contexts" / r["key"] / "result.json"
        record = load_json(path)
        records[r["key"]] = record
        r["labels"] = labels(record)
        if not record["mastered_anchor"]:
            r["labels"][1:3] = [None, None]
        if not record["informative_lesion"]:
            r["labels"][3] = None
        failures.update(record["failures"].keys())
        if "CANDIDATE" in record["arms"]:
            failures.update(record["arms"]["CANDIDATE"].get("auxiliary_failures", {}).keys())
        assert prediction_path.stat().st_mtime_ns < path.stat().st_mtime_ns
        assert predictions["feature_hashes"][r["key"]] == file_sha256(
            ART / "reserved/features" / (r["key"] + ".json")
        )
    policies, selected_by_name = {}, {}
    for name, decisions in choices_file["choices"].items():
        selected = [rows[d["chosen"]] for d in decisions]
        selected_by_name[name] = {d["group"]: rows[d["chosen"]] for d in decisions}
        harms = protection_uncertainty(selected)
        all_effects = describe(selected)
        policies[name] = {
            "effects": all_effects,
            "harm": harms,
            "protection_point_gate": harms["cells"] >= 20
            and all_effects["B_delta"]["mean"] > 0
            and harms["harm_rate"] <= 0.10,
            "accepted_families": len({r["query"]["family"] for r in selected if not r["noop"]}),
            "by_layout": {
                layout: describe([r for r in selected if r["query"]["genome"]["layout"] == layout])
                for layout in ("SET", "SEQUENCE", "GRID")
            },
            "episodic": describe(
                [r for r in selected if r["query"]["mechanism"].endswith("EPISODIC")]
            ),
            "accepted_trainable": sum(r["query"]["trainable"] for r in selected if not r["noop"]),
            "accepted_stateful": sum(r["query"]["stateful"] for r in selected if not r["noop"]),
        }
        absolute = defaultdict(list)
        for r in selected:
            q = r["query"]
            parent = load_json(ART / "reserved/parents" / parent_key(q) / "result.json")
            arm = (
                load_json(ART / "reserved/references" / parent_key(q) / "result.json")
                if r["noop"]
                else records[r["key"]]["arms"]["CANDIDATE"]
            )
            absolute["A_before_B"].append(parent["anchor_eval_before"])
            absolute["A_after_B"].append(arm["outer"]["A"])
            absolute["B_after_B"].append(arm["outer"]["B"])
            if arm["return_A"] is not None:
                absolute["A_after_return"].append(arm["return_A"]["endpoint"])
            if arm["repair_A"] is not None:
                absolute["A_after_repair"].append(arm["repair_A"]["endpoint"])
        policies[name]["absolute_accuracy"] = {k: float(np.mean(v)) for k, v in absolute.items()}
    contrasts = {}
    for first, second in (
        ("learned", "v1_frozen"),
        ("learned", "baseline"),
        ("baseline", "v1_frozen"),
        ("baseline", "uniform"),
        ("balanced", "learned"),
        ("balanced", "noop"),
    ):
        for head in (0, 1):
            cells = defaultdict(lambda: defaultdict(list))
            for group, r in selected_by_name[first].items():
                other = selected_by_name[second][group]
                a, b = r["labels"][head], other["labels"][head]
                if a is not None and b is not None:
                    q = r["query"]
                    cells[q["mechanism"]][q["replica"]].append(a - b)
            if len(cells) == 12 and all(len(c) == 4 for c in cells.values()):
                contrasts[f"{first}_vs_{second}_{TARGETS[head]}"] = interval(
                    {m: [float(np.mean(c[s])) for s in range(4)] for m, c in cells.items()}
                )
    opportunities = [
        r
        for r in rows
        if not r["noop"]
        and r["labels"][0] is not None
        and r["labels"][1] is not None
        and r["labels"][0] > 0.005
        and r["labels"][1] >= -0.01
    ]
    pools = defaultdict(list)
    for r in rows:
        pools[r["group"]].append(r)
    oracle = {
        "acquisition": float(
            np.mean(
                [
                    max(r["labels"][0] for r in pool if r["labels"][0] is not None)
                    for pool in pools.values()
                ]
            )
        ),
        "retention_constrained": float(
            np.mean(
                [
                    max(
                        r["labels"][0]
                        for r in pool
                        if r["labels"][0] is not None
                        and r["labels"][1] is not None
                        and r["labels"][1] >= -0.01
                    )
                    for pool in pools.values()
                ]
            )
        ),
        "uses_final_outcomes_not_a_deployable_policy": True,
    }
    timings = {}
    for cohort in ("reused", "development", "calibration", "reserved"):
        fs = [load_json(p) for p in (ART / cohort / "features").glob("*.json")]
        timings[cohort] = {
            "probes": len(fs),
            "summed_probe_seconds": sum(f["seconds"] for f in fs),
            "numerical_probe_rejections": sum(bool(f["shadow_failure"]) for f in fs),
        }
    operational = {}
    for name, decisions in choices_file["choices"].items():
        seconds = 0.0
        updates = 0
        for d in decisions:
            for i in d["revealed"]:
                arm = records[rows[i]["key"]]["arms"].get("CANDIDATE")
                if arm:
                    seconds += arm["acquisition"]["seconds_this_invocation"]
                    updates += arm["acquisition"]["updates"]
        operational[name] = {
            "summed_successful_candidate_acquisition_seconds": seconds,
            "successful_candidate_updates": updates,
            "not_end_to_end_wall_time": True,
        }
    training_costs = {}
    for cohort in ("development", "calibration", "reserved"):
        trajectories = [
            load_json(p)["training"] for p in (ART / cohort / "parents").glob("*/result.json")
        ]
        arms = [load_json(p) for p in (ART / cohort / "references").glob("*/result.json")]
        for path in (ART / cohort / "contexts").glob("*/*/result.json"):
            saved = load_json(path)
            if saved["status"] == "COMPLETE":
                arms.append(saved["metrics"])
        trajectories += [
            a[k] for a in arms for k in ("acquisition", "return_A", "repair_A") if a[k] is not None
        ]
        training_costs[cohort] = {
            "unique_complete_trajectories": len(trajectories),
            "updates": sum(t["updates"] for t in trajectories),
            "summed_training_seconds_not_wall_time": sum(
                t["seconds_this_invocation"] for t in trajectories
            ),
        }
    result = {
        "diagnostic_not_used_for_selection": True,
        "policies": policies,
        "contrasts": contrasts,
        "acceptable_candidate_contexts": len(opportunities),
        "acceptable_decision_contexts": len({r["group"] for r in opportunities}),
        "oracle_diagnostic": oracle,
        "failures": dict(failures),
        "feature_costs": timings,
        "training_costs": training_costs,
        "operational_candidate_costs": operational,
        "all_reserved_prediction_hashes_verified": True,
        "all_predictions_precede_context_outcomes": True,
        "frozen_sources_and_learning_inputs_verified": True,
    }
    put(ART / "diagnostics/review.json", clean(result))
    print(clean(result))


if __name__ == "__main__":
    main()
