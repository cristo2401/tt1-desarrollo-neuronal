"""Post-test diagnostics; never changes a policy, model or main criterion."""

from collections import Counter, defaultdict

import numpy as np
from galaxy3r1.common import ART, assert_freeze, put
from galaxy3r1.trials import labels
from neurodev_galaxy2.durability import load_json


def main():
    assert_freeze("reserved")
    p = load_json(ART / "reserved/predictions.json")
    decisions = load_json(ART / "reserved/choices.json")["choices"]
    rows = p["rows"]
    inside, outside, records = {}, {}, {}
    for i, r in enumerate(rows):
        if r["noop"]:
            inside[i] = outside[i] = [0.0, 0.0]
            continue
        c = load_json(ART / "reserved/contexts" / r["key"] / "result.json")
        records[i] = c
        if "CANDIDATE" not in c["arms"]:
            continue
        a, b = c["arms"]["CANDIDATE"], c["arms"]["NOOP"]
        inside[i] = [a["inner"][k] - b["inner"][k] for k in ("B", "A")]
        outside[i] = labels(c)[:2]
    inner_safe = {i for i, v in inside.items() if v[0] > 0.005 and v[1] >= -0.01}
    outer_safe = {i for i, v in outside.items() if v[0] > 0.005 and v[1] >= -0.01}
    exposed = {i for d in decisions["balanced"] for i in d["revealed"]}
    rules = Counter()
    for i in exposed:
        v = inside.get(i)
        if v is None:
            rules["failed_acquisition"] += 1
        else:
            rules["B_not_above_0.5pp"] += v[0] <= 0.005
            rules["A_below_minus_1pp"] += v[1] < -0.01
            rules["both_conditions_pass"] += v[0] > 0.005 and v[1] >= -0.01
    selected = defaultdict(list)
    for d in decisions["learned"]:
        i = d["chosen"]
        if not rows[i]["noop"]:
            selected[rows[i]["query"]["program_sha256"]].append(i)
    roster = []
    for sha, indices in selected.items():
        q = rows[indices[0]]["query"]
        roster.append(
            {
                "sha256": sha,
                "genome": q["genome"],
                "selected": len(indices),
                "mean_B": float(np.mean([outside[i][0] for i in indices])),
                "mean_A": float(np.mean([outside[i][1] for i in indices])),
            }
        )
    pools = defaultdict(list)
    for i, r in enumerate(rows):
        pools[r["group"]].append(i)
    unlimited = []
    for indices in pools.values():
        available = [i for i in indices if i in inner_safe]
        chosen = (
            max(available, key=lambda i: inside[i][0])
            if available
            else next(i for i in indices if rows[i]["noop"])
        )
        unlimited.append(outside[chosen])
    family_summaries = {}
    for cohort in ("development", "calibration", "reserved"):
        effects = defaultdict(list)
        for path in (ART / cohort / "contexts").glob("*/result.json"):
            r = load_json(path)
            if "CANDIDATE" in r["arms"]:
                effects[r["query"]["genome"]["layout"]].append(labels(r)[:2])
        family_summaries[cohort] = {k: np.mean(v, axis=0).tolist() for k, v in effects.items()}
    result = {
        "post_test_diagnostic_not_a_new_policy": True,
        "inner_acceptable_candidates": len(inner_safe),
        "outer_acceptable_candidates": len(outer_safe),
        "acceptable_on_both_panels": len(inner_safe & outer_safe),
        "balanced_exposed_candidates": len(exposed),
        "balanced_exposed_outer_acceptable": len(exposed & outer_safe),
        "balanced_exposed_inner_acceptable": len(exposed & inner_safe),
        "rejection_reasons_can_overlap": dict(rules),
        "unlimited_inner_filter_diagnostic": {
            "B": float(np.mean(unlimited, axis=0)[0]),
            "A": float(np.mean(unlimited, axis=0)[1]),
            "uses_eight_trials_not_comparable_to_primary": True,
        },
        "selected_programs": roster,
        "all_candidate_effects_B_A_by_layout": family_summaries,
    }
    put(ART / "diagnostics/failure_analysis.json", result)
    print(result)


if __name__ == "__main__":
    main()
