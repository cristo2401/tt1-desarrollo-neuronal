"""Exact-count review of the preregistered bootstrap; preserves raw auditor output.

Post-result correctness check, not a changed scientific criterion or model fit.
All outer accuracies have denominator 1024. Sum integer successes before dividing
to avoid treating floating cancellation residue as evidence excluding zero.
"""

import numpy as np
from galaxy51.common import OUT, design, seed, put
from neurodev_galaxy2.durability import load_json


def exact_bootstrap(replicates):
    qs = design()
    deltas = {}
    for q in qs:
        rows = {
            p: load_json(OUT / "runs" / q["id"] / (p + ".json"))
            for p in ("LEARNED", "ISOLATE")
        }
        for r in rows.values():
            for t in ("A", "B", "C"):
                assert (r["final"][t]["accuracy"] * 1024).is_integer()
        deltas[q["id"]] = sum(
            round(rows["LEARNED"]["final"][t]["accuracy"] * 1024)
            - round(rows["ISOLATE"]["final"][t]["accuracy"] * 1024)
            for t in ("A", "B", "C")
        )
    rng = np.random.default_rng(
        seed("paired_bootstrap", "LEARNED", "ISOLATE", "final_mean")
    )
    counts = np.zeros(replicates, dtype=np.int64)
    for layout in ("SET", "GRID"):
        for order in (0, 1):
            v = np.array(
                [
                    deltas[q["id"]]
                    for q in qs
                    if q["layout"] == layout and q["order"] == order
                ],
                dtype=np.int64,
            )
            counts += rng.choice(v, (replicates, len(v)), replace=True).sum(1)
    scale = 100 / (len(qs) * 3 * 1024)
    return dict(
        mean_pp=sum(deltas.values()) * scale,
        ci95_pp=(np.quantile(counts, [0.025, 0.975]) * scale).tolist(),
        n=len(qs),
        unit="context",
        strata="layout and order",
        replicates=replicates,
        exact_success_counts=True,
        bootstrap_draws_at_or_below_zero=int((counts <= 0).sum()),
    )


def main():
    raw = load_json(OUT / "summary.json")
    exact = exact_bootstrap(10000)
    amended = dict(raw)
    amended["raw_primary"] = raw["primary"]
    amended["raw_primary_gate_passed"] = raw["primary_gate_passed"]
    amended["primary"] = exact
    amended["primary_gate_passed"] = bool(
        exact["mean_pp"] >= 0.5
        and exact["ci95_pp"][0] > 0
        and raw["retention_noninferiority"]["ci95_pp"][0] >= -2
        and min(raw["coverage"].values()) >= 0.9
    )
    amended["numerical_review"] = (
        "Raw lower CI 3.6e-16 pp is floating cancellation residue. Exact-count lower CI is zero; strict superiority gate does not pass."
    )
    amended["exploratory_precision_sensitivity_100000"] = exact_bootstrap(100000)
    put(OUT / "audited_summary.json", amended)
    print(
        {
            k: amended[k]
            for k in (
                "primary",
                "primary_gate_passed",
                "numerical_review",
                "exploratory_precision_sensitivity_100000",
            )
        }
    )


if __name__ == "__main__":
    main()
