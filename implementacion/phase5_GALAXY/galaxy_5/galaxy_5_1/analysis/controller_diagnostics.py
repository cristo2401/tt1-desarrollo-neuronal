"""Descriptive diagnostics after the sealed external audit; no model fitting."""

import numpy as np
from collections import Counter
from galaxy51.common import ART, OUT, POLICIES, put, verify
from galaxy51.learning import rows_for, prediction, scores_for
from galaxy51.control import utility
from neurodev_galaxy2.durability import load_json


def main():
    verify()
    load_json(OUT / "summary.json")
    load_json(OUT / "counterfactual_summary.json")
    config = load_json(ART / "models" / "calibration.json")["LEARNED"]
    errors = {}
    for split in ("TRAIN", "CAL"):
        rows = rows_for(split)
        target = np.asarray([r["long"] for r in rows])
        short = np.asarray([r["short"] for r in rows])
        predicted = short + config["alpha"] * (
            prediction(rows, config["kind"]).mean(0) - short
        )
        errors[split] = dict(
            rows=len(rows),
            rmse_short_pp=(
                100 * np.sqrt(np.mean((short - target) ** 2, axis=0))
            ).tolist(),
            rmse_learned_pp=(
                100 * np.sqrt(np.mean((predicted - target) ** 2, axis=0))
            ).tolist(),
            coordinates=["current", "past_mean", "past_min"],
        )
    choices = {}
    for policy in POLICIES:
        if policy == "FIXED_REPLAY":
            continue
        by = {}
        for layout in ("SET", "GRID"):
            counts = Counter()
            grown = 0
            total = 0
            for p in (ART / "runs").glob(f"G51_EVAL_{layout}_*/{policy}/result.json"):
                for s in load_json(p)["stages"]:
                    counts[s["regime"]] += 1
                    grown += s["added"]
                    total += 1
            by[layout] = dict(regimes=dict(counts), growth=grown, decisions=total)
        choices[policy] = by
    oracle = []
    for path in sorted((OUT / "counterfactual").glob("G51_*/result.json")):
        record = load_json(path)
        q = record["query"]
        best = max(record["rows"], key=lambda r: r["utility"])
        noop = max(
            [r for r in record["rows"] if r["program_id"] == "NOOP"],
            key=lambda r: r["utility"],
        )
        isolation = max(
            [r for r in record["rows"] if r["regime"] == "ISOLATE"],
            key=lambda r: r["utility"],
        )
        oracle.append(
            dict(
                query=q,
                best_regime=best["regime"],
                best_program=best["program_id"],
                advantage_over_best_noop_pp=100 * (best["utility"] - noop["utility"]),
                advantage_over_best_isolate_pp=100
                * (best["utility"] - isolation["utility"]),
                choices=record["decisions"],
            )
        )
    extra_cost = {}
    for split in ("TRAIN", "CAL"):
        rows = rows_for(split)
        fits = [r[k] for r in rows for k in ("fit", "long_fit")]
        extra_cost[split] = dict(
            updates=sum(r["updates"] for r in fits),
            examples=sum(r["examples"] for r in fits),
            summed_worker_seconds=sum(r["seconds"] for r in fits),
        )
    result = dict(
        scope="descriptive diagnostics, no retuning",
        config=config,
        prediction_error=errors,
        choices=choices,
        finite_oracle=oracle,
        extra_control_training_cost=extra_cost,
        model_fit=load_json(ART / "models" / "complete.json"),
        outer_fed_back=False,
    )
    put(OUT / "controller_diagnostics.json", result)
    print({k: v for k, v in result.items() if k not in ("model_fit", "finite_oracle")})


if __name__ == "__main__":
    main()
