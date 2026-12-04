"""Paired factorial effects; no autonomous deployment or confirmatory pilot claim."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict

import numpy as np
from neurodev_galaxy2.durability import load_json

from .catalog import context_key, queries
from .common import put
from .experiment import arm_specs


def horizon(record, step):
    if record.get("training"):
        return record["training"]["horizons"].get(str(step))
    return record.get("partial_horizons", {}).get(str(step))


def collect(output, catalog, step):
    blocks = {b["id"]: b for b in catalog["blocks"]}
    pools = []
    for q in queries(catalog):
        block = blocks[q["block"]]
        specs, refs = arm_specs(block)
        directory = output / "contexts" / context_key(q)
        records = {name: load_json(directory / name / "result.json") for name in specs}
        measured = {name: horizon(row, step) for name, row in records.items()}
        if measured["P"] is None or measured["NOOP"] is None:
            raise ValueError("reference failed; cannot impute a reference success")
        p, noop = measured["P"], measured["NOOP"]
        features = load_json(output / "features" / (context_key(q) + ".json"))[
            "features"
        ]
        candidates = []
        for index, row in enumerate(block["members"][1:]):
            solo, pair = measured[f"Q{index}"], measured[f"PQ{index}"]
            candidate = {
                "index": index,
                "program": row,
                "valid": pair is not None,
                "features": features["candidates"][index],
                "marginal_B": None,
                "marginal_A": None,
                "interaction_B": None,
                "solo_B": None,
                "solo_A": None,
                "joint_vs_noop": None,
                "inner": None if pair is None else pair["inner"]["accuracy"],
                "outer_B": None if pair is None else pair["outer"]["B"]["accuracy"],
                "outer_A": None if pair is None else pair["outer"]["A"]["accuracy"],
                "static": {
                    label: measured[key] for label, key in refs[f"PQ{index}"].items()
                },
            }
            if pair is not None:
                candidate["marginal_B"] = (
                    pair["outer"]["B"]["accuracy"] - p["outer"]["B"]["accuracy"]
                )
                candidate["marginal_A"] = (
                    pair["outer"]["A"]["accuracy"] - p["outer"]["A"]["accuracy"]
                )
                candidate["marginal_loss"] = (
                    pair["outer"]["B"]["loss"] - p["outer"]["B"]["loss"]
                )
                candidate["joint_vs_noop"] = (
                    pair["outer"]["B"]["accuracy"] - noop["outer"]["B"]["accuracy"]
                )
            if solo is not None:
                candidate["solo_B"] = (
                    solo["outer"]["B"]["accuracy"] - noop["outer"]["B"]["accuracy"]
                )
                candidate["solo_A"] = (
                    solo["outer"]["A"]["accuracy"] - noop["outer"]["A"]["accuracy"]
                )
                if pair is not None:
                    candidate["interaction_B"] = (
                        candidate["marginal_B"] - candidate["solo_B"]
                    )
            candidates.append(candidate)
        pools.append(
            {
                "query": q,
                "P": p,
                "NOOP": noop,
                "candidates": candidates,
                "features": features,
                "p_program": block["members"][0],
                "numerical_failures": {
                    name: r["failure"] for name, r in records.items() if r["failure"]
                },
            }
        )
    return pools


def choose(pool, order, *, k=2):
    chosen, inner = None, pool["P"]["inner"]["accuracy"]
    for index in list(order)[:k]:
        row = pool["candidates"][index]
        # Ties keep P, then the earliest candidate. Failed probes consume their place.
        if row["valid"] and row["inner"] > inner:
            chosen, inner = index, row["inner"]
    if chosen is None:
        return {
            "choice": None,
            "B": pool["P"]["outer"]["B"]["accuracy"],
            "A": pool["P"]["outer"]["A"]["accuracy"],
        }
    row = pool["candidates"][chosen]
    return {"choice": chosen, "B": row["outer_B"], "A": row["outer_A"]}


def uniform(pool):
    chosen = [choose(pool, order) for order in itertools.permutations(range(4), 2)]
    return {key: float(np.mean([row[key] for row in chosen])) for key in ("A", "B")}


def mean(values):
    finite = [v for v in values if v is not None and np.isfinite(v)]
    return None if not finite else float(np.mean(finite))


def grouped_ci(values, pools, repeats=2000):
    """Layout-stratified blocks and shared data replicates; conditional on named mechanisms."""
    cells = defaultdict(list)
    layouts = defaultdict(set)
    for value, pool in zip(values, pools, strict=True):
        q = pool["query"]
        cells[(q["layout"], q["block"], q["mechanism"], q["data_replica"])].append(
            value
        )
        layouts[q["layout"]].add(q["block"])
    reduced = {k: float(np.mean(v)) for k, v in cells.items()}
    rng, estimates = np.random.default_rng(350015), []
    for _ in range(repeats):
        layout_means = []
        for layout, block_set in sorted(layouts.items()):
            blocks = sorted(block_set)
            tasks = sorted({k[2] for k in reduced if k[0] == layout})
            replicas = {
                task: sorted({k[3] for k in reduced if k[0] == layout and k[2] == task})
                for task in tasks
            }
            selected = rng.choice(blocks, len(blocks))
            shared_data = {
                task: rng.choice(replicas[task], len(replicas[task])) for task in tasks
            }
            layout_means.append(
                np.mean(
                    [
                        reduced[(layout, block, task, int(replica))]
                        for block in selected
                        for task in tasks
                        for replica in shared_data[task]
                    ]
                )
            )
        estimates.append(float(np.mean(layout_means)))
    return {
        "mean": float(np.mean(values)),
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "blocks": sum(len(v) for v in layouts.values()),
        "conditional_on_mechanisms": True,
        "descriptive_not_confirmatory": True,
    }


def summarize(pools):
    flat = [c for p in pools for c in p["candidates"]]
    chosen_uniform = [uniform(p) for p in pools]
    largest = [
        choose(
            p,
            sorted(
                range(4),
                key=lambda i: (
                    -p["candidates"][i]["program"]["graph"]["costs"][
                        "resident_parameters"
                    ],
                    i,
                ),
            ),
        )
        for p in pools
    ]
    reference = [p["P"]["outer"]["B"]["accuracy"] for p in pools]
    noop = [p["NOOP"]["outer"]["B"]["accuracy"] for p in pools]
    repeat = defaultdict(list)
    for pool in pools:
        q = pool["query"]
        for c in pool["candidates"]:
            repeat[
                (
                    q["block"],
                    q["mechanism"],
                    q["data_replica"],
                    q["insertion"],
                    c["index"],
                )
            ].append(c)
    repeat_wins = [
        k
        for k, rows in repeat.items()
        if len(rows) == 2
        and all(r["marginal_B"] is not None and r["marginal_B"] > 0.005 for r in rows)
    ]
    estimates = [c["marginal_B"] for c in flat if c["marginal_B"] is not None]
    return {
        "pools": len(pools),
        "candidate_contexts": len(flat),
        "independent_blocks": len({p["query"]["block"] for p in pools}),
        "valid_pairs": sum(c["valid"] for c in flat),
        "mean_candidate_marginal_B": mean(c["marginal_B"] for c in flat),
        "mean_candidate_marginal_A": mean(c["marginal_A"] for c in flat),
        "mean_interaction_B": mean(c["interaction_B"] for c in flat),
        "mean_absolute_interaction_B": mean(
            abs(c["interaction_B"]) for c in flat if c["interaction_B"] is not None
        ),
        "mean_solo_Q_B_vs_NOOP": mean(c["solo_B"] for c in flat),
        "mean_joint_B_vs_NOOP": mean(c["joint_vs_noop"] for c in flat),
        "mean_incremental_vs_parameter_static": mean(
            c["outer_B"] - c["static"]["PARAMETER_STATIC"]["outer"]["B"]["accuracy"]
            for c in flat
            if c["valid"] and c["static"]["PARAMETER_STATIC"] is not None
        ),
        "uniform_vs_P": grouped_ci(
            [r["B"] - b for r, b in zip(chosen_uniform, reference)], pools
        ),
        "uniform_vs_NOOP": mean(r["B"] - b for r, b in zip(chosen_uniform, noop)),
        "largest_vs_P": grouped_ci(
            [r["B"] - b for r, b in zip(largest, reference)], pools
        ),
        "oracle_observed_upper_bound_vs_P": mean(
            max([0.0] + [c["marginal_B"] for c in p["candidates"] if c["valid"]])
            for p in pools
        ),
        "repeatable_marginal_wins_over_half_pp": {
            "cells": len(repeat_wins),
            "possible_cells": len(repeat),
            "blocks": sorted({k[0] for k in repeat_wins}),
        },
        "marginal_quantiles": np.quantile(estimates, [0.05, 0.5, 0.95]).tolist()
        if estimates
        else None,
        "failures": dict(
            Counter(
                message for p in pools for message in p["numerical_failures"].values()
            )
        ),
    }


def analyze(output, catalog):
    load_json(output / "completed.json")
    result = {
        "stage": "PILOT_DESCRIPTIVE",
        "retention_is_not_a_veto": True,
        "automatic_deployment_allowed": False,
        "horizons": {},
    }
    for step in (64, 256, 512):
        pools = collect(output, catalog, step)
        result["horizons"][str(step)] = summarize(pools)
        result["horizons"][str(step)]["by_layout"] = {
            layout: summarize([p for p in pools if p["query"]["layout"] == layout])
            for layout in ("SET", "SEQUENCE", "GRID")
        }
    return put(output / "analysis.json", result)
