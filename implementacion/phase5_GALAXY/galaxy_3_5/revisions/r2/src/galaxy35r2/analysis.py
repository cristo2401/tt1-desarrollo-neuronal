from __future__ import annotations

from collections import defaultdict

import numpy as np
from galaxy35.analysis import choose, horizon, uniform
from galaxy35r1.analysis import size_order
from neurodev_galaxy2.durability import load_json

from .catalog import key, queries
from .common import ART, put
from .experiment import arm_specs


def collect(catalog, *, pilot=True, frozen=False, step=256):
    pools, missing, failures = [], [], []
    blocks = {b["id"]: b for b in catalog["blocks"]}
    for q in queries(catalog, pilot=pilot, frozen=frozen):
        parent = load_json(ART / "parents" / key(q, parent=True) / "result.json")
        if not parent["qualified"]:
            missing.append({"query": q, "reason": "unqualified_before_B"})
            continue
        b = blocks[q["block"]]
        specs, refs = arm_specs(b)
        directory = ART / "contexts" / key(q)
        records = {n: load_json(directory / n / "result.json") for n in specs}
        values = {n: horizon(r, step) for n, r in records.items()}
        failures += [
            {"query": q, "arm": n, "failure": r["failure"]}
            for n, r in records.items()
            if r["failure"]
        ]
        if values["P"] is None:
            missing.append({"query": q, "reason": "keep_P_failed"})
            continue
        candidates = []
        for i, row in enumerate(b["members"][1:]):
            v = values[f"PQ{i}"]
            candidates.append(
                {
                    "index": i,
                    "program": row,
                    "valid": v is not None,
                    "inner": None if v is None else v["inner"]["accuracy"],
                    "outer_B": None if v is None else v["outer"]["B"]["accuracy"],
                    "outer_A": None if v is None else v["outer"]["A"]["accuracy"],
                    "outer_loss": None if v is None else v["outer"]["B"]["loss"],
                    "gates": None if v is None else v["gates"],
                    "static": {
                        label: None if n is None else values[n]
                        for label, n in refs[f"PQ{i}"].items()
                    },
                }
            )
        pools.append(
            {
                "query": q,
                "P": values["P"],
                "candidates": candidates,
                "p_program": b["members"][0],
                "parent_use": parent["use"],
            }
        )
    return pools, missing, failures


def weighted_mean(values, pools):
    cells = defaultdict(list)
    for v, p in zip(values, pools, strict=True):
        q = p["query"]
        cells[(q["layout"], q["mechanism"], q["block"])].append(float(v))
    tasks = defaultdict(list)
    for (layout, task, _), v in cells.items():
        tasks[(layout, task)].append(float(np.mean(v)))
    layouts = defaultdict(list)
    for (layout, _), v in tasks.items():
        layouts[layout].append(float(np.mean(v)))
    return float(np.mean([np.mean(v) for v in layouts.values()])) if layouts else None


def interval(values, pools, repeats=1000):
    cells = defaultdict(list)
    for v, p in zip(values, pools, strict=True):
        q = p["query"]
        cells[(q["layout"], q["block"], q["mechanism"], q["data_replica"])].append(
            float(v)
        )
    cells = {k: float(np.mean(v)) for k, v in cells.items()}
    rng = np.random.default_rng(352016)
    estimates = []
    for _ in range(repeats):
        ls = []
        for layout in sorted({k[0] for k in cells}):
            blocks = sorted({k[1] for k in cells if k[0] == layout})
            selected = rng.choice(blocks, len(blocks))
            ts = []
            for task in sorted({k[2] for k in cells if k[0] == layout}):
                streams = sorted(
                    {k[3] for k in cells if k[0] == layout and k[2] == task}
                )
                sampled = rng.choice(streams, len(streams))
                bs = []
                for block in selected:
                    data = [
                        cells[(layout, block, task, int(s))]
                        for s in sampled
                        if (layout, block, task, int(s)) in cells
                    ]
                    if data:
                        bs.append(float(np.mean(data)))
                if bs:
                    ts.append(float(np.mean(bs)))
            if ts:
                ls.append(float(np.mean(ts)))
        if ls:
            estimates.append(float(np.mean(ls)))
    return {
        "mean": weighted_mean(values, pools),
        "ci95": np.quantile(estimates, [0.025, 0.975]).tolist() if estimates else None,
        "independent_blocks": len({p["query"]["block"] for p in pools}),
        "descriptive_not_confirmatory": True,
        "missing_cells_not_imputed": True,
    }


def cross_key(q):
    return tuple((k, v) for k, v in sorted(q.items()) if k != "init")


def opportunity(pools, planned=None):
    lookup = {(cross_key(p["query"]), p["query"]["init"]): p for p in pools}
    eligible, differences, choices = [], [], []
    for p in pools:
        other = lookup.get((cross_key(p["query"]), 1 - p["query"]["init"]))
        if other is None:
            continue
        order = sorted(
            range(4),
            key=lambda i: (
                -(
                    other["candidates"][i]["inner"]
                    if other["candidates"][i]["valid"]
                    else -float("inf")
                ),
                i,
            ),
        )
        cross, size = choose(p, order), choose(p, size_order(p))
        eligible.append(p)
        differences.append(cross["B"] - size["B"])
        choices.append(
            {
                "query": p["query"],
                "source_init": other["query"]["init"],
                "order": order,
                "choice": cross["choice"],
            }
        )
    blocks = sorted({p["query"]["block"] for p in eligible})
    loo = {}
    for b in blocks:
        pairs = [
            (v, p)
            for v, p in zip(differences, eligible, strict=True)
            if p["query"]["block"] != b
        ]
        loo[b] = weighted_mean([v for v, _ in pairs], [p for _, p in pairs])
    by_layout = {
        layout: weighted_mean(
            [
                v
                for v, p in zip(differences, eligible, strict=True)
                if p["query"]["layout"] == layout
            ],
            [p for p in eligible if p["query"]["layout"] == layout],
        )
        for layout in ("SET", "SEQUENCE", "GRID")
    }
    score = weighted_mean(differences, eligible)
    coverage = len(eligible) / max(1, len(pools) if planned is None else planned)
    passed = (
        score is not None
        and score >= 0.005
        and coverage >= 0.8
        and len(blocks) >= 18
        and all(v is not None and v > 0 for v in loo.values())
        and sum(v is not None and v > 0 for v in by_layout.values()) >= 2
    )
    return {
        "passed": bool(passed),
        "cross_init_vs_size": interval(differences, eligible),
        "by_layout": by_layout,
        "leave_one_block_out": loo,
        "paired_pools": len(eligible),
        "pair_coverage": coverage,
        "blocks": len(blocks),
        "threshold_fraction": 0.005,
        "auditor_not_deployable_policy": True,
        "choices": choices,
    }


def summary(pools):
    if not pools:
        return {"pools": 0}
    u = [uniform(p) for p in pools]
    s = [choose(p, size_order(p)) for p in pools]
    base = [p["P"]["outer"]["B"]["accuracy"] for p in pools]
    optimistic = [
        max(
            [p["P"]["outer"]["B"]["accuracy"]]
            + [c["outer_B"] for c in p["candidates"] if c["valid"]]
        )
        for p in pools
    ]
    out = {
        "pools": len(pools),
        "uniform_vs_P": interval(
            [r["B"] - b for r, b in zip(u, base, strict=True)], pools
        ),
        "size_vs_P": interval(
            [r["B"] - b for r, b in zip(s, base, strict=True)], pools
        ),
        "size_A_vs_P": interval(
            [
                r["A"] - p["P"]["outer"]["A"]["accuracy"]
                for r, p in zip(s, pools, strict=True)
            ],
            pools,
        ),
        "optimistic_outer_max_minus_size": weighted_mean(
            [a - r["B"] for a, r in zip(optimistic, s, strict=True)], pools
        ),
        "optimistic_max_is_selection_biased": True,
    }
    for label in ("PARAMETER_STATIC", "MAC_STATIC"):
        vals, ps = [], []
        for p in pools:
            for c in p["candidates"]:
                ref = c["static"][label]
                if c["valid"] and ref is not None:
                    vals.append(c["outer_B"] - ref["outer"]["B"]["accuracy"])
                    ps.append(p)
        out[label] = {
            "mean_candidate_minus_static": weighted_mean(vals, ps),
            "pairs": len(vals),
        }
        differences, covered = [], []
        for p, selection in zip(pools, s, strict=True):
            order = size_order(p)[:2]
            controls = [p["candidates"][i]["static"][label] for i in order]
            if any(r is None for r in controls):
                continue
            best = p["P"]
            for row in controls:
                if row["inner"]["accuracy"] > best["inner"]["accuracy"]:
                    best = row
            differences.append(selection["B"] - best["outer"]["B"]["accuracy"])
            covered.append(p)
        out[label]["size_policy_vs_same_two_static_proposals"] = interval(
            differences, covered
        )
        out[label]["policy_pools_covered"] = len(covered)
    return out


def historical():
    path = ART / "historical_opportunity.json"
    if path.exists():
        return load_json(path)
    from galaxy35r1.analysis import collect as old_collect
    from galaxy35r1.common import ART as OLD

    pools = [
        p
        for p in old_collect(load_json(OLD / "catalog.json"))
        if p["query"]["policy"] == "private"
    ]
    return put(
        path,
        {
            "source": "R1_private_development_F",
            "new_fits": 0,
            "summary": summary(pools),
            "opportunity": opportunity(pools),
            "no_automatic_E_gate": True,
        },
    )


def analyze(catalog, *, pilot=True):
    name = "pilot" if pilot else "development"
    path = ART / (name + "_analysis.json")
    if path.exists():
        return load_json(path)
    if not (ART / (name + "_completed.json")).exists():
        raise RuntimeError("analysis requires the complete registered stage")
    pools, missing, failures = collect(catalog, pilot=pilot)
    opp = opportunity(pools, planned=len(queries(catalog, pilot=pilot)))
    out = {
        "stage": name,
        "main_regime": "E_PLASTIC",
        "summary": summary(pools),
        "opportunity": opp,
        "missing": missing,
        "failures": failures,
        "reserved_cohort_opened": False,
        "automatic_deployment_allowed": False,
    }
    early, early_missing, _ = collect(catalog, pilot=pilot, step=64)
    out["secondary_horizon_64"] = {"summary": summary(early), "missing": early_missing}
    if pilot:
        frozen, missing_f, failures_f = collect(catalog, pilot=True, frozen=True)
        out["frozen_diagnostic"] = {
            "summary": summary(frozen),
            "missing": missing_f,
            "failures": failures_f,
        }
    return put(path, out)
