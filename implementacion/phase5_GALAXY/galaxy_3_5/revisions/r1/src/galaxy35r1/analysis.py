"""Development-only, grouped causal contrasts and capacity-stratified selection."""

from __future__ import annotations

from collections import Counter

from galaxy35.analysis import choose, grouped_ci, horizon, mean, uniform
from galaxy35.experiment import arm_specs
from neurodev_galaxy2.durability import load_json

from .catalog import key, queries
from .common import ART, put


def collect(catalog, step=256):
    blocks = {b["id"]: b for b in catalog["blocks"]}
    pools = []
    for q in queries(catalog):
        block = blocks[q["block"]]
        specs, refs = arm_specs(block)
        directory = ART / "contexts" / key(q)
        records = {name: load_json(directory / name / "result.json") for name in specs}
        measured = {name: horizon(row, step) for name, row in records.items()}
        p, noop = measured["P"], measured["NOOP"]
        if p is None or noop is None:
            raise ValueError("reference failure: no imputed reference success")
        features = load_json(ART / "features" / (key(q) + ".json"))["features"]
        candidates = []
        for index, row in enumerate(block["members"][1:]):
            solo, pair = measured[f"Q{index}"], measured[f"PQ{index}"]
            c = {
                "index": index,
                "program": row,
                "valid": pair is not None,
                "features": features["candidates"][index],
                "inner": None if pair is None else pair["inner"]["accuracy"],
                "outer_B": None if pair is None else pair["outer"]["B"]["accuracy"],
                "outer_A": None if pair is None else pair["outer"]["A"]["accuracy"],
                "static": {
                    label: measured[name] for label, name in refs[f"PQ{index}"].items()
                },
                "gates": None if pair is None else pair["gates"],
            }
            c.update(
                {
                    k: None
                    for k in (
                        "solo_B",
                        "solo_A",
                        "marginal_B",
                        "marginal_A",
                        "interaction_B",
                        "joint_vs_noop",
                    )
                }
            )
            if pair is not None:
                c["marginal_B"] = c["outer_B"] - p["outer"]["B"]["accuracy"]
                c["marginal_A"] = c["outer_A"] - p["outer"]["A"]["accuracy"]
                c["joint_vs_noop"] = c["outer_B"] - noop["outer"]["B"]["accuracy"]
            if solo is not None:
                c["solo_B"] = (
                    solo["outer"]["B"]["accuracy"] - noop["outer"]["B"]["accuracy"]
                )
                c["solo_A"] = (
                    solo["outer"]["A"]["accuracy"] - noop["outer"]["A"]["accuracy"]
                )
                if pair is not None:
                    c["interaction_B"] = c["marginal_B"] - c["solo_B"]
            candidates.append(c)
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


def size_order(pool):
    return sorted(
        range(4),
        key=lambda i: (
            -pool["candidates"][i]["program"]["graph"]["costs"]["resident_parameters"],
            i,
        ),
    )


def summarize(pools):
    flat = [c for p in pools for c in p["candidates"]]
    u, s = [uniform(p) for p in pools], [choose(p, size_order(p)) for p in pools]
    reference = [p["P"]["outer"]["B"]["accuracy"] for p in pools]
    return {
        "pools": len(pools),
        "independent_blocks": len({p["query"]["block"] for p in pools}),
        "valid_pairs": sum(c["valid"] for c in flat),
        "uniform_vs_P": grouped_ci(
            [r["B"] - b for r, b in zip(u, reference, strict=True)], pools, repeats=1000
        ),
        "size_vs_P": grouped_ci(
            [r["B"] - b for r, b in zip(s, reference, strict=True)], pools, repeats=1000
        ),
        "P_accuracy_B": mean(reference),
        "NOOP_accuracy_B": mean(p["NOOP"]["outer"]["B"]["accuracy"] for p in pools),
        "mean_marginal_B": mean(c["marginal_B"] for c in flat),
        "mean_marginal_A": mean(c["marginal_A"] for c in flat),
        "mean_interaction_B": mean(c["interaction_B"] for c in flat),
        "mean_abs_interaction_B": mean(
            abs(c["interaction_B"]) for c in flat if c["interaction_B"] is not None
        ),
        "vs_parameter_static": mean(
            c["outer_B"] - c["static"]["PARAMETER_STATIC"]["outer"]["B"]["accuracy"]
            for c in flat
            if c["valid"] and c["static"]["PARAMETER_STATIC"] is not None
        ),
        "vs_mac_static": mean(
            c["outer_B"] - c["static"]["MAC_STATIC"]["outer"]["B"]["accuracy"]
            for c in flat
            if c["valid"] and c["static"]["MAC_STATIC"] is not None
        ),
        "failed_arms": sum(len(p["numerical_failures"]) for p in pools),
    }


def paired_policy(pools):
    strict = {
        key(p["query"]).removesuffix("__strict"): p
        for p in pools
        if p["query"]["policy"] == "strict"
    }
    private = {
        key(p["query"]).removesuffix("__private"): p
        for p in pools
        if p["query"]["policy"] == "private"
    }
    if strict.keys() != private.keys():
        raise ValueError("policy twins missing")
    values, controls, eligible = [], [], []
    by_category = {category: [] for category in ("stateless", "read_only", "temporal")}
    gates = {policy: [] for policy in ("strict", "private")}
    exact, pairs = 0, 0
    for name, a in strict.items():
        b = private[name]
        eligible.append(b)
        values.append(uniform(b)["B"] - uniform(a)["B"])
        controls.append(
            b["NOOP"]["outer"]["B"]["accuracy"] - a["NOOP"]["outer"]["B"]["accuracy"]
        )
        for ca, cb in zip(a["candidates"], b["candidates"], strict=True):
            if not (ca["valid"] and cb["valid"]):
                continue
            by_category[ca["program"]["category"]].append(cb["outer_B"] - ca["outer_B"])
            exact += ca["outer_B"] == cb["outer_B"]
            pairs += 1
            if ca["program"]["temporal_probe"]["cold_identity"]:
                for policy, c in (("strict", ca), ("private", cb)):
                    gates[policy].append(abs(c["gates"]["Q"]))
    if any(controls):
        raise AssertionError("NOOP policy twins diverged")
    return {
        "uniform_selection_private_minus_strict": grouped_ci(
            values, eligible, repeats=1000
        ),
        "NOOP_twins_exact_accuracy": True,
        "same_pair_accuracy": exact,
        "pairs": pairs,
        "mean_pair_B_by_Q_category": {k: mean(v) for k, v in by_category.items()},
        "cold_identity_Q_gate_abs_mean": {k: mean(v) for k, v in gates.items()},
        "cold_identity_Q_open_gates": {
            k: sum(value > 1e-9 for value in v) for k, v in gates.items()
        },
        "cold_identity_Q_contexts_per_policy": len(gates["strict"]),
    }


def run(catalog):
    load_json(ART / "completed.json")
    result = {
        "stage": "R1_DEVELOPMENT_ONLY",
        "reserved_cohort_opened": False,
        "horizons": {},
    }
    for step in (64, 256):
        pools = collect(catalog, step)
        result["horizons"][str(step)] = {
            "all": summarize(pools),
            "paired_policy": paired_policy(pools),
            "paired_policy_by_episodic": {
                str(episodic): paired_policy(
                    [
                        p
                        for p in pools
                        if ("EPISODIC" in p["query"]["mechanism"]) == episodic
                    ]
                )
                for episodic in (False, True)
            },
            "by_layout": {
                layout: summarize([p for p in pools if p["query"]["layout"] == layout])
                for layout in ("SET", "SEQUENCE", "GRID")
            },
            "by_episodic": {
                str(episodic): summarize(
                    [
                        p
                        for p in pools
                        if ("EPISODIC" in p["query"]["mechanism"]) == episodic
                    ]
                )
                for episodic in (False, True)
            },
            "by_policy_and_capacity": {
                policy + "__" + capacity: summarize(
                    [
                        p
                        for p in pools
                        if p["query"]["policy"] == policy
                        and p["query"]["pool_type"] == capacity
                    ]
                )
                for policy in ("strict", "private")
                for capacity in ("mixed", "matched")
            },
        }
    roots = [p for b in catalog["blocks"] for p in b["members"]]
    result["catalog"] = {
        "roots": len(roots),
        "categories": dict(Counter(r["category"] for r in roots)),
        "cold_identity": sum(r["temporal_probe"]["cold_identity"] for r in roots),
        "temporal_transport": sum(
            r["temporal_probe"]["temporal_transport"] for r in roots
        ),
        "matched_blocks": [
            {
                "block": b["id"],
                "Q_parameters": [
                    r["graph"]["costs"]["resident_parameters"] for r in b["members"][1:]
                ],
                "Q_macs": [
                    r["graph"]["costs"]["forward_macs_per_example"]
                    for r in b["members"][1:]
                ],
            }
            for b in catalog["blocks"]
            if b["pool_type"] == "matched"
        ],
    }
    return put(ART / "analysis.json", result)
