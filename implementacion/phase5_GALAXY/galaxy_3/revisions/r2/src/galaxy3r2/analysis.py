from collections import defaultdict

import numpy as np
from neurodev_galaxy2.durability import load_json

from galaxy3.learning import clean

from .catalog import queries
from .common import ART, parent_key, put, query_key, settings
from .experiment import controls
from .learning import dataset


def summarize_values(values):
    finite = [float(v) for v in values if v is not None and np.isfinite(v)]
    return {"n": len(finite), "mean": float(np.mean(finite)) if finite else None}


def agreement(pairs):
    x = np.asarray(pairs)
    if not len(x):
        return {"n": 0}
    signal = np.max(np.abs(x), axis=1) > 0.005
    return {
        "n": len(x),
        "correlation": float(np.corrcoef(x.T)[0, 1]) if x.std(0).min() > 0 else None,
        "mean_absolute_initialization_difference": float(np.abs(x[:, 0] - x[:, 1]).mean()),
        "pairs_above_half_pp": int(signal.sum()),
        "sign_agreement_above_half_pp": float(
            np.mean(np.sign(x[signal, 0]) == np.sign(x[signal, 1]))
        )
        if signal.any()
        else None,
        "both_improve_more_than_half_pp": int(((x[:, 0] > 0.005) & (x[:, 1] > 0.005)).sum()),
    }


def run(catalog):
    records, measurements, repeated, neighborhoods = {}, [], defaultdict(dict), defaultdict(dict)
    for q in queries(catalog):
        key = query_key(q)
        r = load_json(ART / "contexts" / key / "result.json")
        records[key] = r
        if r["candidate"] is None:
            continue
        c, refs = r["candidate"], controls(r)
        n = refs["NOOP"]
        parent = load_json(ART / "parents" / parent_key(q) / "result.json")
        row = {
            "regime": q["regime"],
            "layout": q["genome"]["layout"],
            "B": c["outer"]["B"],
            "NOOP_B": n["outer"]["B"],
            "delta_NOOP": c["outer"]["B"] - n["outer"]["B"],
            "delta_PARAMETERS": c["outer"]["B"] - refs["PARAMETER_STATIC"]["outer"]["B"],
            "delta_MAC": c["outer"]["B"] - refs["MAC_STATIC"]["outer"]["B"],
            "A_before": parent["A_before"] if parent["mastered"] else None,
            "A_after": c["outer"]["A"] if parent["mastered"] else None,
            "A_delta_NOOP": c["outer"]["A"] - n["outer"]["A"] if parent["mastered"] else None,
            "noise_B": c["noise_B"],
            "noise_delta_NOOP": c["noise_B"] - n["noise_B"]
            if c["noise_B"] is not None and n["noise_B"] is not None
            else None,
            "natural_minus_permuted": None
            if c["state"] is None
            else c["state"]["natural_minus_permuted"],
        }
        measurements.append(row)
        pair = (
            q["regime"],
            q["program_sha256"],
            q["mechanism"],
            q["replica"],
            q["width"],
            q["insertion"],
        )
        repeated[pair][q["init"]] = row["delta_NOOP"]
        neighborhoods[q["family"], parent_key(q)][q["program_sha256"]] = (q, row["delta_NOOP"])
    quality = {}
    for regime in ("scratch", "transfer"):
        quality[regime] = {}
        for layout in ("ALL", "SET", "SEQUENCE", "GRID"):
            selected = [
                r
                for r in measurements
                if r["regime"] == regime and (layout == "ALL" or r["layout"] == layout)
            ]
            quality[regime][layout] = {
                k: summarize_values([r[k] for r in selected])
                for k in selected[0]
                if k not in ("regime", "layout")
            }
    repeat_summary = {
        regime: agreement(
            [list(v.values()) for k, v in repeated.items() if k[0] == regime and set(v) == {0, 1}]
        )
        for regime in ("scratch", "transfer")
    }
    local_pairs = defaultdict(dict)
    local_ranges = defaultdict(list)
    for values in neighborhoods.values():
        q0 = next(iter(values.values()))[0]
        root = values.get(q0["root_sha256"])
        if root is None:
            continue
        local_ranges[q0["regime"]].append(
            max(x[1] for x in values.values()) - min(x[1] for x in values.values())
        )
        for sha, (q, value) in values.items():
            if sha != q["root_sha256"]:
                key = (q["regime"], sha, q["mechanism"], q["replica"], q["width"], q["insertion"])
                local_pairs[key][q["init"]] = value - root[1]
    local_summary = {
        regime: {
            "range": summarize_values(local_ranges[regime]),
            "child_minus_root": agreement(
                [
                    [v[i] for i in (0, 1)]
                    for k, v in local_pairs.items()
                    if k[0] == regime and set(v) == {0, 1}
                ]
            ),
        }
        for regime in ("scratch", "transfer")
    }
    rows = dataset(catalog)
    learning = load_json(ART / "learning/summary.json")
    selections = {
        name: load_json(ART / "learning" / name / "result.json")["decisions"]
        for name in learning["models"]
    }
    contrast = {}
    uniform = {d["group"]: rows[d["chosen"]]["labels"][0] for d in selections["uniform"]}
    for name, ds in selections.items():
        for regime in ("scratch", "transfer"):
            grouped = defaultdict(list)
            for d in ds:
                r = rows[d["chosen"]]
                q = r["query"]
                if q["regime"] == regime:
                    grouped[q["genome"]["layout"], q["fold"]].append(
                        r["labels"][0] - uniform[d["group"]]
                    )
            x = np.asarray(
                [
                    [np.mean(grouped[layout, fold]) for fold in range(4)]
                    for layout in ("SET", "SEQUENCE", "GRID")
                ]
            )
            rng = np.random.default_rng(settings()["bootstrap_seed"])
            ids = rng.integers(4, size=(20000, 3, 4))
            sampled = x[np.arange(3)[None, :, None], ids].mean((1, 2))
            contrast[name + "_" + regime] = {
                "mean": float(x.mean()),
                "interval95_exploratory": np.quantile(sampled, [0.025, 0.975]).tolist(),
                "lineages": 12,
                "no_multiple_comparison_correction": True,
            }
    parents = [load_json(p) for p in (ART / "parents").glob("*/result.json")]
    result = {
        "status": "PILOT_COMPLETE_EXPLORATORY_ONLY",
        "contexts": len(records),
        "programs": len(catalog["programs"]),
        "lineages": 12,
        "transfer_parents": sum(p["identity"]["regime"] == "transfer" for p in parents),
        "mastered_transfer_parents": sum(p["mastered"] for p in parents),
        "numerical_failures": sum(r["failure"] is not None for r in records.values()),
        "secondary_failures": sum(
            bool(r["candidate"]["secondary_failures"]) for r in records.values() if r["candidate"]
        ),
        "quality": quality,
        "initialization_repeatability": repeat_summary,
        "local_contrasts": local_summary,
        "selection": learning["models"],
        "OOF_contrasts_vs_uniform": contrast,
        "retention_is_not_a_universal_gate": True,
        "galaxy4_advance_allowed": False,
        "confirmed_improved_selector": False,
    }
    return put(ART / "analysis.json", clean(result))
