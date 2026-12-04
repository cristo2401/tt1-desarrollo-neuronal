from collections import defaultdict

import numpy as np
from neurodev_galaxy2.durability import load_json

from galaxy3.trials import labels as old_labels

from .catalog import queries
from .common import ART, V1, parent_key, query_key
from .features import key, reused_queries
from .trials import labels


def noop_features(features):
    result = {
        k: (v if k.startswith(("c_", "r_", "d_", "e_A_", "e_B_")) else 0.0)
        for k, v in features.items()
    }
    result["r_is_noop"] = 1.0
    return result


def load_rows(catalog, cohort, *, with_results=True):
    reused = cohort == "reused"
    all_queries = reused_queries() if reused else queries(catalog, cohort)
    rows, groups = [], {}
    for q in all_queries:
        f = load_json(ART / cohort / "features" / (key(q, reused) + ".json"))
        group = ("V1_" if reused else "R1_") + q["cohort"] + ":" + parent_key(q)
        record = None
        if with_results:
            record = load_json(
                (V1 if reused else ART) / q["cohort"] / "contexts" / query_key(q) / "result.json"
            )
        y = (old_labels(record) if reused else labels(record)) if record else [None] * 6
        if record and not record["mastered_anchor"]:
            y[1:3] = [None, None]
        if record and not record["informative_lesion"]:
            y[3] = None
        inner = None
        if record and "CANDIDATE" in record["arms"]:
            c, n = record["arms"]["CANDIDATE"]["inner"], record["arms"]["NOOP"]["inner"]
            inner = {k: c[k] - n[k] for k in ("B", "A")}
        row = {
            "query": q,
            "key": key(q, reused),
            "group": group,
            "features": f["features"],
            "failure": f["shadow_failure"],
            "labels": y,
            "inner": inner,
            "fold": -1 if reused else q["fold"],
            "noop": False,
        }
        rows.append(row)
        groups.setdefault(group, row)
    for group, r in groups.items():
        rows.append(
            {
                **r,
                "key": "NOOP:" + group,
                "query": {**r["query"], "program_sha256": "NOOP"},
                "features": noop_features(r["features"]),
                "failure": None,
                "labels": [0.0] * 6,
                "inner": {"B": 0.0, "A": 0.0},
                "noop": True,
            }
        )
    return rows


def arrays(rows, names=None):
    names = sorted(rows[0]["features"]) if names is None else names
    assert all(set(r["features"]) == set(names) for r in rows)
    return (
        names,
        np.array([[r["features"][n] for n in names] for r in rows]),
        np.array([[np.nan if v is None else v for v in r["labels"]] for r in rows]),
    )


def groups(rows):
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[row["group"]].append(i)
    return dict(result)


def columns(names, mode):
    if mode == "base":
        return [i for i, n in enumerate(names) if not n.startswith(("e_", "g_"))]
    if mode == "program":
        return [
            i
            for i, n in enumerate(names)
            if n.startswith(("p_", "s_", "e_gene_", "e_attribute_")) or n == "r_is_noop"
        ]
    if mode == "no_gradient":
        return [i for i, n in enumerate(names) if not n.startswith("g_")]
    return list(range(len(names)))
