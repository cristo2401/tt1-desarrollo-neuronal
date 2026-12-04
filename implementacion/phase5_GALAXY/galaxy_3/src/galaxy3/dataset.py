"""Explicit masks, provenance, calibration purge and auditable grouped folds."""

from __future__ import annotations

from collections import Counter

import numpy as np
from neurodev_galaxy2.durability import load_json

from .catalog import queries
from .common import ART, OLD, TARGETS, put, query_key
from .features import historical_queries
from .trials import labels


def assemble(catalog):
    rows = []
    old_rows = {r["job"]: r for r in load_json(OLD / "context_atlas.json")["rows"]}
    for q in historical_queries(catalog):
        record = old_rows[q["job"]]
        f = load_json(ART / "historical/features" / (q["job"] + ".json"))
        state = record["state"]
        y = [record["effects"]["NOOP"][k] for k in TARGETS[:4]]
        y += [None if state is None else state[k] for k in TARGETS[4:]]
        rows.append(
            {
                "query": q,
                "feature": f,
                "labels": y,
                "seed_group": "historic:" + str(q["source_seed"]),
                "mastered": record["mastered_anchor"],
                "damage_informative": record["informative_lesion"],
            }
        )
    for q in queries(catalog, "development"):
        k = query_key(q)
        record = load_json(ART / "development/contexts" / k / "result.json")
        rows.append(
            {
                "query": q,
                "feature": load_json(ART / "development/features" / (k + ".json")),
                "labels": labels(record),
                "seed_group": f"development:{q['mechanism']}:{q['replica']}",
                "mastered": record["mastered_anchor"],
                "damage_informative": record["informative_lesion"],
            }
        )
    return rows


def partitions(rows, catalog):
    # Genealogy can connect the historical atlas into only three layout components.
    # Keep those components whole, rather than fabricate four independent folds.
    counts = Counter(r["query"]["family"] for r in rows)
    calibration_programs = []
    for layout in ("SET", "SEQUENCE", "GRID"):
        pool = [p for p in catalog["selected"]["development"] if p["genome"]["layout"] == layout]
        calibration_programs.append(
            min(pool, key=lambda p: (counts[p["family"]], p["program_sha256"]))
        )
    cal_families = {p["family"] for p in calibration_programs}
    cal_sources = {p["source_lineage"] for p in calibration_programs}
    cal_hashes = {p["program_sha256"] for p in calibration_programs}
    train, cal, purged = [], [], []
    for i, r in enumerate(rows):
        q = r["query"]
        if q["cohort"] == "development" and q["replica"] == 1 and q["program_sha256"] in cal_hashes:
            cal.append(i)
        elif (
            q["family"] in cal_families
            or q["source_lineage"] in cal_sources
            or (q["cohort"] == "development" and q["replica"] == 1)
        ):
            purged.append(i)
        else:
            train.append(i)
    for key in ("family", "source_lineage"):
        assert not ({rows[i]["query"][key] for i in train} & {rows[i]["query"][key] for i in cal})
    assert not ({rows[i]["seed_group"] for i in train} & {rows[i]["seed_group"] for i in cal})
    folds = []
    for layout in ("SET", "SEQUENCE", "GRID"):
        val = [i for i in train if rows[i]["query"]["genome"]["layout"] == layout]
        fit = [i for i in train if i not in set(val)]
        for key in ("family", "source_lineage"):
            assert not ({rows[i]["query"][key] for i in fit} & {rows[i]["query"][key] for i in val})
        assert not ({rows[i]["seed_group"] for i in fit} & {rows[i]["seed_group"] for i in val})
        assert len(fit) > 30 and len(val) > 20
        folds.append({"held_out_layout": layout, "fit": fit, "validation": val})
    assert len(cal) == 36
    return put(
        ART / "learning/partitions.json",
        {
            "train": train,
            "calibration": cal,
            "purged": purged,
            "folds": folds,
            "calibration_programs": calibration_programs,
            "split_scope": "THREE_LAYOUT_GROUPED_FOLDS_PLUS_PURGED_PROGRAM_AND_SEED_CALIBRATION",
            "reason_not_four_folds": "genealogy and shared data connect historical observations into three groups",
        },
    )


def arrays(rows, names=None):
    names = sorted(rows[0]["feature"]["features"]) if names is None else names
    for r in rows:
        assert set(r["feature"]["features"]) == set(names)
    x = np.asarray([[r["feature"]["features"][k] for k in names] for r in rows], dtype=np.float64)
    y = np.asarray([[np.nan if v is None else v for v in r["labels"]] for r in rows])
    for i, r in enumerate(rows):
        if not r["mastered"]:
            y[i, 1:3] = np.nan
        if not r["damage_informative"]:
            y[i, 3] = np.nan
    return names, x, y


def columns(names, mode="full", target=0):
    allowed = []
    for i, k in enumerate(names):
        if k.startswith("d_"):
            use = target == 3 and mode in ("full", "context", "no_functional")
        elif mode == "program":
            use = k.startswith(("p_", "s_"))
        elif mode == "context":
            use = k.startswith(("c_", "r_"))
        elif mode == "resources":
            use = k.startswith("r_") or k in {
                "p_resident_parameters",
                "p_forward_macs_per_example",
                "p_persistent_state_bytes_per_example",
            }
        elif mode == "no_functional":
            use = not k.startswith(("s_", "f_"))
        else:
            use = True
        if use:
            allowed.append(i)
    return allowed
