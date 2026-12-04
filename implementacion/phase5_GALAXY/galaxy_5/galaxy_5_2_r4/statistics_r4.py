"""Recipient-level summaries, with all abstentions retained in primary estimates."""
from collections import Counter

import numpy as np

from neurodev_galaxy2.durability import load_json, save_json
from spatial import OUT, MODES


def accuracy(row, field):
    return row[field]/(row["n"]//2 if field.endswith("distinct") else row["n"])


def interval(rows, values, alpha=.05):
    x = np.asarray(values)
    rng = np.random.default_rng(552040)
    clusters = {}
    for i,r in enumerate(rows):
        q = r["query"]
        clusters.setdefault((q["rep"], q["rule"]), []).append(i)
    total = np.zeros(20000)
    for ids in clusters.values():
        total += x[rng.choice(ids, (len(total),len(ids)),replace=True)].sum(1)
    return dict(mean=float(x.mean()), ci=np.quantile(total/len(rows), [alpha/2, 1-alpha/2]).tolist(), n=len(rows))


def observation(r, policy, mode, delay):
    return r["values"][f'{r["policies"][policy]}/{mode}/{delay}']


def averages(rows, policy, mode, delay):
    records=[observation(r, policy, mode, delay) for r in rows]
    return {k: float(np.mean([accuracy(v,k) for v in records])) for k in records[0] if k != "n"}


def compare(rows, left, right, alpha=.05):
    return interval(rows, [left(r)-right(r) for r in rows], alpha)


def bank_record(r, mode, reading):
    sid = r["bank_choice"][f"{mode}/{reading}"]
    return r["values"][f"{sid}/{mode}/2"]


def test_integrity(rows):
    assert len(rows)==48
    seen = set()
    for r in rows:
        q = r["query"]
        cal = load_json(OUT/"cal"/(q["id"]+".json"))
        assert r["bank_choice"] == cal["bank_choice"] and r["views"] == cal["views"]
        assert set(r["values"]) == set(cal["values"])
        hashes = list(cal["panels"].values()) + list(r["panels"].values())
        assert len(hashes)==len(set(hashes))==9 and seen.isdisjoint(hashes)
        seen.update(hashes)
        for key,v in r["values"].items():
            assert v["n"]==1024 and all(0<=n<=1024 for n in v.values())
            if key.startswith("-1/"):
                assert all(v[k]==512 for k in ("native","write","hold","mean","tokens","spatial"))
            if key.endswith("/1"):
                assert v["write"] == v["hold"] == v["fixed_writer"]
        if q["layout"]=="GRID":
            assert len([k for k in r["values"] if k.startswith("bank_")])==36


def summarize():
    rows = [load_json(p) for p in sorted((OUT/"test").glob("*.json"))]
    test_integrity(rows)
    grid = [r for r in rows if r["query"]["layout"]=="GRID"]
    selected = [r for r in grid if r["policies"]["CONTEXT"]!="-1"]
    set_rows = [r for r in rows if r["query"]["layout"]=="SET"]
    groups = dict(GRID=grid, GRID_installed=selected, SET=set_rows)
    stages = {}
    for name, group in groups.items():
        stages[name] = {}
        for policy in group[0]["policies"]:
            modes = MODES if name.startswith("GRID") and policy!="GRU" else ("natural",)
            stages[name][policy] = {m:{str(d):averages(group,policy,m,d) for d in (1,2,4)} for m in modes}
    def metric(field, mode="natural", delay=2):
        return lambda r: accuracy(observation(r, "CONTEXT", mode, delay), field)
    trajectory = {}
    for upstream, downstream in (("input","write"),("write","hold"),("hold","tokens"),("tokens","mean")):
        trajectory[f"{upstream}-{downstream}"] = compare(grid, metric(upstream), metric(downstream), alpha=.0125)
    rescues = {}
    for name, group in (("all", grid), ("installed", selected)):
        rescues[name] = {}
        for a,b in (("aligned","natural"),("aligned","orthogonal")):
            rescues[name][f"{a}-{b}"] = {stage:compare(group, metric(stage,a), metric(stage,b))
                                            for stage in ("write","hold","tokens","mean","native")}
        rescues[name]["spatial-mean"] = compare(group, metric("spatial"), metric("mean"))
    bank = {}
    for mode in MODES:
        bank[mode] = {}
        for reading in ("mean","spatial"):
            vals = [accuracy(bank_record(r,mode,reading),reading) for r in grid]
            bank[mode][reading] = dict(estimate=interval(grid,vals),
                abstentions=sum(r["bank_choice"][f"{mode}/{reading}"]=="-1" for r in grid))
        candidates = [[r["values"][f"bank_{i:02d}/{mode}/2"] for i in range(12)] for r in grid]
        bank[mode]["coverage"] = {}
        for field in ("write","hold","tokens","mean","spatial"):
            bank[mode]["coverage"][field] = dict(
                recipients_with_any_ge80=sum(any(accuracy(a,field)>=.8 for a in arms) for arms in candidates),
                candidates_ge80=sum(accuracy(a,field)>=.8 for arms in candidates for a in arms),
                mean_all=float(np.mean([accuracy(a,field) for arms in candidates for a in arms])))
        bank[mode]["with_any_distinct_writes"]=sum(any(a["write_pairs_distinct"]>0 for a in arms) for arms in candidates)
    bank_deltas={}
    def capacity(mode, reading):
        return lambda r: accuracy(bank_record(r,mode,reading),reading)
    for a, b in ((("aligned","mean"),("natural","mean")), (("aligned","mean"),("orthogonal","mean")),
                 (("natural","spatial"),("natural","mean"))):
        bank_deltas[f"{a[0]}_{a[1]}-{b[0]}_{b[1]}"]=compare(grid,capacity(*a),capacity(*b))
    strata = {}
    for rep in range(3):
        for rule in range(2):
            subset = [r for r in grid if r["query"]["rep"]==rep and r["query"]["rule"]==rule]
            strata[f"{rep}_{rule}"] = averages(subset,"CONTEXT","natural",2)
    response = dict(stages=stages, primary=trajectory, controls=rescues, bank=bank, bank_contrasts=bank_deltas,
                    strata=strata, grid_installed=len(selected), grid_contexts=len(grid),
                    views=dict(Counter(r["views"][f'{r["policies"]["CONTEXT"]}/natural/2'] for r in grid)))
    save_json(OUT/"summary.json", response)
    print("Contrastes principales", trajectory, flush=True)
