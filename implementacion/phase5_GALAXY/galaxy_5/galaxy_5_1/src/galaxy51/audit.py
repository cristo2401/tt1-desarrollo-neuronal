"""Independent post-decision outer evaluation. Never mounted in worker sandbox."""

import time, copy, concurrent.futures as cf
from pathlib import Path
import numpy as np
import torch
from galaxy2_r14.core import LinearAnchor
from galaxy4r1.probes import memory_probe
from galaxy4r1.programs import verified
from neurodev_galaxy2.arena import Mechanism, MechanisticDataset, ArenaSplit
from neurodev_galaxy2.durability import load_json
from .common import (
    ROOT,
    ART,
    OUT,
    TECH,
    design,
    POLICIES,
    seed,
    digest,
    put,
    verify,
    file_sha256,
    initialize_worker,
)
from .data import mechanisms
from galaxy50.runtime import restore, fingerprint, task_context
from .training import measure_task


def outer(q, t):
    if t == "A":
        return LinearAnchor(seed(q["id"], "A_data"), "g51_outer", 1024, q["layout"])
    return MechanisticDataset(
        Mechanism(mechanisms(q)[t]),
        ArenaSplit.POSTFREEZE_ECOLOGY,
        seed=seed(q["id"], t, "data"),
        examples=1024,
    )


def hit(curves, task, target):
    hits = [c["update"] for c in curves if c["tasks"][task]["accuracy"] >= target]
    return dict(
        reached=bool(hits),
        updates=min(hits) if hits else None,
        censored=not bool(hits),
        horizon=512,
        target=target,
    )


def evaluate(payload):
    q, policy = payload
    initialize_worker("cpu")
    directory = ART / "runs" / q["id"] / policy
    out = OUT / "runs" / q["id"] / (policy + ".json")
    if out.exists():
        return load_json(out)
    r = load_json(directory / "result.json")
    panels = {t: outer(q, t) for t in ("A", "B", "C")}
    m, _ = restore(directory / "pass1_final.json")
    before = fingerprint(m)
    final = {t: measure_task(m, t, p) for t, p in panels.items()}
    memories = {}
    for t, p in panels.items():
        with task_context(m, t):
            memories[t] = memory_probe(m, p, slot=None)
    if fingerprint(m) != before or before != r["pass1_hash"]:
        raise AssertionError("frozen inference/probe mismatch")
    acquisition = {}
    inner_acquisition = {}
    for t in panels:
        acquired, _ = restore(directory / f"acquired_{t}.json")
        acquisition[t] = measure_task(acquired, t, panels[t])
        if t == "A":
            inner_acquisition[t] = load_json(ART / "parents" / q["id"] / "result.json")[
                "qualification"
            ]["accuracy"]
        else:
            inner_acquisition[t] = next(s for s in r["stages"] if s["task"] == t)[
                "after_prune"
            ][t]["accuracy"]
    recovery = []
    for rec in r["recoveries"]:
        t = rec["task"]
        row = dict(task=t, target=inner_acquisition[t] - 0.01, curves={})
        for arm in ("recovery", "scratch"):
            fits = rec[arm]
            row[arm] = dict(
                personal=hit(fits["curves"], t, row["target"]),
                common80=hit(fits["curves"], t, 0.8),
            )
            vals = []
            for h in (0, 32, 64, 128, 256, 512):
                path = (
                    directory
                    / arm
                    / t
                    / ("initial.json" if h == 0 else f"horizon_{h}.json")
                )
                net, _ = restore(path)
                vals.append(dict(update=h, metric=measure_task(net, t, panels[t])))
            row["curves"][arm] = vals
        recovery.append(row)
    snapshots = [restore(directory / f"acquired_{t}.json")[0] for t in ("A", "B", "C")]
    # Includes training/search cost. MAC counts below are conservative linear MACs only.
    fits = [s["fit"] for s in r["stages"]] + [
        p["fit"] for s in r["stages"] for p in s["probes"]
    ]
    costs = dict(
        updates=sum(v["updates"] for v in fits),
        examples=sum(v["examples"] for v in fits),
        seconds=sum(v["seconds"] for v in fits),
        peak_parameters=max(
            [x.parameters_count() for x in snapshots]
            + [p["parameters"] for s in r["stages"] for p in s["probes"]]
        ),
        final_parameters=m.parameters_count(),
        branches_final=len(m.slots) - 1,
        added=sum(s["added"] for s in r["stages"]),
        pruned=sum(e["accepted"] for s in r["stages"] for e in s["pruning"]),
        buffer_bytes=r["buffer"]["bytes"]
        if any(s["regime"] != "ISOLATE" for s in r["stages"])
        else 0,
        buffer_units=r["buffer"]["units"] if policy.endswith("REPLAY") else 0,
        conditional_routing=True,
        closed_branches_still_computed=True,
        sparse_compute_savings_demonstrated=False,
    )
    costs["final_forward_macs_per_example"] = 8 * (48 * 16 + 16 * 48) + 48 * 2
    costs["final_state_bytes_per_example"] = 0
    for s, spec in m.specs.items():
        if spec["kind"] == "static":
            costs["final_forward_macs_per_example"] += 8 * spec["count"]
        else:
            cost = verified(spec["program"]).cost
            costs["final_forward_macs_per_example"] += cost.forward_macs_per_example
            costs["final_state_bytes_per_example"] += (
                cost.persistent_state_bytes_per_example
            )
    costs["mac_scope"] = (
        "forward only; all physical branches including closed gates; excludes non-MAC operations"
    )
    record = dict(
        query=q,
        policy=policy,
        acquisition=acquisition,
        final=final,
        memory=memories,
        recovery=recovery,
        cost=costs,
        retained_mean=np.mean([final[t]["accuracy"] for t in ("A", "B")]),
        acquisition_mean=np.mean([v["accuracy"] for v in acquisition.values()]),
        final_mean=np.mean([v["accuracy"] for v in final.values()]),
        forgetting=np.mean(
            [acquisition[t]["accuracy"] - final[t]["accuracy"] for t in ("A", "B")]
        ),
        inference_immutable=True,
        initial_qualification=inner_acquisition["A"],
    )
    return put(out, record)


def contrast(records, a, b, key):
    rows = []
    for q in design():
        pair = {r["policy"]: r for r in records if r["query"]["id"] == q["id"]}
        if a in pair and b in pair:
            rows.append((q, 100 * (pair[a][key] - pair[b][key])))
    rng = np.random.default_rng(seed("paired_bootstrap", a, b, key))
    samples = np.zeros(10000)
    for layout in ("SET", "GRID"):
        for order in (0, 1):
            v = np.array(
                [x for q, x in rows if q["layout"] == layout and q["order"] == order]
            )
            if not len(v):
                return dict(
                    mean_pp=None, ci95_pp=None, n=len(rows), error="empty stratum"
                )
            samples += rng.choice(v, (10000, len(v)), replace=True).sum(1) / len(rows)
    return dict(
        mean_pp=float(np.mean([v for q, v in rows])),
        ci95_pp=np.quantile(samples, [0.025, 0.975]).tolist(),
        n=len(rows),
        unit="context",
        strata="layout and order",
    )


def summarize(records):
    stats = {}
    for pol in POLICIES:
        stats[pol] = {}
        for layout in ("ALL", "SET", "GRID"):
            rr = [
                r
                for r in records
                if r["policy"] == pol
                and (layout == "ALL" or r["query"]["layout"] == layout)
            ]
            stats[pol][layout] = dict(
                n=len(rr),
                **{
                    k: float(100 * np.mean([r[k] for r in rr]))
                    for k in (
                        "retained_mean",
                        "acquisition_mean",
                        "final_mean",
                        "forgetting",
                    )
                },
                final_by_task={
                    t: float(100 * np.mean([r["final"][t]["accuracy"] for r in rr]))
                    for t in ("A", "B", "C")
                },
                acquisition_by_task={
                    t: float(
                        100 * np.mean([r["acquisition"][t]["accuracy"] for r in rr])
                    )
                    for t in ("A", "B", "C")
                },
                mean_final_parameters=float(
                    np.mean([r["cost"]["final_parameters"] for r in rr])
                ),
                added=sum(r["cost"]["added"] for r in rr),
                pruned=sum(r["cost"]["pruned"] for r in rr),
            )
    primary = contrast(records, "LEARNED", "ISOLATE", "final_mean")
    retention = contrast(records, "LEARNED", "ISOLATE", "retained_mean")
    cover = {
        l: sum(
            load_json(ART / "parents" / q["id"] / "result.json")["qualified"]
            for q in design()
            if q["layout"] == l
        )
        / 16
        for l in ("SET", "GRID")
    }
    passed = bool(
        primary["ci95_pp"]
        and retention["ci95_pp"]
        and primary["mean_pp"] >= 0.5
        and primary["ci95_pp"][0] > 0
        and retention["ci95_pp"][0] >= -2
        and min(cover.values()) >= 0.9
    )
    recovery = {}
    for pol in POLICIES:
        rr = [v for r in records if r["policy"] == pol for v in r["recovery"]]
        recovery[pol] = {
            arm: {
                target: dict(
                    n=len(rr),
                    reached=sum(v[arm][target]["reached"] for v in rr),
                    censored=sum(v[arm][target]["censored"] for v in rr),
                    median_reached=float(
                        np.median(
                            [
                                v[arm][target]["updates"]
                                for v in rr
                                if v[arm][target]["reached"]
                            ]
                        )
                    )
                    if any(v[arm][target]["reached"] for v in rr)
                    else None,
                )
                for target in ("personal", "common80")
            }
            for arm in ("recovery", "scratch")
        }
    return dict(
        primary=primary,
        retention_noninferiority=retention,
        primary_gate_passed=passed,
        coverage=cover,
        statistics=stats,
        recovery=recovery,
        secondary_exploratory={
            p: {
                k: contrast(records, "LEARNED", p, k)
                for k in ("final_mean", "retained_mean", "acquisition_mean")
            }
            for p in POLICIES
            if p != "LEARNED"
        },
        controller=load_json(ART / "models" / "calibration.json"),
        contexts=len(records) // len(POLICIES),
        runs=len(records),
        pass2_all_immutable=all(r["inference_immutable"] for r in records),
        task_aware=True,
        complete_galaxy5=False,
    )


def main():
    verify()
    load_json(ART / "complete.json")
    seal_path = OUT / "decision_seal.json"
    if not seal_path.exists():
        # Seal every scientific record and checkpoint before first outer label access.
        files = {
            str(p): file_sha256(p)
            for p in sorted(ART.rglob("*"))
            if p.is_file() and p.name != "worker.lock"
        }
        put(
            seal_path,
            dict(files=files, created_unix=time.time(), outer_access_started=False),
        )
    else:
        for p, h in load_json(seal_path)["files"].items():
            if file_sha256(Path(p)) != h:
                raise AssertionError("post-seal scientific artifact changed")
    qs = [
        q
        for q in design()
        if load_json(ART / "parents" / q["id"] / "result.json")["qualified"]
    ]
    with cf.ProcessPoolExecutor(max_workers=12) as ex:
        records = list(ex.map(evaluate, [(q, p) for q in qs for p in POLICIES]))
    result = summarize(records)
    put(OUT / "summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
