import copy
import torch
from neurodev_galaxy2.durability import load_json
from galaxy50.runtime import Organism, restore, snapshot, fingerprint, apply_patch
from galaxy50.experiment import calls, prune, scratch_model
from galaxy35r1.runtime import assert_neutral_episode
from .common import ART, seed, put, settings, REGIMES, initialize_worker
from .data import panel, fresh_root, mechanisms
from .training import fit, measure_task, buffer_record
from .factory import pool
from .control import configure, features, vector, utility, choose


def parent_job(q):
    initialize_worker("cpu")
    directory = ART / "parents" / q["id"]
    out = directory / "result.json"
    if out.exists():
        return load_json(out)
    m = Organism(seed(q["id"], "host"), q["layout"]).install(
        "P", fresh_root(q, "P"), seed=seed(q["id"], "P_init")
    )
    r = fit(
        m,
        "A",
        panel(q, "A", "train"),
        {"A": panel(q, "A", "inner")},
        updates=256,
        stream=seed(q["id"], "A_stream"),
        directory=directory,
    )
    qual = measure_task(m, "A", panel(q, "A", "inner"))
    snapshot(directory / "acquired.json", m)
    return put(
        out,
        dict(
            query=q,
            qualified=qual["accuracy"] >= 0.85,
            qualification=qual,
            fit=r,
            mechanisms=mechanisms(q),
        ),
    )


def actions(q, task):
    return [
        {**a, "program_id": a["id"], "id": a["id"] + "_" + regime, "regime": regime}
        for a in pool(q, task)["menu"]
        for regime in REGIMES
    ]


def trial(pre, q, task, action, trains, inners, directory, long=False):
    m = copy.deepcopy(pre)
    slot = "Q" + str(len(pre.heads) - 1)
    if action["program"] is not None:
        apply_patch(
            m,
            slot,
            action["program"],
            seed(q["id"], task, action["program_id"], "init"),
            fingerprint(m),
        )
    neutral = assert_neutral_episode(pre, m, calls(trains[task]))
    replay = configure(m, task, action["regime"], slot if action["program"] else None)
    updates = settings()["commit_updates" if long else "probe_updates"]
    r = fit(
        m,
        task,
        trains[task],
        inners,
        updates=updates,
        stream=seed(q["id"], task, "long_stream" if long else "short_stream"),
        directory=directory,
        past={t: p for t, p in trains.items() if t != task} if replay else {},
        replay=replay,
        q=q,
        horizons=(updates,),
    )
    return m, r, neutral


def probes(pre, q, task, trains, inners, directory):
    before = {t: measure_task(pre, t, p) for t, p in inners.items()}
    h = fingerprint(pre)
    aa, rows = actions(q, task), []
    for a in aa:
        m, r, neutral = trial(pre, q, task, a, trains, inners, directory / a["id"])
        short = r["curves"][-1]["tasks"]
        rows.append(
            dict(
                id=a["id"],
                program_id=a["program_id"],
                regime=a["regime"],
                query=q,
                task=task,
                count=len(inners),
                fit=r,
                neutrality=neutral,
                x=features(q, task, a, before, short, pre),
                short=vector(short, task),
                added_parameters=m.parameters_count() - pre.parameters_count(),
                parameters=m.parameters_count(),
                receiver=h,
            )
        )
    if h != fingerprint(pre):
        raise AssertionError("probe changed common receiver")
    return aa, rows


def collection_job(q):
    if q["split"] not in ("TRAIN", "CAL"):
        raise ValueError("collection split")
    initialize_worker("cpu")
    directory = ART / "collection" / q["id"]
    if (directory / "result.json").exists():
        return load_json(directory / "result.json")
    m, _ = restore(ART / "parents" / q["id"] / "acquired.json")
    trains, inners = {"A": panel(q, "A", "train")}, {"A": panel(q, "A", "inner")}
    stages = []
    for task, source in (("B", "A"), ("C", "B")):
        m.add_task(task, source)
        trains[task], inners[task] = panel(q, task, "train"), panel(q, task, "inner")
        stage = directory / task
        snapshot(stage / "receiver.json", m)
        aa, rows = probes(m, q, task, trains, inners, stage / "probes")
        selected = seed(q["id"], task, "uniform_behavior") % len(aa)
        next_model = None
        for i, (a, row) in enumerate(zip(aa, rows)):
            long_model, r, _ = trial(
                m, q, task, a, trains, inners, stage / "long" / a["id"], True
            )
            row["long"] = vector(r["curves"][-1]["tasks"], task)
            row["long_fit"] = r
            if i == selected:
                next_model = long_model
        m = next_model
        events = prune(m, inners, stage)
        stages.append(
            dict(
                task=task,
                rows=rows,
                selected=aa[selected]["id"],
                propensity=1 / len(aa),
                pruning=events,
            )
        )
        put(stage / "rows.json", dict(rows=rows))
    return put(
        directory / "result.json", dict(query=q, stages=stages, outer_used=False)
    )


def select(rows, policy):
    scores = [utility(r["short"], r["count"], r["added_parameters"]) for r in rows]
    detail = dict(predictor="SHORT", scores=[float(v) for v in scores])
    if policy in ("RIDGE", "LEARNED"):
        from .learning import predict_selection

        scores, detail = predict_selection(rows, policy)
    idx = choose(rows, scores, policy if policy in ("ISOLATE", "REPLAY8") else None)
    return idx, detail


def policy_job(payload):
    q, policy = payload
    initialize_worker("cpu")
    directory = ART / "runs" / q["id"] / policy
    out = directory / "result.json"
    if out.exists():
        return load_json(out)
    m, _ = restore(ART / "parents" / q["id"] / "acquired.json")
    trains, inners = {"A": panel(q, "A", "train")}, {"A": panel(q, "A", "inner")}
    snapshot(directory / "acquired_A.json", m)
    if policy == "FIXED_REPLAY":
        for s in ("F1", "F2"):
            m.install(s, static_count=3072, seed=seed(q["id"], s, "static"))
    stages = []
    for task, source in (("B", "A"), ("C", "B")):
        m.add_task(task, source)
        trains[task], inners[task] = panel(q, task, "train"), panel(q, task, "inner")
        stage = directory / task
        snapshot(stage / "receiver.json", m)
        if policy != "FIXED_REPLAY":
            aa, rows = probes(m, q, task, trains, inners, stage / "probes")
            idx, decision = select(rows, policy)
            # Selection is persisted BEFORE the winning long outcome is acquired.
            put(
                stage / "decision.json",
                dict(
                    index=idx,
                    chosen=aa[idx]["id"],
                    decision=decision,
                    receiver=fingerprint(m),
                ),
            )
            m, r, _ = trial(m, q, task, aa[idx], trains, inners, stage / "commit", True)
            events = prune(m, inners, stage)
            result = dict(
                task=task,
                chosen=aa[idx]["id"],
                regime=aa[idx]["regime"],
                probes=rows,
                fit=r,
                added=aa[idx]["program"] is not None,
                pruning=events,
            )
        else:
            configure(m, task, "REPLAY8")
            r = fit(
                m,
                task,
                trains[task],
                inners,
                updates=3584,
                stream=seed(q["id"], task, "long_stream"),
                directory=stage / "commit",
                past={t: p for t, p in trains.items() if t != task},
                q=q,
                horizons=(1024, 3584),
            )
            result = dict(
                task=task, regime="REPLAY8", probes=[], fit=r, added=False, pruning=[]
            )
        result["after_prune"] = {t: measure_task(m, t, p) for t, p in inners.items()}
        result["parameters_after"] = m.parameters_count()
        stages.append(result)
        snapshot(directory / f"acquired_{task}.json", m)
    snapshot(directory / "pass1_final.json", m)
    before = fingerprint(m)
    inference = {t: measure_task(m, t, p) for t, p in inners.items()}
    if before != fingerprint(m):
        raise AssertionError("inference mutation")
    template = copy.deepcopy(m)
    recoveries = []
    for task in ("A", "B", "C"):
        m.configure("free", task)
        fresh = panel(q, task, "recovery")
        hs = (32, 64, 128, 256, 512)
        snapshot(directory / "recovery" / task / "initial.json", m)
        tr = fit(
            m,
            task,
            fresh,
            inners,
            updates=512,
            stream=seed(q["id"], task, "recovery_stream"),
            directory=directory / "recovery" / task,
            horizons=hs,
        )
        scratch = scratch_model(template, q, task)
        snapshot(directory / "scratch" / task / "initial.json", scratch)
        sc = fit(
            scratch,
            task,
            fresh,
            {task: inners[task]},
            updates=512,
            stream=seed(q["id"], task, "recovery_stream"),
            directory=directory / "scratch" / task,
            horizons=hs,
        )
        recoveries.append(dict(task=task, recovery=tr, scratch=sc))
    snapshot(directory / "pass3_final.json", m)
    return put(
        out,
        dict(
            query=q,
            policy=policy,
            stages=stages,
            pass2_inner=inference,
            pass2_immutable=True,
            pass1_hash=before,
            recoveries=recoveries,
            buffer=buffer_record(q, trains),
            task_aware=True,
        ),
    )
