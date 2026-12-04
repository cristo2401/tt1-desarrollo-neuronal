import copy
from pathlib import Path
import torch
from galaxy35r1.runtime import assert_neutral_episode
from neurodev_galaxy2.durability import load_json, save_checkpoint
from .common import (
    ART,
    seed,
    put,
    settings,
    capture_rng,
    restore_rng,
    initialize_worker,
)
from .data import panel, fresh_root, mechanisms
from .runtime import (
    Organism,
    restore,
    snapshot,
    fingerprint,
    task_context,
    transaction,
    apply_patch,
)
from .training import fit, measure_task, buffer_record
from .factory import pool


def mode(policy):
    return (
        "isolate"
        if policy.endswith("ISOLATE")
        else "replay"
        if policy.endswith("REPLAY")
        else "free"
    )


def parent_job(q):
    initialize_worker("cpu")
    directory = ART / "parents" / q["id"]
    out = directory / "result.json"
    if out.exists():
        return load_json(out)
    m = Organism(seed(q["id"], "host"), q["layout"]).install(
        "P", fresh_root(q, "P"), seed=seed(q["id"], "P_init")
    )
    tr = fit(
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
            fit=tr,
            mechanisms=mechanisms(q),
            parameters=m.parameters_count(),
        ),
    )


def calls(p):
    x = p.device_tensors(torch.device("cpu"))[0][:32]
    return (
        (x.reshape(-1, 2, 8, 48)[:, 0], x.reshape(-1, 2, 8, 48)[:, 1])
        if p.mechanism.episodic
        else (x[:16], x[16:])
    )


def prune(m, inners, directory):
    events = []
    for slot in list(m.slots):
        if slot == "P":
            continue
        before = fingerprint(m)
        baseline = {t: measure_task(m, t, p) for t, p in inners.items()}
        with transaction(m):
            with torch.no_grad():
                for r in m.routes.values():
                    r[slot].zero_()
            closed = {t: measure_task(m, t, p) for t, p in inners.items()}
        if fingerprint(m) != before:
            raise AssertionError("ablation rollback failed")
        accept = all(
            baseline[t]["accuracy"] - closed[t]["accuracy"] <= 0.005
            and closed[t]["loss"] - baseline[t]["loss"] <= 0.02
            for t in inners
        )
        event = dict(
            slot=slot, baseline=baseline, closed=closed, accepted=accept, before=before
        )
        if accept:
            archive = m.remove(slot)
            save_checkpoint(Path(directory) / ("archive_" + slot + ".json"), archive)
            observed = {t: measure_task(m, t, p) for t, p in inners.items()}
            if observed != closed:
                raise AssertionError("physical prune != closed branch")
            event["after"] = fingerprint(m)
        events.append(event)
    return events


def choose_and_learn(m, q, task, policy, inners, trains, directory):
    md = mode(policy)
    previous = fingerprint(m)
    pre = copy.deepcopy(m)
    slot = "Q" + str(len(m.heads) - 1)
    bank = pool(q, task)
    probes = []
    frozen_rng = capture_rng()
    for a in bank["menu"]:
        restore_rng(frozen_rng)
        trial = copy.deepcopy(pre)
        if a["program"] is not None:
            apply_patch(
                trial,
                slot,
                a["program"],
                seed(q["id"], task, a["id"], "init"),
                fingerprint(trial),
            )
        neutral = assert_neutral_episode(pre, trial, calls(trains[task]))
        trial.configure(md, task, slot if a["program"] is not None else None)
        record = fit(
            trial,
            task,
            trains[task],
            inners,
            updates=settings()["probe_updates"],
            stream=seed(q["id"], task, "probe_stream"),
            directory=directory / "probes" / a["id"],
            past={t: p for t, p in trains.items() if t != task}
            if md == "replay"
            else {},
            q=q,
            horizons=(256,),
        )
        score = record["curves"][-1]["tasks"][task]["accuracy"]
        probes.append(
            dict(
                id=a["id"],
                score=score,
                fit=record,
                neutrality=neutral,
                parameters=trial.parameters_count(),
            )
        )
    best = max(range(len(probes)), key=lambda i: (probes[i]["score"], -i))
    if probes[best]["score"] - probes[0]["score"] < 0.005:
        best = 0
    choice = bank["menu"][best]
    restore_rng(frozen_rng)
    if choice["program"] is not None:
        apply_patch(
            m,
            slot,
            choice["program"],
            seed(q["id"], task, choice["id"], "init"),
            previous,
        )
    m.configure(md, task, slot if choice["program"] is not None else None)
    record = fit(
        m,
        task,
        trains[task],
        inners,
        updates=settings()["commit_updates"],
        stream=seed(q["id"], task, "commit_stream"),
        directory=directory / "commit",
        past={t: p for t, p in trains.items() if t != task} if md == "replay" else {},
        q=q,
        horizons=(1024,),
    )
    return dict(
        task=task,
        selector="SHORT_MULTI_BRANCH_FALLBACK",
        r3_applicable=False,
        reason="multi-head/routing/plasticity outside calibrated R3 support",
        chosen=choice["id"],
        probes=probes,
        fit=record,
        before=previous,
        after=fingerprint(m),
        added=choice["program"] is not None,
    )


def scratch_model(m, q, task):
    # Same final anatomy, fresh shared random initialization; no inherited route weights.
    d = copy.deepcopy(m.description())
    d["seed"] = seed(q["id"], task, "scratch_host")
    for s, spec in d["specs"].items():
        spec["seed"] = seed(q["id"], task, s, "scratch_branch")
    result = Organism.from_description(d)
    result.configure("free", task)
    return result


def policy_job(payload):
    q, policy = payload
    initialize_worker("cpu")
    directory = ART / "runs" / q["id"] / policy
    out = directory / "result.json"
    if out.exists():
        return load_json(out)
    parent = load_json(ART / "parents" / q["id"] / "result.json")
    if not parent["qualified"]:
        return dict(query=q, policy=policy, excluded="unqualified parent")
    m, _ = restore(ART / "parents" / q["id"] / "acquired.json")
    results = []
    trains = {"A": panel(q, "A", "train")}
    inners = {"A": panel(q, "A", "inner")}
    snapshot(directory / "acquired_A.json", m)
    if policy == "FIXED_REPLAY":
        for s in ("F1", "F2"):
            m.install(s, static_count=3072, seed=seed(q["id"], s, "static"))
    for task, source in (("B", "A"), ("C", "B")):
        m.add_task(task, source)
        trains[task] = panel(q, task, "train")
        inners[task] = panel(q, task, "inner")
        stage = directory / task
        if policy.startswith("DYNAMIC"):
            r = choose_and_learn(m, q, task, policy, inners, trains, stage)
            r["pruning"] = prune(m, inners, stage)
        else:
            m.configure("replay", task)
            tr = fit(
                m,
                task,
                trains[task],
                inners,
                updates=9 * 256 + 1024,
                stream=seed(q["id"], task, "commit_stream"),
                directory=stage / "commit",
                past={t: p for t, p in trains.items() if t != task},
                q=q,
                horizons=(1024, 3328),
            )
            r = dict(
                task=task, selector="FIXED", added=False, probes=[], fit=tr, pruning=[]
            )
        r["parameters_after"] = m.parameters_count()
        r["branches_after"] = list(m.slots)
        r["after_prune"] = {t: measure_task(m, t, p) for t, p in inners.items()}
        results.append(r)
        snapshot(directory / f"acquired_{task}.json", m)
    snapshot(directory / "pass1_final.json", m)
    # Pass two inner check only. Outer labels are reserved for separate frozen auditor.
    before = fingerprint(m)
    inference = {t: measure_task(m, t, p) for t, p in inners.items()}
    if fingerprint(m) != before:
        raise AssertionError("inference changed organism")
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
            stages=results,
            pass2_inner=inference,
            pass2_immutable=True,
            pass1_hash=before,
            recoveries=recoveries,
            buffer=buffer_record(q, trains),
            task_aware=True,
        ),
    )
