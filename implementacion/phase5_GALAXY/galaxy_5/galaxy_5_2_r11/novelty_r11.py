"""Compare what identical paid evidence establishes with what the native organism does."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

from active_r10 import LabelOracle, coefficient_bank
from arena_r10 import draw_pool
from arena_r11 import ART, CAPACITIES, ROOT, banks_for, cohort, environment, outside, roles
from campaign_r8 import seal
from decision_r11 import QuerySession
from experiment import verify
from learn_r11 import CORE, action_utility
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from organism import Action, Organism
from report_r11 import filename
from stats_r8 import ci
from stop_r11 import StoppingController
from streams import EVAL_IDS
from triads_r10 import recognize
from triads_r11 import MODES, ROLES, trio


def compare_triads(rid, policy):
    banks = banks_for(rid, ROLES)
    sealed = load_json(ART / "triads" / (rid + ".json"))["rows"]
    by_key = {(r["rep"], r["mode"]): r["arms"] for r in sealed}
    records = []
    for rep in range(32):
        model, memory, rules, (left, _), _, gen = trio(banks, rid, rep)
        for mode in MODES:
            pool, cells = draw_pool(banks["trio_pool"], "M", gen, mode, left)
            for j, rule in enumerate(rules):
                oracle = LabelOracle(2 * rule[cells] - 1)
                session = QuerySession(policy.acquisition, model, 3, 3, memory, pool, oracle.request)
                for n in (8, 16):
                    session.advance(n)
                    act = session.assess().action
                    native = -1 if act.op == "grow" else act.source
                    source = by_key[rep, mode][f"fixed{n}"]
                    assert native == source["choices"][j] and len(oracle.ordered) == n
                    if rep == 0:
                        assert source["indices"][j] == oracle.ordered
                    recognized = recognize(session.committee.scores, oracle.ordered, np.asarray(session.support.labels))
                    records.append((rep, mode, n, j, recognized, native))
    result = {}
    for mode in MODES:
        result[mode] = {}
        for n in (8, 16):
            sample = np.array([[r[4], r[5]] for r in records if r[1:3] == (mode, n)]).reshape(32,4,2)
            classified = sample == np.array([0,1,2,-1])[None,:,None]
            result[mode][str(n)] = dict(
                recognized_all=int(classified[:,:,0].all(axis=1).sum()),
                native_all=int(classified[:,:,1].all(axis=1).sum()),
                recognized_novel=int(classified[:,3,0].sum()),
                native_novel=int(classified[:,3,1].sum()),
                rejected_evidence_but_reused=int(((sample[:,3,0] == -1) & (sample[:,3,1] != -1)).sum()),
                false_novel_recognizer=int((sample[:,:3,0] == -1).sum()),
                false_novel_native=int((sample[:,:3,1] == -1).sum()),
            )
    return result


def compare_visits(rid, policy):
    result = {}
    for panel in ("main", "replica"):
        banks = banks_for(rid, roles(cohort(panel), (*CORE,"judge")))
        count = dict(encounters=0, extra_growth=0, adequate_existing=0, useful=0, harmful=0)
        changes = []
        for order in (0, 1):
            env = environment(rid, order, "EVAL", panel, banks)
            judge = outside(rid, order, "EVAL", panel, banks, "judge")
            for cap in CAPACITIES:
                method = policy.config["candidate"]
                name = filename(rid, panel, order, cap)
                stages = load_json(ART / "decisions" / name)["arms"][method]["stages"]
                rows = load_json(ART / "scores" / name)["arms"][method]["rows"]
                model = Organism(cap, "dynamic")
                for t, (v, stage, row) in enumerate(zip(env, stages, rows, strict=True)):
                    e = v.stream
                    action = Action(**stage["action"])
                    ix, labels = stage["indices"], np.asarray(stage["labels"])
                    x = v.pool_x[ix]
                    perfect = any(np.array_equal(x[:,1] + x@w > 0, labels > 0) for w in coefficient_bank(model))
                    change = 0.
                    if not perfect and action.op != "grow":
                        session = QuerySession(policy.acquisition, model, t, e.task, e.memory, v.pool_x, LabelOracle(v.pool_y).request)
                        alternative, = [a for a in session.actions if a.op == "grow"]
                        change = action_utility(model, alternative, e, t, judge) - action_utility(model, action, e, t, judge)
                        count["extra_growth"] += 1
                        count["adequate_existing"] += int((row["available_before"] or 0.) >= .90)
                        count["useful"] += int(change >= .02)
                        count["harmful"] += int(change <= -.02)
                    changes.append(change)
                    count["encounters"] += 1
                    model = Organism.restore(stage["post"])
        result[panel] = dict(counts=count, mean_local_change=float(np.mean(changes)))
    return result


def reader(rid):
    policy = StoppingController.load()
    return rid, dict(triads=compare_triads(rid, policy), visits=compare_visits(rid, policy))


def main():
    out = ROOT / "analysis"
    seal_path = out / "novelty_seal.json"
    with worker_lock(out / ".novelty.lock"):
        if seal_path.exists():
            verify(load_json(seal_path)["files"])
            return
        verify(load_json(out / "verification_seal.json")["files"])
        with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn")) as pool:
            records = dict(pool.map(reader, EVAL_IDS))
        trios, visits = {}, {}
        for mode in MODES:
            trios[mode] = {}
            for n in ("8","16"):
                sample = [r["triads"][mode][n] for r in records.values()]
                group = {k:sum(row[k] for row in sample) for k in sample[0]}
                group["paired_joint_difference"] = ci([(r["recognized_all"]-r["native_all"])/32 for r in sample])
                trios[mode][n] = group
        for panel in ("main", "replica"):
            sample = [r["visits"][panel] for r in records.values()]
            visits[panel] = {k:sum(r["counts"][k] for r in sample) for k in sample[0]["counts"]}
            visits[panel]["local_utility_difference"] = ci([r["mean_local_change"] for r in sample])
        path = out / "novelty.json"
        save_json(path, dict(triads=trios, visits=visits, readers=records))
        seal(seal_path, [path, ROOT/"novelty_r11.py", ROOT/"DIAGNOSTIC.md", ART/"complete.json", out/"verification_seal.json"])
        print("Reconocimiento y crecimiento contrastados en los mismos estados.", flush=True)


if __name__ == "__main__":
    main()
