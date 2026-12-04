"""Independent readout from serialized coefficients, plus deterministic replay of every four-visit prefix."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os

import numpy as np

from anatomy53 import CODES
from campaign_r8 import seal
from common53 import PANELS, check
from life53 import CAPS, Learner
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from risk53 import policy
from sensors53 import ARITY, banks
from streams60 import OUT, ROOT, build_public, case_id, four_visits, unit_path


def accuracy(x, y, k, w):
    margins = x[:, 1, None] + x @ w.T
    cls = (margins @ CODES[k].T).argmax(1)
    matrix = np.bincount(k * y + cls, minlength=k*k).reshape(k, k)
    return float((matrix.diagonal() / matrix.sum(1)).mean())


def branch_table(snapshot):
    common = np.array([h["common"] for h in snapshot["body"]])
    weights = {None: common}
    for key in snapshot["body"][0]["touched"]:
        local = []
        for h in snapshot["body"]:
            vector = h["live"].get(key)
            local.append(vector if vector is not None else np.frombuffer(bytes.fromhex(h["cold"][key])))
        weights[int(key)] = common + local
    return weights


def audit_life(job):
    panel, life = job
    pub = load_json(unit_path("selection", panel, life))
    score = load_json(unit_path("scores", panel, life))
    vault = load_json(unit_path("vault", panel, life))["snapshots"]
    students = load_json(unit_path("students", panel, life))["students"]
    data = build_public(panel, life)
    external = banks(panel, life, "judges")
    counter = Counter()
    for cap in CAPS:
        for task in range(8):
            prefix = Learner.restore(vault[f"retained_{cap}"])
            visits = four_visits(data, panel, life, task)
            assert [v.task for v in visits] == pub["curricula"][task]
            for step, visit in enumerate(visits):
                prefix.encounter(visit, 24 + step, "inferred", policy(), False)
            assert prefix.snapshot() == vault[case_id("return", cap, task)]
            counter["prefixes_reproduced"] += 1
            counter["learning_visits_reproduced"] += len(visits)

    for key, record in pub["cases"].items():
        state = vault[record["source"]]
        task, target, moment = record["task"], record["branch"], record["moment"]
        table = branch_table(state)
        routes = state["body"][0]["routes"]
        tags = []
        accuracies = []
        replay_order = {}
        for t in range(8):
            k = t // 2
            prototypes = state["router"]
            ids = [i for i in (2*k, 2*k+1) if str(i) in prototypes]
            tag = min(ids, key=lambda i: np.abs(data.signatures[t] - prototypes[str(i)][1]).sum()) if ids else 2*k
            tags.append(tag)
            x, _, native, _ = external[k]
            accuracies.append({b: accuracy(x, data.mapping[t][native], ARITY[k], w) for b, w in table.items()})
            xy = [(x, y) for x, y, saved in state["replay"] if saved == tag]
            if xy:
                rx, ry = map(np.asarray, zip(*xy))
                def error(b):
                    z = rx[:, 1, None] + rx @ table[b].T
                    return float(np.square(z - ry).sum())
                replay_order[tag] = sorted([None, *sorted(k for k in table if k is not None)], key=error)
            else:
                replay_order[tag] = [None]
        assert tags == record["tags"] and target == routes.get(str(tags[task]))
        a, b = data.probes[task]
        k = ARITY[task // 2]
        initial = accuracy(a.x, a.y, k, table[target])
        drop = accuracy(b.x, b.y, k, table[target]) - accuracy(b.x, b.y, k, table[None])
        np.testing.assert_allclose([record["anchor_score"], record["support_drop"]], [initial, drop], rtol=0, atol=1e-14)
        selected = target is not None and initial >= 1/k+.10-1e-12 and drop >= .10-1e-12
        assert selected == record["selected"]
        counter[f"{moment}_selected"] += int(selected)
        before = accuracies[task][target]
        verified = before >= 1/k+.10-1e-12 and before-accuracies[task][None] >= .10-1e-12
        counter[f"{moment}_confirmed"] += int(selected and verified)
        if target is not None:
            assert key in students
            pupil = branch_table(students[key])
            assert pupil.keys() == table.keys() - {target}
            for branch in pupil:
                np.testing.assert_array_equal(pupil[branch], table[branch])
            counter["physically_excised_students"] += 1
        else:
            assert key not in students
        for arm, assessment in score["cases"][key].items():
            unavailable = set()
            if arm in ("delete", "sleep"):
                unavailable.add(target)
            elif arm == "random":
                unavailable.add(record["other"])
            for t, label in enumerate(tags):
                original = routes.get(str(label))
                fixed = None if original in unavailable or (arm == "cut" and label == tags[task]) else original
                free = fixed if fixed is not None else next(b for b in replay_order[label] if b not in unavailable)
                for mode, branch in (("fixed", fixed), ("free", free)):
                    assert assessment[mode]["branches"][t] == branch
                    reference = accuracies[t][branch]
                    assert abs(reference - assessment[mode]["accuracy"][t]) < 1e-14
                    counter["independent_routing_and_balanced_scores"] += 1
        counter["opportunities"] += 1
    return panel, dict(counter)


def main():
    with worker_lock(OUT / ".audit.lock"):
        check(OUT / "public_seal.json")
        check(OUT / "score_seal.json")
        check(OUT / "analysis_seal.json")
        summary = load_json(OUT / "summary.json")
        totals = {p: Counter() for p in PANELS}
        jobs = [(p, i) for i in range(24) for p in PANELS]
        with ProcessPoolExecutor(max_workers=min(10, len(os.sched_getaffinity(0))), mp_context=mp.get_context("fork")) as pool:
            for panel, counts in pool.map(audit_life, jobs):
                totals[panel].update(counts)
        for panel, counts in totals.items():
            for moment in ("return", "retained"):
                ref = summary["moments"][moment][panel]["counts"]
                for field in ("confirmed", "selected"):
                    assert counts[f"{moment}_{field}"] == ref[field]
        result = {"passes": True, "panels": {p: dict(v) for p, v in totals.items()}}
        dest = OUT / "independent_audit.json"
        if dest.exists():
            assert load_json(dest) == result
        else:
            save_json(dest, result)
        seal(OUT / "audit_seal.json", [ROOT / "audit60.py", ROOT / "verify.sh", OUT / "analysis_seal.json",
                                      OUT / "public_seal.json", dest])
        print("Auditoría independiente reproducida para las 48 vidas.", flush=True)


if __name__ == "__main__":
    main()
