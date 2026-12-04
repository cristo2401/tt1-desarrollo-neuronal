"""Recreate 6.0 enrolment in new lives; reuse historical injured students during calibration."""
import numpy as np

from base61 import OUT, SIX, rng, unit
from lesions import read_student
from prepare60 import public_case
from streams60 import PublicData, Probe, case_id, four_visits
from life53 import CAPS, Learner, curriculum, example_roles, inputs, rules
from neurodev_galaxy2.durability import load_json, save_json
from readers61 import bank
from risk53 import policy
from sensors53 import ARITY, NATIVE, banks as old_banks


def problem_id(life, historical):
    return life if historical else 61000 + life


def new_data(panel, life):
    key = problem_id(life, False)
    public = bank(panel, life, "experience")
    mapping, priors = rules(panel, key)
    parts = example_roles(public, panel, key)
    signatures = {task: inputs(public, parts, panel, key, 1, t, task, mapping, priors)[2]
                  for t, task in enumerate(curriculum(panel, key)[1])}
    probes = []
    for k, (x, _, native, ids) in enumerate(public):
        groups = ([], [])
        for c in range(len(NATIVE[k])):
            split = np.array_split(rng("diagnostic", panel, life, k, c).permutation(parts[k, c, 2]), 2)
            for acc, ix in zip(groups, split, strict=True):
                acc.extend(ix)
        for t in (2*k, 2*k+1):
            y = mapping[t][native]
            pair = []
            for role, group in enumerate(groups):
                ix = np.asarray(group)
                by_class = [ix[y[ix] == c] for c in range(ARITY[k])]
                n = min(32, min(map(len, by_class)))
                assert n > 0
                rnd = rng("balance", panel, life, t, role)
                chosen = np.concatenate([rnd.permutation(g)[:n] for g in by_class])
                pair.append(Probe(x[chosen], y[chosen], ids[chosen]))
            probes.append(pair)
    return PublicData(public, parts, mapping, priors, signatures, probes, [])


def new_life(job):
    panel, life = job
    dest = unit("cohorts", panel, life)
    if dest.exists():
        load_json(dest)
        return
    key = problem_id(life, False)
    data = new_data(panel, life)
    initial = [inputs(data.bank, data.parts, panel, key, 0, t, task, data.mapping, data.priors)
               for t, task in enumerate(curriculum(panel, key)[0])]
    prefixes = [four_visits(data, panel, key, t) for t in range(8)]
    public, parents, students = {}, {}, {}
    for cap in CAPS:
        m = Learner("paired", cap)
        for t, visit in enumerate(initial):
            m.encounter(visit, t, "inferred", policy(), False)
        retained = m.snapshot()
        for t in range(8):
            m = read_student(retained)
            for tick, visit in enumerate(prefixes[t]):
                m.encounter(visit, 24+tick, "inferred", policy(), False)
            for moment, checkpoint in (("return", m.snapshot()), ("retained", retained)):
                row, pupil = public_case(checkpoint, data, panel, key, moment, cap, t)
                cid = case_id(moment, cap, t)
                row["source"] = cid if moment == "return" else f"retained_{cap}"
                public[cid] = row
                if row["selected"]:
                    parents[row["source"]] = checkpoint
                    students[cid] = pupil
    save_json(unit("vault", panel, life), {"snapshots": parents})
    save_json(unit("students", panel, life), {"students": students})
    save_json(dest, {"cases": public, "panel": panel, "life": life})


def cases(panel, life, historical):
    def path(old, new):
        return (SIX / "artifacts" / old / f"{panel}_{life:02}.json" if historical else unit(new, panel, life))
    rows = load_json(path("selection", "cohorts"))["cases"]
    parents = load_json(path("vault", "vault"))["snapshots"]
    pupils = load_json(path("students", "students"))["students"]
    return [(key, row, parents[row["source"]], pupils[key]) for key, row in sorted(rows.items()) if row["selected"]]


def recovery_bank(panel, life, historical, judge=False):
    if not historical:
        return bank(panel, life, "judge" if judge else "recovery")
    native_bank = old_banks(panel, life, "judges")
    pieces = []
    for k, (x, prob, native, ids) in enumerate(native_bank):
        take = []
        for c in range(len(NATIVE[k])):
            # Same IDs have the same role in all historical lives of a panel.
            rows = rng("old recovery/judge", panel, k, c).permutation(np.flatnonzero(native == c))
            cut = int(.55 * len(rows))
            take.extend(rows[cut:] if judge else rows[:cut])
        ix = np.sort(take)
        pieces.append((x[ix], prob[ix], native[ix], ids[ix]))
    return pieces


def novel_rule(mapping, panel, life, task):
    rnd = rng("novel rule", panel, life, task)
    old = [mapping[2*(task//2)], mapping[2*(task//2)+1]]
    for _ in range(1000):
        new = rnd.permutation(mapping[task])
        relation = new[:, None] == new[None, :]
        if all(not np.array_equal(relation, a[:, None] == a[None, :]) for a in old):
            return new
    raise ValueError("Failed to construct a genuinely new grouping")


def repair_stream(panel, life, historical, task, moment, data, public_bank):
    key = problem_id(life, historical)
    k = task//2
    mapping = rules(panel, key)[0]
    x, _, native, ids = data[k]
    # Disjoint IDs without replacement, round-robin strata. Same rows even under the novel rule.
    rnd = rng("192 present", panel, key, task, moment)
    groups = [list(rnd.permutation(np.flatnonzero(native == c))) for c in range(len(NATIVE[k]))]
    order = []
    while len(order) < 192:
        available = [i for i, g in enumerate(groups) if g]
        if not available:
            raise ValueError("Not enough distinct recovery examples")
        for i in rnd.permutation(available):
            order.append(groups[i].pop())
            if len(order) == 192:
                break
    ix = np.asarray(order)
    assert len(set(ids[ix])) == 192
    assert not set(ids[ix]) & set(public_bank[k][3])
    novel = novel_rule(mapping, panel, key, task)
    return x[ix].reshape(12,16,8), mapping[task][native[ix]].reshape(12,16), novel[native[ix]].reshape(12,16), ids[ix]


def fidelity_inputs(public, panel, life, historical):
    parts = example_roles(public, panel, problem_id(life, historical))
    return [x[np.concatenate([parts[k,c,1] for c in range(len(NATIVE[k]))])]
            for k, (x, _, _, _) in enumerate(public)]


def build_cohorts(n):
    from base61 import PANELS, ROOT
    from campaign_r8 import seal
    from common53 import check
    from neurodev_galaxy2.durability import worker_lock
    from run60 import parallel
    with worker_lock(OUT / ".cohorts.lock"):
        public = OUT / "sensors" / f"public_{n}.json"
        check(public)
        source = OUT / "cohort_design.json"
        seal(source, [ROOT/"PROTOCOL.md", ROOT/"cohort61.py", ROOT/"base61.py",
                      SIX/"artifacts/design.json", SIX/"artifacts/audit_seal.json"])
        end = OUT / f"cohorts_{n}.json"
        if not end.exists():
            jobs = [(p, i) for i in range(n) for p in PANELS]
            parallel(new_life, jobs, 10)
            seal(end, [source, public, *(unit(g, p, i) for p, i in jobs for g in ("cohorts", "students", "vault"))])
        check(end)
        print("Cohortes prospectivas guardadas:", n, "por panel", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=24)
    build_cohorts(parser.parse_args().n)
