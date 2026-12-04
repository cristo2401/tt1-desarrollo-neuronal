"""Measure annotation and decision cost with the already fitted and sealed policies."""
import os
import platform
from time import perf_counter_ns

import numpy as np

from active_r10 import LabelOracle
from arena_r11 import ART, CAPACITIES, ROOT, banks_for, cohort, environment, rng, roles
from campaign_r8 import seal
from experiment import verify
from learn_r11 import CORE
from neurodev_galaxy2.durability import load_json, save_json, worker_lock
from organism import Organism
from report_r11 import filename
from stats_r8 import ci
from stop_r11 import StoppingController
from streams import BLOCK, EVAL_IDS, REPLAY, STEPS

METHODS = ("fixed8", "fixed16", "confidence", "selected")
PRICES = (0., .0005, .0015, .003)


def benchmark(policy):
    affinity = os.sched_getaffinity(0)
    core = min(affinity)
    os.sched_setaffinity(0, {core})
    results = []
    try:
        for i, rid in enumerate(EVAL_IDS):
            for j, panel in enumerate(("main", "replica")):
                order = (i + j) % 2
                cap = CAPACITIES[(i // 2 + j) % 2]
                sample_rng = rng("timing", rid, panel)
                banks = banks_for(rid, roles(cohort(panel), CORE))
                stream = environment(rid, order, "EVAL", panel, banks)
                stored = load_json(ART / "decisions" / filename(rid, panel, order, cap))
                stages = stored["arms"][policy.config["candidate"]]["stages"]
                for t in sorted(sample_rng.choice(len(stages), size=6, replace=False).tolist()):
                    m = Organism.restore(stages[t-1]["post"]) if t else Organism(cap, "dynamic")
                    visit = stream[t]
                    e = visit.stream
                    measurements = {k:[] for k in METHODS}
                    # The first sampled state warms every code path before contributing a measurement.
                    repetitions = 4 if not results else 3
                    for repetition in range(repetitions):
                        for method in sample_rng.permutation(METHODS):
                            oracle = LabelOracle(visit.pool_y)
                            start = perf_counter_ns()
                            answer = policy.propose(m, t, e.task, e.memory, visit.pool_x, oracle.request, method)
                            duration = (perf_counter_ns() - start) / 1e6
                            if repetitions == 3 or repetition > 0:
                                measurements[method].append(duration)
                            assert oracle.ordered == answer.indices
                            if method == "selected":
                                assert answer.indices == stages[t]["indices"]
                    results.append(dict(reader=rid, panel=panel, order=order, cap=cap, visit=t, ms=measurements))
    finally:
        os.sched_setaffinity(0, affinity)
    reader_means = {k:np.array([np.mean([s["ms"][k] for s in results if s["reader"]==rid]) for rid in EVAL_IDS]) for k in METHODS}
    return dict(core=core, host_cpu=platform.uname().machine, units="milliseconds per decision, sensor cache ready",
                states=len(results), repetitions=3, reader_means_ms={k:ci(v) for k,v in reader_means.items()},
                median_ms={k:float(np.median([s["ms"][k] for s in results])) for k in METHODS},
                paired_ms={k:ci(reader_means["selected"]-reader_means[k]) for k in METHODS if k!="selected"}, samples=results)


def sensitivity(policy):
    candidate = policy.config["candidate"]
    result = {}
    for panel in ("main","replica"):
        source = [[load_json(ART / "scores" / filename(rid, panel, order, cap))["arms"]
                   for order in (0,1) for cap in CAPACITIES] for rid in EVAL_IDS]
        refs = ("fixed8","fixed12","fixed16","yoked")
        prices = {}
        for price in PRICES:
            deltas = {k:[] for k in refs}
            for trajectories in source:
                for ref in refs:
                    changes = []
                    for arms in trajectories:
                        a,b = (arms[m]["metrics"] for m in (candidate, ref))
                        changes.append(a["quality"]-b["quality"] - price*(a["labels"]-b["labels"]))
                    deltas[ref].append(np.mean(changes))
            prices[str(price)] = {k:ci(v) for k,v in deltas.items()}
        fresh_fit = STEPS*BLOCK + STEPS*REPLAY/12
        paid = np.array([np.mean([s[candidate]["metrics"]["labels"] for s in group]) for group in source])
        fraction = (16-paid)/(16+fresh_fit)
        result[panel] = dict(prices=prices, fresh_fit_presentations_per_visit=fresh_fit,
                             all_fresh_presentation_saving=ci(fraction))
    return result


def main():
    out = ROOT / "analysis"
    with worker_lock(out / ".costs.lock"):
        seal_path = out / "costs_seal.json"
        if seal_path.exists():
            verify(load_json(seal_path)["files"])
            return
        verify(load_json(out / "verification_seal.json")["files"])
        controller = StoppingController.load()
        timing = benchmark(controller)
        path = out / "costs.json"
        save_json(path, dict(timing=timing, sensitivity=sensitivity(controller)))
        seal(seal_path, [path, ROOT/"cost_r11.py", ROOT/"DIAGNOSTIC.md", ART/"complete.json", out/"verification_seal.json"])
        print("Estados medidos:", timing["states"], flush=True)


if __name__ == "__main__":
    main()
