from time import perf_counter
import numpy as np
from base71 import OUT, parallel, save_json, load_json, bootstrap, ci
from game71 import play, points
from learner71 import FourScores
from world71 import roster


def run_one(life):
    panel = "puente"
    rivals = roster(panel, life)
    b = rivals["B"]
    result = {}
    for mode in ("dos_bits", "cuatro_logits"):
        m = FourScores(mode == "dos_bits")
        levels = []
        for e in range(33):
            if e in (0, 4, 16, 32):
                diff = play(m, b, panel, life, "sonda", 16)
                levels.append(float(points(diff).mean()))
            if e < 32:
                m.update(play(m, b, panel, life, "practica", 1, episode=e))
        result[mode] = levels
    result["sensibilidad"] = {}
    for family in ("patrulla", "cauta"):
        for zone, other in (("N","S"), ("S","N")):
            v = []
            for response in (other, zone):
                v.append(points(play("cauta_"+response, family+"_"+zone, panel, life, "cruce", 16)).mean())
            result["sensibilidad"][family+"_"+zone] = float(v[0]-v[1])
    return result


def bridge(workers):
    dest = OUT/"puente.json"
    if dest.exists():
        return load_json(dest)
    start = perf_counter()
    rows = parallel(run_one, list(range(8)), workers)
    draws = bootstrap("puente", len(rows))
    results, gates = {}, {}
    for mode in ("dos_bits","cuatro_logits"):
        arr = np.array([r[mode] for r in rows])
        gain = ci(arr[:, -1]-arr[:, 0], draws)
        results[mode] = dict(curve=arr.mean(0).tolist(), gain=gain)
        gates[mode] = gain["mean"] >= 3 and gain["lo"] > 0
    cross = {key: ci([r["sensibilidad"][key] for r in rows], draws) for key in rows[0]["sensibilidad"]}
    gates["cruce"] = all(v["lo"] > 0 for v in cross.values())
    save_json(dest, dict(lives=rows, results=results, contextual=cross, gates=gates, seconds=perf_counter()-start))
    return load_json(dest)
