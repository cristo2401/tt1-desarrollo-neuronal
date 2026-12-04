"""Public calibration after the first crossover failed. Selection and validation use different lives."""
import numpy as np
from base71 import OUT, bootstrap, ci, parallel, save_json, load_json
from game71 import play, points
from learner71 import FourScores, CANDIDATES
from world71 import roster, CUTS


def episode_curve(task):
    panel, life, option = task
    b = roster(panel, life)["B"]
    m = FourScores(option != "libre", "historico" if option == "libre" else option)
    scores = []
    for e in range(33):
        if e in CUTS:
            scores.append(float(points(play(m, b, panel, life, "sonda", 16)).mean()))
        if e < 32:
            m.update(play(m, b, panel, life, "practica", 1, episode=e))
    return scores


def check_cross(life):
    results = {}
    for family in ("patrulla", "ronda"):
        for zone, other in (("N","S"), ("S","N")):
            def score(z):
                return points(play("cauta_"+z, family+"_"+zone, "calificacion", life, "cruce", 32)).mean()
            results[family+"_"+zone] = float(score(other)-score(zone))
    return results


def qualify(workers):
    dest = OUT/"calificacion.json"
    if dest.exists():
        return load_json(dest)
    options = list(CANDIDATES)
    search = np.array(parallel(episode_curve, [("ajuste", i, o) for o in options for i in range(8)], workers)).reshape(len(options),8,4)
    gain = np.trapezoid(search, CUTS, axis=-1)/32 - search[:,:,0]
    choice = options[int(gain.mean(1).argmax())]
    selected = {}
    for o in (choice, "libre"):
        data = np.array(parallel(episode_curve, [("calificacion",i,o) for i in range(8)], workers))
        selected[o] = dict(lives=data.tolist(), curve=data.mean(0).tolist(),
                           gain=ci(data[:,-1]-data[:,0], bootstrap("calificacion",8)))
    raw = parallel(check_cross, list(range(8)), workers)
    cross = {k:ci([r[k] for r in raw], bootstrap("cruce",8)) for k in raw[0]}
    gates = dict(actor=all(d["gain"]["mean"] >= 3 and d["gain"]["lo"] > 0 for d in selected.values()),
                 cruce=all(v["lo"] > 0 for v in cross.values()))
    save_json(dest, dict(chosen=choice, options=options, development=search.tolist(), gains=gain.mean(1).tolist(),
                         validation=selected, crossover=cross, crossover_raw=raw, gates=gates))
    return load_json(dest)
