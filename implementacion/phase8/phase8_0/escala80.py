"""Escala de dificultad fijada en desarrollo y verificada contra los encuentros publicados."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from arena72 import ticket
from banks80 import (CUTS, PAIRS, PILOT, arrow_policy, preview, program, score_record)
from birth80 import ARMS, HERE, OUT, Child
from cues_r3 import arrows, context, sample
from design_r2 import read_group, write_group
from design_r3 import HORIZON, TASKS
from games_r1 import randoms
from pilot80 import folder, initial, paths, practice_step
from base72 import digest, load_json, save_json, sha

LEVELS = (.25, .55, .75, .90, .975)


def commit_scale():
    pilot = OUT / "piloto"
    path = OUT / "escala_registro.json"
    inputs = [HERE / "CALIBRACION.md", HERE / "escala80.py", OUT / "registro.json"]
    inputs += [paths(folder("tt1-8.0-integridad-v1", k, 0), 4)[1] for k in ("flechas", "morpho")]
    rec = dict(levels=list(LEVELS), files={str(p.relative_to(HERE)): sha(p) for p in inputs})
    if path.exists():
        if load_json(path) != rec:
            raise ValueError("cambió la calibración registrada")
    else:
        if pilot.exists():
            raise ValueError("el piloto ya se abrió antes de fijar la escala adicional")
        save_json(path, rec, exclusive=True)


def evaluate(panel, unit, block, cut, target, children):
    batch = [ticket(panel, unit, ("examen-8.0", block, cut, target), p, s)
             for p in range(PAIRS) for s in (0, 1)]
    a = np.stack([(arrows(t.world) + 2*t.seat) % 4 for t in batch])
    actor, rival = (randoms(np.array([getattr(t, k) for t in batch], dtype=np.uint64)) for k in ("actor", "rival"))
    cue, x, truth = context(panel, unit)
    seats = np.array([t.seat for t in batch])
    results = []
    for child in children:
        _, p = arrow_policy(preview(child, cue[target]), x[target])
        moves = sample(p[a], actor)
        hits = (moves == truth[target, a]).sum(1)
        by_level = {str(v): score_record(hits - (rival < v).sum(1), seats, moves) for v in LEVELS}
        results.append(by_level)
    return results


def replay(unit):
    children = initial(PILOT, unit, "flechas", ARMS)
    home = folder(PILOT, "flechas", unit)
    rows = []
    for b, task in enumerate(program(PILOT, unit)):
        original = read_group(paths(home, b)[0])
        for e in range(HORIZON + 1):
            if e in CUTS:
                targets = [TASKS.index(v["task"]) for v in original["rows"][0]["exams"] if v["cut"] == e]
                for t in targets:
                    scores = evaluate(PILOT, unit, b, e, t, children)
                    for r, by_level in zip(original["rows"], scores, strict=True):
                        ref = next(x for x in r["exams"] if x["cut"] == e and x["task"] == TASKS[t])
                        base = by_level["0.55"]
                        if any(ref[k] != v for k, v in base.items()):
                            raise ValueError("el reanálisis cambió los movimientos o resultados originales")
                        rows.append(dict(block=b, cut=e, task=TASKS[t], arm=r["arm"],
                                         score=float(np.mean([v["score"] for v in by_level.values()])),
                                         by_level={level:v["score"] for level,v in by_level.items()}))
            if e < HORIZON:
                practice_step(children, ARMS, "flechas", PILOT, unit, b, e, task, None)
        for child, r in zip(children, original["rows"], strict=True):
            if digest(child.sealed()) != r["end"]:
                raise ValueError("cambió el cuerpo durante el reanálisis")
    write_group(home / "escala.json.gz", dict(unit=unit, rows=rows, registry=sha(OUT / "escala_registro.json")))


def run_scale():
    commit_scale()
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(replay, range(3)))
