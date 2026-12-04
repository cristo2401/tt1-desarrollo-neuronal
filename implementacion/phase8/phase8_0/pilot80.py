"""Piloto emparejado con reanudación atómica después de cada bloque de 96 partidas."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from banks80 import (BANKS, CUTS, DEVELOPMENT, PAIRS, PILOT, PROBE, arrow_exam, arrow_game,
                     array_hash, grid_exam, grid_game, grid_inputs, program, view)
from base72 import digest, load_json, save_json, sha, worker_lock
from birth80 import ARMS, HERE, MARGIN, OUT, RATE, VERSION, Child, genome_for, nacer
from cues_r3 import context
from design_r2 import read_group, write_group
from design_r3 import HORIZON, TASKS, seed
from development_r1 import physical

ROOT = HERE.parents[1]
PANELS = {"integridad": DEVELOPMENT, "piloto": PILOT}


def register():
    from integration_r2 import OUT as r2
    from design_r4 import OUT as r4
    from risk53 import OUT as risk
    from policy_r13 import ART as r13

    files = [HERE / f for f in ("PROTOCOL.md", "birth80.py", "banks80.py", "pilot80.py", "run.sh")]
    files += [r2 / "integrado.json", *(r2 / f for f in load_json(r2 / "integrado.json")["dependencies"]),
              r4 / "politica_congelada.json", r4 / "selector.json.gz", risk / "risk.joblib", risk / "calibration.json",
              r13 / "models/heads.joblib", r13 / "selection.json", ROOT / "phase7/phase7_2/artifacts/reserva_m8.json"]
    used_modules = ("access_r4", "controller_r4", "policy_r4", "league_r3", "cues_r3", "design_r3",
                    "integration_r2", "player_r2", "development_r1", "arena72", "world71", "learner71",
                    "policies70", "arena70", "organism", "risk53", "policy_r13", "anatomy53", "life53",
                    "neurodev_phase4.genome.representation", "neurodev_phase4.genome.schema")
    files.extend(Path(sys.modules[name].__file__) for name in used_modules)
    record = dict(decoder=VERSION, rates_locus=RATE, margin_locus=MARGIN, arms=list(ARMS),
                  panels=PANELS, pilot_units=[0, 1, 2], development_units=[0], exam_pairs=PAIRS,
                  genes={arm: genome_for(arm).to_dict() for arm in ARMS},
                  external_rng="funcion(panel, unidad, flujo, bloque, corte/partida, mapa, asiento, rol)",
                  files={str(p.resolve().relative_to(ROOT)): sha(p) for p in files})
    path = OUT / "registro.json"
    if path.exists():
        if digest(load_json(path)) != digest(record):
            raise ValueError("el diseño cambió después del registro")
    else:
        save_json(path, record, exclusive=True)
    return sha(path)


def initial(panel, unit, bank, arms):
    birth_seed = seed(panel, bank, unit, "nacimiento")
    return [nacer(genome_for(arm), birth_seed) for arm in arms]


def practice_step(children, arms, bank, panel, unit, block, e, task, prepared, restore_open=False):
    cue = context(panel, unit)[0][task] if bank == "flechas" else prepared[1][e]
    events = []
    for i, (child, arm) in enumerate(zip(children, arms, strict=True)):
        event = None if arm == "congelado" else child.begin_cue(cue)
        events.append([event] if event is not None else [])
        if restore_open:
            children[i] = Child.rehydrate(json.loads(json.dumps(child.sealed())))
    models = [view(child, cue) for child in children]
    if bank == "flechas":
        traces = arrow_game(panel, unit, block, e, task, models)
    else:
        traces, _, _ = grid_game(prepared[0][e], cue, task, models)
    trials = []
    for child, arm, trace, evs in zip(children, arms, traces, events, strict=True):
        if arm != "congelado":
            event = child.finish(trace)
            if event is not None:
                evs.append(event)
        # Incluye ruta, acción y recompensa en cada interacción de la cadena.
        tape = np.column_stack([trace[k] for k in ("tag", "action", "reward")]).astype(np.int16)
        trials.append(dict(tape=array_hash(tape), margin=int(trace["reward"].sum()),
                           cue=list(map(float, cue)), tag=int(trace["tag"][0])))
    return trials, events


def simulate_block(panel, unit, bank, block, children, arms=ARMS, restore_at=None):
    order = program(panel, unit)
    task = order[block]
    start = [digest(c.sealed()) for c in children]
    data = [dict(arm=a, exams=[], practice=[], events=[], max_stored=physical(c.member)["total"])
            for a, c in zip(arms, children, strict=True)]
    clocks = dict(survey=0., practice=0., exams=0.)
    before = time.perf_counter()
    prepared = grid_inputs(panel, unit, block, -1, task, True) if bank == "morpho" else None
    clocks["survey"] = time.perf_counter() - before
    evaluator = arrow_exam if bank == "flechas" else grid_exam
    for e in range(HORIZON + 1):
        if e in CUTS:
            before = time.perf_counter()
            measured = tuple(dict.fromkeys(order[:block + 1])) if e == HORIZON else (task,)
            for target in measured:
                scores = evaluator(panel, unit, block, e, target, children)
                for row, score in zip(data, scores, strict=True):
                    row["exams"].append(dict(cut=e, task=TASKS[target], mode="sensor", **score))
            if e == 0 and bank == "morpho":
                for row, score in zip(data, grid_exam(panel, unit, block, e, task, children, blind=True), strict=True):
                    row["exams"].append(dict(cut=e, task=TASKS[task], mode="directo", **score))
            clocks["exams"] += time.perf_counter() - before
        if e == HORIZON:
            break
        before = time.perf_counter()
        trials, events = practice_step(children, arms, bank, panel, unit, block, e, task, prepared, e == restore_at)
        for row, child, trial, evs in zip(data, children, trials, events, strict=True):
            row["practice"].append(trial)
            row["events"].extend(evs)
            row["max_stored"] = max(row["max_stored"], physical(child.member)["total"])
        clocks["practice"] += time.perf_counter() - before
    for row, start_sha, child in zip(data, start, children, strict=True):
        row["start"] = start_sha
        row["checkpoint"] = child.sealed()
        row["end"] = digest(row["checkpoint"])
        row["physical"] = physical(child.member)
    return (dict(panel=panel, unit=unit, bank=bank, block=block, task=TASKS[task], order=[TASKS[t] for t in order],
                 next_practice=(block+1)*HORIZON, birth_seed=children[0].birth_seed, rows=data), clocks)


def folder(panel, bank, unit):
    return OUT / ("integridad" if panel == DEVELOPMENT else "piloto") / bank / f"semilla_{unit}"


def paths(home, b):
    return home / f"bloque_{b+1}.json.gz", home / f"bloque_{b+1}.recibo.json"


def validated(path, receipt, parent, stamp):
    rec = load_json(receipt)
    if rec["parent"] != parent or rec["registry"] != stamp or rec["sha256"] != sha(path):
        raise ValueError(f"se rompió la cadena del piloto en {path}")
    return rec


def run_unit(job):
    panel, bank, unit, stamp = job
    home = folder(panel, bank, unit)
    parent = None
    children = initial(panel, unit, bank, ARMS)
    with worker_lock(home / "grupo.lock"):
        for b in range(5):
            path, receipt = paths(home, b)
            if receipt.exists():
                rec = validated(path, receipt, parent, stamp)
                state = read_group(path)
            else:
                before, cpu = time.perf_counter(), time.process_time()
                state, clocks = simulate_block(panel, unit, bank, b, children)
                write_group(path, state)
                rec = dict(parent=parent, registry=stamp, sha256=sha(path), stages_s=clocks,
                           wall_s=time.perf_counter()-before, cpu_s=time.process_time()-cpu,
                           peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.)
                save_json(receipt, rec, exclusive=True)
            children = [Child.rehydrate(row["checkpoint"]) for row in state["rows"]]
            parent = rec["sha256"]
    print(f"{bank} · {panel} · semilla {unit} · 5 bloques verificados", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=("ambos", *PANELS), default="ambos")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers debe ser positivo")
    stamp = register()
    for name, panel in PANELS.items():
        if args.panel not in (name, "ambos"):
            continue
        units = [0] if name == "integridad" else [0, 1, 2]
        jobs = [(panel, bank, i, stamp) for bank in BANKS for i in units]
        with worker_lock(OUT / (name + ".lock")):
            clock = time.perf_counter()
            complete = all(paths(folder(p, k, i), 4)[1].exists() for p, k, i, _ in jobs)
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
                list(pool.map(run_unit, jobs))
            log = OUT / (name + "_maquina.json")
            if not log.exists():
                save_json(log, dict(wall_s=time.perf_counter()-clock, cached_at_start=complete,
                                    workers=min(args.workers, len(jobs)), machine=platform.machine(),
                                    python=platform.python_version(), numpy=np.__version__), exclusive=True)


if __name__ == "__main__":
    main()
