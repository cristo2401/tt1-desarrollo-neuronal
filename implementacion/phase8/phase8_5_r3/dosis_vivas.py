"""Cinco hermanos por mundo y ablación de instantáneas congeladas."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import secrets
import time
from unittest.mock import patch

import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "phase8" / stage) for stage in ("phase8_5_r2", "phase8_5_r1", "phase8_5")]
import patrones
from vidas import BLOCK, EXIT, TypedGenome, address, born, play, scenario, schedule, world_id

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts"
GENES = HERE.parent / "phase8_5_r1/artifacts/registro.json"
LIMITS = (None, .025, .10, .25, .50)
FRACTIONS = (0, .25, .5, .75, 1.)
WORLDS = list(product(range(16), range(2), range(2)))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def frozen(life, game, random_seed):
    heads = life.m.body.heads
    originals = [{s: w.copy() for s, w in h.live.items()} for h in heads]
    scored = []
    for src in sorted(heads[0].live):
        for feature in life.available(src):
            if not any(h.live[src][feature] for h in heads):
                continue
            est = life.measure(src, feature, False)
            if est is not None:
                scored.append((est["harm"], src, feature))
    by_harm = [(s, f) for _, s, f in sorted(scored)]
    shuffled = by_harm.copy()
    np.random.default_rng(random_seed).shuffle(shuffled)
    base = game.scores(life)
    results = []
    for name, order in (("daño", by_harm), ("azar", shuffled)):
        for dose in FRACTIONS:
            count = int(len(order) * dose)
            for s, f in order[:count]:
                for h in heads:
                    h.live[s][f] = 0.
            results.append(dict(method=name, dose=dose, eligible=len(order), cut=count,
                                scores=game.scores(life), allocated=life.geometry()["total"]))
            for head, original in zip(heads, originals, strict=True):
                for s, vector in original.items():
                    head.live[s][:] = vector
    np.testing.assert_array_equal(game.scores(life), base)
    return results


def experiment(job):
    world, salt, stamp, gene = job
    path = OUT / "mundos" / (world_id(world) + ".json")
    if path.exists():
        cached = json.loads(path.read_text())
        if cached["stamp"] != stamp or cached["world"] != list(world):
            raise ValueError(f"Resultado incompatible en {path}")
        return
    gene = TypedGenome.from_dict(gene)
    arms, snapshot = {}, None
    # Alternar el orden evita asociar siempre el mismo control con el calentamiento.
    order = np.random.default_rng(address(salt,world,"orden")).permutation(len(LIMITS))
    for index in order:
        limit = LIMITS[index]
        mode = "conservar" if limit is None else "atribucion"
        game, streams = scenario(world, salt)
        life = born(mode, gene, address(salt,world,"nacimiento"), address(salt,world,"muestreo"))
        elapsed, allocated, logical = 0., 0, 0
        operations = Counter()
        exams = {}
        with patch.object(patrones, "LIMIT", limit if limit is not None else .1):
            for age in range(1, EXIT + 720 + BLOCK + 1):
                start = time.process_time()
                task, channel = schedule(age-1, 720)
                _, _, decision = play(life, mode, game, task, game.draw(streams[channel],task))
                capacity = life.geometry()["total"]
                allocated += capacity
                logical += capacity - (life.erased_count() if limit is not None else 0)
                if decision and age <= EXIT + 720:
                    operations[decision[0]] += 1
                elapsed += time.process_time() - start
                if age in (EXIT, EXIT+720, EXIT+720+BLOCK):
                    exams[str(age)] = game.scores(life)
                if age == EXIT+720 and limit == .1:
                    snapshot = frozen(life,game,address(salt,world,"azar-instantanea"))
        state_bytes = len(json.dumps(life.state(), separators=(",",":")).encode())
        arms[str(limit)] = dict(exams=exams, logical=logical/age, allocated=allocated/age,
                                seconds=elapsed, state_bytes=state_bytes, operations=operations)
    assert snapshot is not None
    write(path, dict(world=world,stamp=stamp,arms=arms,snapshot=snapshot))


if __name__ == "__main__":
    design = OUT / "registro_arena.json"
    dependencies = [Path(patrones.__file__), HERE / "dosis_vivas.py", HERE / "PROTOCOLO.md", GENES,
                    HERE.parent / "phase8_5_r2/vidas.py"]
    hashes = {str(p.relative_to(HERE.parent.parent)): sha256(p.read_bytes()).hexdigest()
              for p in (d.resolve() for d in dependencies)}
    if not design.exists():
        write(design, dict(salt=secrets.token_hex(24), hashes=hashes))
    reg = json.loads(design.read_text())
    assert reg["hashes"] == hashes
    stamp = sha256(design.read_bytes()).hexdigest()
    genes = json.loads(GENES.read_text())["genes"]
    with ProcessPoolExecutor(max_workers=12) as pool:
        jobs = [pool.submit(experiment, (w, reg["salt"], stamp, genes[f"{w[0]}-{w[1]}"])) for w in WORLDS]
        for i, job in enumerate(as_completed(jobs),1):
            job.result()
            if i%8 == 0:
                print(f"{i}/64 mundos", flush=True)
