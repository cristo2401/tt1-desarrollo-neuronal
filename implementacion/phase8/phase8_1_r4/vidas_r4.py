"""Partidas nativas, datos brutos, medidas y recibos reanudables por tramo."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import resource
import time

import numpy as np
from base72 import digest, load_json, save_json, sha, worker_lock
from birth80 import nacer
from design_r2 import read_group, write_group
from diseno81 import CUTS, commit
from diseno_r4 import FIELDS, OUT
from simular_arena import run_block


def pack(roster):
    lookup, unique, index = {}, [], {}
    for tag, genome, plastic in roster:
        group = (genome.genome_hash, plastic, tag == "ref/copia")
        if group not in lookup:
            lookup[group] = len(unique)
            unique.append((genome, plastic))
        if tag in index:
            raise ValueError("etiqueta lógica repetida")
        index[tag] = lookup[group]
    return unique, index


def curves(rows, task):
    scores = [[x["score"] for x in deck if x["task"] == task] for deck in rows["exams"]]
    if np.shape(scores) != (2, len(CUTS)):
        raise ValueError("cortes de examen incompletos")
    return np.mean(scores, axis=0)


def integrate(values, stop=96):
    take = [i for i, cut in enumerate(CUTS) if cut <= stop]
    return np.trapezoid(np.asarray(values)[..., take], np.asarray(CUTS)[take], axis=-1) / stop


def metrics(blocks, index):
    scores = np.array([curves(b["rows"][index], b["task"]) for b in blocks])
    final = np.array([[x["score"] for x in deck if x["cut"] == 96] for deck in blocks[-1]["rows"][index]["exams"]])
    assert final.shape == (2, 3)
    times, reached = [], []
    for visit in scores[:3]:
        good = visit >= 60.
        second = np.flatnonzero(good[1:] & good[:-1]) + 1
        times.append(CUTS[second[0]] if len(second) else 96)
        reached.append(bool(len(second)))
    values = [integrate(scores).mean(), final.mean(), np.delete(final, blocks[-1]["task"], axis=1).mean(),
              integrate(scores, 24).mean(), np.mean(times), 100*np.mean(reached), integrate(scores[3:]).mean(),
              scores[3:, 0].mean()]
    if not np.isfinite(values).all() or len(values) != len(FIELDS):
        raise ValueError("medida inválida")
    return list(map(float, values))


def checkpoint(home, tag, stamp, previous, make):
    raw, receipt = home/(tag+".json.gz"), home/(tag+".recibo.json")
    if receipt.exists():
        mark = load_json(receipt)
        if (mark["contract"], mark["previous"], mark["sha"]) != (stamp, previous, sha(raw)):
            raise ValueError(f"recibo inválido en {raw}")
        return read_group(raw), mark["sha"]
    start = time.process_time()
    data = make()
    write_group(raw, data)
    mark = dict(contract=stamp, previous=previous, sha=sha(raw), cpu=time.process_time()-start,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    save_json(receipt, mark, exclusive=True)
    return data, mark["sha"]


def compact(raw):
    return dict(task=raw["task"], rows=[{"exams": row["exams"]} for row in raw["rows"]])


def checked_summary(home, stamp, positions):
    path = home/"resumen.json"
    if path.exists():
        summary = load_json(path)
        previous = None
        for tag in positions:
            mark = load_json(home/(tag+".recibo.json"))
            if (mark["contract"], mark["previous"], mark["sha"]) != (stamp, previous, sha(home/(tag+".json.gz"))):
                raise ValueError(f"cadena inválida en {home}")
            previous = mark["sha"]
        if (summary["contract"], summary["chain"]) != (stamp, previous):
            raise ValueError("el resumen pertenece a otro grupo")
        return path


def simulate(job):
    c, roster, registry = job
    home = c.home()
    unique, index = pack(roster)
    stamp = digest([registry, c.__dict__, [(t, g.to_dict(), b) for t, g, b in roster]])
    positions = [f"b{i}" for i in range(5)]
    with worker_lock(home/"grupo.lock"):
        existing = checked_summary(home, stamp, positions)
        if existing:
            return existing
        group = [nacer(g, c.birth()) for g, _ in unique]
        plastic = [p for _, p in unique]
        previous, blocks = None, []
        from birth80 import Child
        for pos, tag in enumerate(positions):
            starts = [digest(ch.sealed()) for ch in group]
            raw, previous = checkpoint(home, tag, stamp, previous, lambda: run_block(c, pos, group, plastic))
            assert raw["position"] == pos and raw["task"] == c.tasks()[pos]
            for item, expected in zip(raw["rows"], starts, strict=True):
                assert item["start"] == expected and digest(item["checkpoint"]) == item["end"]
            group = [Child.rehydrate(r["checkpoint"]) for r in raw["rows"]]
            blocks.append(compact(raw))
            if "ref/copia" in index:
                a, b = (raw["rows"][index["ref/"+k]] for k in ("fundador", "copia"))
                assert a["checkpoint"]["phenotype"] == b["checkpoint"]["phenotype"]
                assert all(a[k] == b[k] for k in ("practice", "exams", "events"))
        path = home/"resumen.json"
        commit(path, dict(contract=stamp, chain=previous, index=index, fields=FIELDS, world=c.__dict__,
                          logical=len(roster), unique=len(unique), active=plastic,
                          genes=[g.to_dict() for g, _ in unique],
                          metrics=[metrics(blocks, i) for i in range(len(group))]))
        return path


def parallel(fn, jobs, workers, label):
    result = []
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn, j) for j in jobs]
        for future in as_completed(futures):
            result.append(future.result())
            if len(result) % 96 == 0 or len(result) == len(futures):
                print(f"{label} · {len(result)}/{len(futures)}", flush=True)
    timer = OUT/(label+"_tiempo.json")
    if not timer.exists():
        commit(timer, dict(wall_s=time.perf_counter()-start, workers=workers))
    return sorted(result)


def seal(name, source, paths):
    return commit(OUT/(name+"_sellado.json"), dict(source=source, files={str(p.relative_to(OUT)):sha(p) for p in sorted(paths)}))


def validate_seal(name, source):
    path = OUT/(name+"_sellado.json")
    stamp = load_json(path)
    if stamp["source"] != source or any(sha(OUT/k) != v for k, v in stamp["files"].items()):
        raise ValueError(f"sello inválido en {path}")
    return sha(path)
