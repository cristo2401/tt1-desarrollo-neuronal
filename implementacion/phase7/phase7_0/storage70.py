"""Portable manifests, resumable paired batches and atomic durable output."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
from time import perf_counter, process_time
import numpy as np
from arena70 import Layout, VERSION, key
from matches70 import PAIRS, SEAT_FIELDS, GAME_FIELDS, play
from policies70 import NAMES
from neurodev_galaxy2.durability import fsync_directory, load_json, save_json, worker_lock

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
SIZES = {"desarrollo": 128, "principal": 2048, "replica": 2048}
BATCH = 128


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def named_inputs(paths):
    return {os.path.relpath(p, ROOT): sha(p) for p in sorted(paths)}


def seal(path, paths):
    actual = named_inputs(set(paths))
    if path.exists():
        if load_json(path)["files"] != actual:
            raise ValueError(f"los archivos difieren del sello {path}")
    else:
        save_json(path, {"files": actual}, exclusive=True)


def check(path):
    for name, digest in load_json(path)["files"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"contenido modificado: {name}")


def npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, prefix=".pending-") as f:
        tmp = Path(f.name)
        try:
            np.savez_compressed(f, **values)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)
    fsync_directory(path.parent)


def seeds_for(panel):
    return [key("mapa y calendario", panel, i) for i in range(SIZES[panel])]


def manifest():
    end = OUT / "particiones.json"
    epochs = {p: [f"{s:016x}" for s in seeds_for(p)] for p in SIZES}
    flat = sum(epochs.values(), [])
    if len(set(flat)) != len(flat):
        raise ValueError("colisión entre semillas")
    result = dict(version=VERSION, panels=epochs, roles={"desarrollo": "público", "principal": "calibración",
                  "replica": "calibración independiente"}, public_policies=list(NAMES),
                  reserved_namespaces=["TT1/7.1", "TT1/7.2", "TT1/8"], batch_size=BATCH,
                  instance="terrain and full resource timeline", seat_fields=SEAT_FIELDS, game_fields=GAME_FIELDS,
                  pairs=[[NAMES[a], NAMES[b]] for a, b in PAIRS])
    if not end.exists():
        save_json(end, result, exclusive=True)
    else:
        val = load_json(end)
        if val["panels"] != epochs or val["batch_size"] != BATCH or val["public_policies"] != list(NAMES):
            raise ValueError("partición incompatible")
    return end


def sim_version():
    sources = ["arena70.py", "policies70.py", "matches70.py", "storage70.py"]
    return hashlib.sha256("".join(sha(ROOT / s) for s in sources).encode()).hexdigest()[:16]


def block_path(panel, version, start):
    return OUT / "partidas" / version / panel / f"{start:04d}.npz"


def blocks(panel, version):
    return [block_path(panel, version, i) for i in range(0, SIZES[panel], BATCH)]


def layout_hashes(layout):
    result = []
    for j in range(layout.walls.shape[0]):
        h = hashlib.sha256()
        h.update(layout.walls[j].tobytes())
        h.update(layout.starts[j].astype("<i2").tobytes())
        h.update(layout.pulses[:, j].tobytes())
        result.append(h.hexdigest())
    return np.array(result, dtype="S64")


def simulate(job):
    panel, version, start, seeds = job
    path = block_path(panel, version, start)
    meta = path.with_suffix(".json")
    with worker_lock(path.with_suffix(".lock")):
        if meta.exists():
            if load_json(meta)["sha256"] != sha(path):
                raise ValueError("bloque modificado")
            return
        clock, cpu = perf_counter(), process_time()
        layout = Layout.seeded(seeds)
        actions, seats, games = [], [], []
        for a, b in PAIRS:
            legs = [play(layout, seeds, (NAMES[i], NAMES[j]), leg)
                    for leg, (i, j) in enumerate(((a, b), (b, a)))]
            for buffer, values in zip((actions, seats, games), zip(*legs, strict=True), strict=True):
                buffer.append(np.stack(values, axis=1))
        npz(path, seeds=np.array(seeds, dtype=np.uint64), layout_hashes=layout_hashes(layout),
            actions=np.stack(actions), seat_stats=np.stack(seats), game_stats=np.stack(games))
        save_json(meta, dict(panel=panel, start=start, n=len(seeds), version=version, sha256=sha(path),
                             wall_s=perf_counter() - clock, cpu_s=process_time() - cpu))


def parallel(fn, jobs, workers):
    if workers == 1 or len(jobs) == 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("fork")) as pool:
        return list(pool.map(fn, jobs, chunksize=1))


def play_panel(panel, version, workers, parents):
    public = load_json(OUT / "particiones.json")
    seeds = [int(v, 16) for v in public["panels"][panel]]
    home = OUT / "partidas" / version / panel
    end = home / "sello.json"
    if end.exists():
        check(end)
        return end
    for p in parents:
        check(p)
    jobs = [(panel, version, i, seeds[i:i + BATCH]) for i in range(0, len(seeds), BATCH)]
    start = perf_counter()
    parallel(simulate, jobs, workers)
    paths = blocks(panel, version)
    cost = home / "coste.json"
    save_json(cost, dict(wall_s=perf_counter() - start, workers=min(workers, len(paths)),
                        cpu_s=sum(load_json(p.with_suffix(".json"))["cpu_s"] for p in paths)))
    seal(end, [cost, OUT / "particiones.json", *parents, *paths, *(p.with_suffix(".json") for p in paths)])
    return end
