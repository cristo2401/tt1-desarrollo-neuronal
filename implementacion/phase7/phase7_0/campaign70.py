"""Entry point for development, prospectively frozen calibration and independent verification."""
import argparse
from pathlib import Path
import platform
import sys
import numpy as np
from arena70 import VERSION
from policies70 import NAMES
from storage70 import ROOT, OUT, SIZES, manifest, sim_version, play_panel, seal, check, load_json, save_json, worker_lock
from stats70 import analyze


def development(workers):
    split = manifest()
    version = sim_version()
    home = OUT / "partidas" / version
    design = home / "diseno_desarrollo.json"
    seal(design, [split, *(ROOT/s for s in ("arena70.py", "matches70.py", "policies70.py", "storage70.py", "stats70.py", "PROTOCOL.md"))])
    tr = play_panel("desarrollo", version, workers, [design])
    f = analyze("desarrollo", version, tr)
    return f


def freeze(workers):
    public = development(workers)
    version = sim_version()
    parent = public.parent/"resultados_sello.json"
    check(parent)
    read = load_json(public)
    if not all(read["decisions"].values()):
        raise RuntimeError(f"Revisar el piloto público antes de confirmar: {read['decisions']}")
    if not (OUT/"tecnica_sello.json").exists():
        from audit70 import technical
        technical()
    check(OUT/"tecnica_sello.json")
    f = OUT/"registro.json"
    if not f.exists():
        save_json(f, dict(simulation=version, arena=VERSION, maps=SIZES, policies=list(NAMES),
                          runtime=platform.python_version(), numpy=np.__version__, executable=sys.executable,
                          heldout_outputs_at_registration=sum(len(list((OUT/"partidas"/version/p).glob("*.npz")))
                                                             for p in ("principal","replica"))), exclusive=True)
    entry = load_json(f)
    if entry["simulation"] != version or entry["heldout_outputs_at_registration"] != 0:
        raise RuntimeError("Registro confirmatorio incompatible")
    from context70 import register
    context = register(version)
    end = OUT/"registro_sello.json"
    seal(end, [f, parent, context, OUT/"particiones.json", OUT/"tecnica_sello.json", *(ROOT/s for s in
               ("PROTOCOL.md","run.sh","campaign70.py","arena70.py","policies70.py","matches70.py",
                "storage70.py","stats70.py","audit70.py","test70.py"))])
    return end


def calibrate(workers):
    frozen = freeze(workers)
    version = sim_version()
    for p in ("principal", "replica"):
        traces = play_panel(p, version, workers, [frozen])
        analyze(p, version, traces)
        print(p, SIZES[p], "escenarios completos", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("all", "development", "technical", "freeze", "calibrate", "audit", "report", "verify"),
                        nargs="?", default="all")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers debe ser positivo")
    with worker_lock(OUT/".campaña.lock"):
        if args.stage == "development":
            print(development(args.workers))
        elif args.stage == "technical":
            from audit70 import technical
            technical()
        elif args.stage == "freeze":
            print(freeze(args.workers))
        elif args.stage == "verify":
            from audit70 import verify
            verify()
        else:
            if args.stage in ("all", "calibrate"):
                calibrate(args.workers)
            if args.stage in ("all", "audit"):
                from audit70 import audit
                audit(args.workers)
            if args.stage in ("all", "report"):
                from report70 import deliver
                deliver()


if __name__ == "__main__":
    main()
