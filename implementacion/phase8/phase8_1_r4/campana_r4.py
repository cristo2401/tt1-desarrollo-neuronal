"""Etapas ejecutables, con linajes fijados antes de abrir los dos jueces públicos."""
import argparse
import os

from base72 import worker_lock
from diseno_r4 import OUT, register, registry
from seleccion_r4 import exterior, frozen_selection, selection
from retorno_r4 import archive
from estadistica_r4 import analyse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", nargs="?", default="todo",
                   choices=("registro","seleccion","exterior","archivo","analisis","auditar","informe","verificar","todo"))
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    args = p.parse_args()
    if args.workers < 1:
        p.error("se requiere al menos un trabajador")
    with worker_lock(OUT/"campaña.lock"):
        s = args.stage
        stamp = register() if s in ("registro","todo") else registry()
        if s in ("seleccion","todo"):
            selection(stamp, args.workers)
        if s in ("exterior","todo"):
            exterior(frozen_selection(stamp), args.workers)
        if s in ("archivo","todo"):
            archive(stamp, args.workers)
        if s in ("analisis","todo"):
            analyse(stamp, frozen_selection(stamp))
        if s in ("auditar","todo"):
            from auditoria_r4 import audit
            audit(stamp, args.workers)
        if s in ("informe","todo"):
            from informe_r4 import report
            report()
        if s in ("verificar","todo"):
            from informe_r4 import verify
            verify()


if __name__ == "__main__":
    main()
