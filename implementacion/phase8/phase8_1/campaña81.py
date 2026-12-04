"""Punto de entrada de la comparación evolutiva con rivales estables."""
import argparse
import os
import time

from base72 import worker_lock
from diseno81 import OUT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("etapa", choices=("calibrar","evolucion","exterior","auditar","informe","verificar","todo"), default="todo", nargs="?")
    p.add_argument("--workers", type=int, default=min(12,os.cpu_count() or 1))
    a = p.parse_args()
    if a.workers < 1:
        p.error("workers debe ser positivo")
    with worker_lock(OUT/"campaña.lock"):
        if a.etapa in ("calibrar","todo"):
            from calibrar81 import calibrate
            calibrate(a.workers)
        if a.etapa in ("evolucion","todo"):
            from evolucion81 import evolve
            evolve(a.workers)
        if a.etapa in ("exterior","todo"):
            from exterior81 import evaluate_all
            evaluate_all(a.workers)
        if a.etapa in ("auditar","todo"):
            from auditar81 import audit
            audit()
        if a.etapa in ("informe","todo"):
            from informe81 import report
            report()
        if a.etapa in ("verificar","todo"):
            from informe81 import verify
            verify()


if __name__ == "__main__":
    main()
