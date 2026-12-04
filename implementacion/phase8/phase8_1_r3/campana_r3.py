"""Entrada reanudable con separación entre desarrollo y confirmación de 8.1-R3."""
import argparse
import os

from base72 import load_json, sha, worker_lock
from diseno_r3 import CONFIRM, OUT, register


def main():
    parser=argparse.ArgumentParser()
    stages=("mecanismos","desarrollo","confirmar","auditar","informe","verificar","todo")
    parser.add_argument("stage",choices=stages,nargs="?",default="todo")
    parser.add_argument("--workers",type=int,default=min(12,os.cpu_count() or 1))
    args=parser.parse_args()
    if args.workers<1:
        parser.error("se necesita al menos un trabajador")
    with worker_lock(OUT/"campaña.lock"):
        if args.stage in ("mecanismos","desarrollo","confirmar","todo"):
            registry=register()
        if args.stage in ("mecanismos","todo"):
            from mecanismos_r3 import assess
            assess(registry)
        if args.stage in ("desarrollo","todo"):
            from simulacion_r3 import simulate
            from analisis_r3 import freeze_development
            if load_json(OUT/"mecanismos.json")["registry"]!=registry:
                raise ValueError("controles físicos de otro protocolo")
            simulate("desarrollo",sha(OUT/"mecanismos.json"),args.workers)
            freeze_development()
        if args.stage in ("confirmar","todo"):
            from simulacion_r3 import simulate
            from analisis_r3 import confirmation
            choice=load_json(OUT/"eleccion.json")
            if choice["seal"]!=sha(OUT/"desarrollo_sellado.json") or choice["mechanisms"]!=sha(OUT/"mecanismos.json"):
                raise ValueError("desarrollo incompatible con la elección de dosis")
            for name in CONFIRM:
                simulate(name,sha(OUT/"eleccion.json"),args.workers)
            confirmation()
        if args.stage in ("auditar","todo"):
            from auditoria_r3 import audit
            audit(args.workers)
        if args.stage in ("informe","todo"):
            from informe_r3 import report
            report()
        if args.stage in ("verificar","todo"):
            from informe_r3 import verify
            verify()


if __name__=="__main__":
    main()
