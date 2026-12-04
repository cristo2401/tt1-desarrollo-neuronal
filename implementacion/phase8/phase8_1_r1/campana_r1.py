"""Entrada del piloto R1. El examen de confirmación se abre después del sello de la receta."""
import argparse
import os

from base72 import load_json, sha, worker_lock
from diseno_r1 import OUT, register
from banco_r1 import run_stage
from fiabilidad_r1 import decision, freeze_choice


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("todo","desarrollo","confirmar","competir","auditar","informe","verificar"),nargs="?",default="todo")
    parser.add_argument("--workers",type=int,default=min(12,os.cpu_count() or 1))
    a=parser.parse_args()
    if a.workers<1:
        parser.error("se necesita al menos un trabajador")
    with worker_lock(OUT/"campaña.lock"):
        if a.stage in ("desarrollo","todo"):
            stamp=register()
            run_stage("desarrollo",stamp,a.workers)
            freeze_choice()
        if a.stage in ("confirmar","todo"):
            register()
            chosen=load_json(OUT/"eleccion.json")
            if chosen["upstream"]!=sha(OUT/"desarrollo_resultado.json"):
                raise ValueError("falta el cierre independiente de desarrollo")
            run_stage("confirmacion",sha(OUT/"eleccion.json"),a.workers)
            decision()
        if a.stage in ("competir","todo"):
            verdict=load_json(OUT/"decision.json")
            if verdict["repeat_evolution"]:
                from competicion_r1 import compete
                compete(a.workers)
            else:
                print("La regla registrada cierra R1 tras medir el instrumento.",flush=True)
        if a.stage in ("auditar","todo"):
            from auditoria_r1 import audit
            audit(a.workers)
        if a.stage in ("informe","todo"):
            from informe_r1 import report
            report()
        if a.stage in ("verificar","todo"):
            from informe_r1 import verify
            verify()


if __name__=="__main__":
    main()
