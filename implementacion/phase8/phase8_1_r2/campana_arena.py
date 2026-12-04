import argparse
import os
from base72 import load_json, sha, worker_lock
from diseno_arena import OUT, register


def main():
    p = argparse.ArgumentParser()
    stages = ("archivo","diagnostico","confirmar","auditar","informe","verificar","todo")
    p.add_argument("stage",choices=stages,default="todo",nargs="?")
    p.add_argument("--workers",type=int,default=min(12,os.cpu_count() or 1))
    a = p.parse_args()
    if a.workers<1:
        p.error("se necesita al menos un trabajador")
    with worker_lock(OUT/"campaña.lock"):
        if a.stage in ("archivo","todo"):
            from historial_arena import archive
            archive()
        if a.stage in ("diagnostico","todo"):
            from simular_arena import simulate
            from efectos_arena import diagnose
            simulate("diagnostico",register(),a.workers)
            diagnose()
        if a.stage in ("confirmar","todo"):
            from simular_arena import simulate
            from efectos_arena import confirm
            stamp = register()
            diag = load_json(OUT/"diagnostico_resultado.json")
            if diag["registry"]!=stamp or diag["panel"]!=sha(OUT/"diagnostico_sellado.json"):
                raise ValueError("falta el diagnóstico fijado")
            for name in ("confirmacion_0","confirmacion_1"):
                simulate(name,sha(OUT/"diagnostico_resultado.json"),a.workers)
            confirm()
        if a.stage in ("auditar","todo"):
            from auditar_arena import audit
            audit(a.workers)
        if a.stage in ("informe","todo"):
            from informe_arena import report
            report()
        if a.stage in ("verificar","todo"):
            from informe_arena import verify
            verify()


if __name__=="__main__":
    main()
