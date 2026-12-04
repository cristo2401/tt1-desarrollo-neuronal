"""Orden del estudio, campaña paralela reanudable y auditoría."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import secrets
import tempfile
from base72 import load_json, sha, worker_lock
from design_r2 import write_group
from diseno81 import commit
from analisis85 import analyse, report
from ensayo85 import HERE, OUT, family, read_family, register, run_job


def evaluate(workers):
    stamp = register()
    secret = OUT / "reserva.json"
    if not secret.exists():
        commit(secret,dict(registro=stamp,semilla=secrets.token_hex(32)))
    reserve = load_json(secret)
    assert reserve["registro"] == stamp
    seal = sha(secret)
    jobs = [(p,s,seal,reserve["semilla"]) for p in range(16) for s in (0,1)]
    (OUT/"familias").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_job,job) for job in jobs]
        for n,future in enumerate(as_completed(futures),1):
            future.result()
            if n%8==0:
                print(f"{n}/32 familias verificadas",flush=True)
    r = analyse(seal)
    replay = family(0,0,seal,reserve["semilla"])
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/"replay.json.gz"
        write_group(out,replay)
        expected = sha(OUT/"familias/r00-l0.json.gz")
        assert sha(out)==expected, "falló la reproducción de trayectorias y checkpoints"
    receipts = {f.name:sha(f) for f in sorted((OUT/"familias").glob("*.recibo.json"))}
    assert len(receipts)==32
    commit(OUT/"auditoria.json",dict(registro=stamp,reserva=seal,resultados=sha(OUT/"resultados.json"),
           recibos=receipts,reproduccion=expected,adultos=r["adults"],hijos=r["children"],partidas=r["practice"],
           controles="edad, pedigrí, expresión, inicio limpio, ambas cabezas, curvas, topología y repetición exacta"))
    report(r)
    paths = ("RESULTS.md","artifacts/desarrollo.png","artifacts/auditoria.json","artifacts/resultados.json")
    commit(OUT/"cierre.json",dict(files={name:sha(HERE/name) for name in paths},reserva=seal,registro=stamp))
    print(json.dumps(r["contrasts"],ensure_ascii=False),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("ejecutar","verificar","piloto"))
    ap.add_argument("--workers",type=int,default=16)
    args=ap.parse_args()
    if args.action=="piloto":
        # Namespace público distinto del banco reservado. Se comprueba funcionamiento, sin elegir recetas por resultado.
        row=family(0,0,"publico","PILOTO PUBLICO DE INTEGRIDAD")
        assert len(row["children"]["3"]["1"])==8
        print("Piloto público completo y evaluado")
        return
    OUT.mkdir(exist_ok=True)
    with worker_lock(OUT/"campana.lock"):
        if args.action=="ejecutar":
            evaluate(args.workers)
        else:
            prev=load_json(OUT/"cierre.json")
            assert prev["registro"]==register() and prev["reserva"]==sha(OUT/"reserva.json")
            for name,value in prev["files"].items():
                assert sha(HERE/name)==value
            audit=load_json(OUT/"auditoria.json")
            for name,value in audit["recibos"].items():
                assert sha(OUT/"familias"/name)==value
            for p in range(16):
                for side in (0,1):
                    read_family(p,side,prev["reserva"])
            print("Integridad verificada para 32 familias")
if __name__=="__main__":
    main()
