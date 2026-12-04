"""Campaña R2 en Mamba. Entrenamiento y recuperación usan procesos separados."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import secrets
import sys

HERE = Path(__file__).resolve().parent
R1 = HERE.parent / "phase8_5_r1"
sys.path[:0] = [str(R1), str(HERE.parent / "phase8_5")]
from analisis import assess, figure, write_report
from base72 import load_json, sha, worker_lock
from design_r2 import read_group, write_group
from diseno81 import commit
from vidas import GAPS, OUT, TypedGenome, resume, run_life, witness_path, world_id

WORLDS = list(product(range(16), range(2), range(2)))
REGISTERED = ("PROTOCOLO.md","vidas.py","analisis.py","campana.py","run.sh")


def register():
    source=load_json(R1/"artifacts/registro.json")
    prev=load_json(R1/"artifacts/cierre.json")
    assert sha(R1/"artifacts/registro.json")==prev["registro"]
    assert all(sha(R1/file)==expected for file,expected in source["files"].items())
    assert all(sha(R1/file)==expected for file,expected in prev["files"].items())
    import desarrollo85, relevo85, aprendiz_arena, birth80, learner71
    deps={m.__name__:sha(Path(m.__file__)) for m in (desarrollo85,relevo85,aprendiz_arena,birth80,learner71)}
    assert source["policy"]==birth80.policy_id()
    for m in ("desarrollo85","relevo85","learner71"):
        assert deps[m]==source["deps"][m]
    files={f:sha(HERE/f) for f in REGISTERED}
    return commit(OUT/"registro.json",dict(files=files,dependencies=deps,previous=sha(R1/"artifacts/cierre.json"),
                  policy=source["policy"],genomes={k:g["genome_hash"] for k,g in source["genes"].items()}))


def paths(world):
    base = OUT/"mundos"/world_id(world)
    return base.with_suffix(".json.gz"),base.with_suffix(".recibo.json")


def validate(world,stamp):
    data,receipt=paths(world)
    doc=load_json(receipt)
    assert doc==dict(stamp=stamp,world=list(world),data=sha(data),checkpoint=sha(witness_path(world)))
    return data


def train(args):
    w,salt,stamp,record=args
    data,receipt=paths(w)
    if receipt.exists():
        validate(w,stamp)
        return
    gene=TypedGenome.from_dict(record)
    lives=[run_life(w,salt,gene,g,witness_path(w) if g==max(GAPS) else None,stamp) for g in GAPS]
    write_group(data,dict(stamp=stamp,world=list(w),gene=gene.genome_hash,lives=lives))
    commit(receipt,dict(stamp=stamp,world=list(w),data=sha(data),checkpoint=sha(witness_path(w))))


def continue_world(args):
    w,_,stamp,_=args
    data=read_group(validate(w,stamp))
    return resume(w,witness_path(w),data["lives"][-1],stamp)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("piloto","entrenar","reanudar","verificar"))
    parser.add_argument("--workers",type=int,default=16)
    args=parser.parse_args()
    source=load_json(R1/"artifacts/registro.json")["genes"]
    if args.action=="piloto":
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            w=(0,0,0)
            f=Path(tmp)/"estado.json"
            gene=TypedGenome.from_dict(source["0-0"])
            lives=[run_life(w,"piloto-publico",gene,g,f if g==max(GAPS) else None,"piloto") for g in GAPS]
            result=resume(w,f,lives[-1],"piloto")
            assert lives[0]["arms"]["atribucion"]["prefix"]["192"]==lives[-1]["arms"]["atribucion"]["prefix"]["192"]
            print("Piloto público verificado",result)
        return
    OUT.mkdir(exist_ok=True)
    with worker_lock(OUT/"campana.lock"):
        reg=register()
        reserve=OUT/"reserva.json"
        if args.action=="entrenar" and not reserve.exists():
            commit(reserve,dict(reg=reg,salt=secrets.token_hex(32)))
        hold=load_json(reserve)
        assert hold["reg"]==reg
        stamp=sha(reserve)
        jobs=[(w,hold["salt"],stamp,source[f"{w[0]}-{w[1]}"]) for w in WORLDS]
        if args.action=="entrenar":
            (OUT/"mundos").mkdir(exist_ok=True)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for i,_ in enumerate(pool.map(train,jobs),1):
                    if i%16==0:
                        print(f"{i}/64 mundos con recibo",flush=True)
            return
        runs=[read_group(validate(w,stamp)) for w in WORLDS]
        assert all(r["world"]==list(w) and r["stamp"]==stamp and
                   r["gene"]==source[f"{w[0]}-{w[1]}"]["genome_hash"] for w,r in zip(WORLDS,runs,strict=True))
        result=assess(runs)
        nums=OUT/"resultados.json"
        audit=OUT/"continuidad.json"
        if args.action=="reanudar":
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                checks=list(pool.map(continue_world,jobs))
            commit(audit,dict(stamp=stamp,checks=checks))
            commit(nums,result)
            figure(runs,OUT/"retencion.png")
            write_report(result,checks,HERE/"RESULTS.md")
            commit(OUT/"cierre.json",dict(stamp=stamp,files={f:sha(HERE/f) for f in
                ("RESULTS.md","artifacts/resultados.json","artifacts/continuidad.json","artifacts/retencion.png")},
                receipts={world_id(w):sha(paths(w)[1]) for w in WORLDS}))
        else:
            seal=load_json(OUT/"cierre.json")
            assert seal["stamp"]==stamp and all(sha(HERE/f)==h for f,h in seal["files"].items())
            assert seal["receipts"]=={world_id(w):sha(paths(w)[1]) for w in WORLDS}
            assert result==load_json(nums)
        print("Resultados verificados para 64 mundos, tres calendarios y cuatro hermanos.")

if __name__=="__main__":
    main()
