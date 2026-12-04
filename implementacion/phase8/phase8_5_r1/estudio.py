"""Reserva prospectiva, aleatorización, registros de intervención y reproducción completa."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import secrets
import tempfile

import numpy as np
from base72 import load_json, sha, worker_lock
from design_r2 import read_group, write_group
from design_r3 import seed
from diseno81 import commit
from desarrollo85 import Life
from ensayo85 import genomes
from neurodev_phase4.genome.representation import TypedGenome
from patrones import Patterns
from relevo85 import BLOCK, Relay

HERE=Path(__file__).resolve().parent
OUT=HERE/"artifacts"
PRIOR=HERE.parent/"phase8_5"
ORDER=(0,1,0,2,1,2,1,2,0,1)
ARMS=("conservar","rama","desuso","atribucion","pareado")


def key(*parts):
    return seed("8.5-R1/poda-patrones",*parts)


def preregister():
    import desarrollo85, relevo85, ensayo85, learner71, banks80
    from birth80 import policy_id
    old=load_json(PRIOR/"artifacts"/"registro.json")
    for name,h in old["files"].items():
        assert sha(PRIOR/name)==h
    cohort={f"{p}-{s}":genomes(p,s,3)[2].to_dict() for p in range(16) for s in (0,1)}
    for k,v in cohort.items():
        assert v["genome_hash"]==old["genomes"][k+"-3"][2]["genome_hash"]
    files={n:sha(HERE/n) for n in ("patrones.py","estudio.py","resumen.py","test_poda.py","PROTOCOLO.md","run.sh","arranque.py")}
    deps={m.__name__:sha(Path(m.__file__)) for m in (desarrollo85,relevo85,ensayo85,learner71,banks80)}
    return commit(OUT/"registro.json",dict(files=files,deps=deps,prev=sha(PRIOR/"artifacts"/"cierre.json"),
                                          genes=cohort,policy=policy_id()))


def coefficients(life):
    return life.geometry()["total"]-(life.erased_count() if isinstance(life,Patterns) else 0)


def run_world(p,side,variant,salt,g):
    arena=Relay(key(salt,"mundo",p,side,variant),variant)
    stream=np.random.default_rng(key(salt,"practica",p,side,variant))
    birth=key("vida",p,side,variant)
    lives={k:(Life(g,"sin_poda" if k=="conservar" else "mutante",birth) if k in ARMS[:2]
              else Patterns(g,birth,k,key(salt,"patrones",p,side,variant,k))) for k in ARMS}
    logs={k:dict(exams=[arena.scores(c)],events=[],rehab=[],logical_sum=0,allocated_sum=0) for k,c in lives.items()}
    for k,c in lives.items():
        assert np.allclose(logs[k]["exams"][0],25.) and c.m.age==0 and not c.m.memory
    for i in range(len(ORDER)*BLOCK):
        task=ORDER[i//BLOCK]
        draw=arena.draw(stream,task)
        paired=None
        for name,life in lives.items():
            record=logs[name]
            life.begin(draw[0])
            tr=arena.practice(life,task,draw)
            src=life.m.body.heads[0].routes[int(tr["tag"][0])]
            if isinstance(life,Patterns):
                erased,partial=life.observe_trace(tr)
                if erased or partial:
                    record["rehab"].append([i+1,src,erased,partial])
            life.update(tr)
            if (i+1)%16==0:
                pre=arena.scores(life)
                ops=life.review(tr)
                if ops:
                    record["events"].append(dict(age=i+1,ops=ops,pre=pre,post=arena.scores(life)))
                if isinstance(life,Patterns):
                    dec=life.matched(paired) if name=="pareado" else life.decide(src)
                    if name=="atribucion":
                        paired=dec
                    if dec:
                        pre=arena.scores(life)
                        op,source,feature,estimate=dec
                        prior=[float(h.live[source][feature]) for h in life.m.body.heads]
                        life.intervene(dec)
                        post=[float(h.live[source][feature]) for h in life.m.body.heads]
                        record["events"].append(dict(age=i+1,ops=[[op,source,feature]],pre=pre,post=arena.scores(life),
                                           weights=[prior,post],estimate=estimate))
            if i+1==3*BLOCK:
                # Sólo el evaluador conoce qué firmas pertenecen a A.
                route_tags=[life.model(cue)["tags"][0] for cue in arena.cues[0]]
                record["routes_exit_a"]=[life.m.body.heads[0].routes[int(tag)] for tag in route_tags]
            if (i+1)%4==0:
                record["exams"].append(arena.scores(life))
            record["allocated_sum"]+=life.geometry()["total"]
            record["logical_sum"]+=coefficients(life)
    for name,life in lives.items():
        assert life.m.age==480
        logs[name]["terminal"]=life.state()
        if isinstance(life,Patterns):
            logs[name]["extra"]=dict(pending=life.pending,erased={k:sorted(v) for k,v in life.erased.items()},
                veto=dict(life.veto),memory={s:len(v) for s,v in life.memory.rows.items()})
    return dict(p=p,side=side,variant=variant,gene=g.genome_hash,arms=logs)


def job(args):
    p,s,stamp,salt,rec=args
    g=TypedGenome.from_dict(rec)
    f=OUT/"mundos"/f"l{p:02}-{s}.json.gz"
    receipt=f.with_suffix(".recibo.json")
    if receipt.exists():
        assert load_json(receipt)==dict(stamp=stamp,sha=sha(f))
    else:
        write_group(f,[run_world(p,s,v,salt,g) for v in (0,1)])
        commit(receipt,dict(stamp=stamp,sha=sha(f)))
    return f.name


def main():
    from resumen import analyse, write_report
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("piloto","ejecutar","verificar"))
    ap.add_argument("--workers",type=int,default=16)
    args=ap.parse_args()
    if args.action=="piloto":
        run_world(0,0,0,"publico-piloto",genomes(0,0,3)[2])
        print("Piloto público completado")
        return
    OUT.mkdir(exist_ok=True)
    with worker_lock(OUT/"campana.lock"):
        reg=preregister()
        path=OUT/"reserva.json"
        if not path.exists() and args.action=="ejecutar":
            commit(path,dict(reg=reg,salt=secrets.token_hex(32)))
        held=load_json(path)
        assert held["reg"]==reg
        stamp=sha(path)
        genes=load_json(OUT/"registro.json")["genes"]
        jobs=[(p,s,stamp,held["salt"],genes[f"{p}-{s}"]) for p in range(16) for s in (0,1)]
        if args.action=="ejecutar":
            (OUT/"mundos").mkdir(exist_ok=True)
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for n,_ in enumerate(ex.map(job,jobs),1):
                    if n%8==0:
                        print(f"{n}/32 pares de mundos",flush=True)
        data=[]
        receipts={}
        for p,s,_,_,genome in jobs:
            f=OUT/"mundos"/f"l{p:02}-{s}.json.gz"
            receipts[f.name]=sha(f)
            assert load_json(f.with_suffix(".recibo.json"))==dict(stamp=stamp,sha=receipts[f.name])
            for row,v in zip(read_group(f),(0,1),strict=True):
                assert (row["p"],row["side"],row["variant"],row["gene"])==(p,s,v,genome["genome_hash"])
                data.append(row)
        summary=analyse(data)
        if args.action=="verificar":
            assert load_json(OUT/"resultados.json")==summary
            seal=load_json(OUT/"cierre.json")
            assert seal["mundos"]==receipts and seal["registro"]==reg and seal["reserva"]==stamp
            assert all(sha(HERE/k)==v for k,v in seal["files"].items())
        else:
            with tempfile.TemporaryDirectory() as tmp:
                f=Path(tmp)/"replay.gz"
                g=TypedGenome.from_dict(genes["0-0"])
                write_group(f,[run_world(0,0,v,held["salt"],g) for v in (0,1)])
                assert sha(f)==receipts["l00-0.json.gz"]
            commit(OUT/"resultados.json",summary)
            write_report(summary,HERE/"RESULTS.md")
            commit(OUT/"cierre.json",dict(registro=reg,reserva=stamp,mundos=receipts,replay=receipts["l00-0.json.gz"],
                files={n:sha(HERE/n) for n in ("RESULTS.md","artifacts/resultados.json")}))
        print("64 mundos y 320 vidas verificadas")

if __name__=="__main__":
    main()
