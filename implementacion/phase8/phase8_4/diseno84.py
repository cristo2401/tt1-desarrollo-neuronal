"""Diseño público, sorteo de cohortes, asignación de mapas y custodia."""
from pathlib import Path
import numpy as np
from base72 import digest,load_json,sha
from birth80 import genome_for,policy_id
from design82 import OUT as OLD82, SIZE
from design_r3 import seed
from diseno81 import commit
from diseno_r4 import OUT as OLD81
from league82 import cohort as population82
from seleccion_r4 import cohort as population81

HERE=Path(__file__).resolve().parent
OUT=HERE/"artifacts"
ROOT=HERE.parents[1]
PREV=HERE.parent/"phase8_3_r4"/"artifacts/cierre.json"
RECEIPT=ROOT/"phase7/phase7_2/artifacts/reserva_m8.json"
VAULT=ROOT/"phase7/.reserva_juez/m8"
VERSION="TT1/8.4/G0-G3/v1"
CUTS=tuple(range(0,97,4))
RIVALS=("recolector","patrulla_N","patrulla_S","alternante")
MAIN=("g0","reciente","liga","fijo","donante","por_tasa")
OTHER=("origen81","curva","terminal","deriva")
AUX=("mem_g0","mem_g3")
ANCHOR=("fundador","congelado")
TAGS=MAIN+OTHER+ANCHOR+AUX
FILES=("PROTOCOLO.md","run.sh","diseno84.py","vida84.py","analisis84.py","campana84.py")
PUBLIC_SEEDS=[f"{seed(VERSION,'publico',i):032x}" for i in range(256)]


def key(*parts):
    return seed(VERSION,*parts)


def slots(p,side,source):
    return np.random.default_rng(key("plazas",p,side,source)).choice(SIZE,4,replace=False).tolist()


def roster():
    rows=[]
    for p in range(16):
        earlier={g:population81(p,g) for g in (0,2)}
        for side in (0,1):
            a=slots(p,side,"82")
            b=slots(p,0,"81")
            chosen={}
            for name in MAIN:
                pool=population82(p,"reciente" if name=="g0" else name,0 if name=="g0" else 3,side)
                chosen[name]=[pool[i].to_dict() for i in a]
            for name in OTHER:
                pool=earlier[0]["curva"] if name=="origen81" else earlier[2][name]
                chosen[name]=[pool[i].to_dict() for i in b]
            for tag in ANCHOR:
                chosen[tag]=[genome_for("fundador").to_dict()]
            chosen["mem_g0"]=[chosen["g0"][0]]
            chosen["mem_g3"]=[chosen["reciente"][0]]
            rows.append(dict(p=p,side=side,slots82=a,slots81=b,genes=chosen))
    return rows


def indices(p,side,exam):
    n,start,length=(64,128,16) if exam else (128,0,48)
    offset=key("mapas",p,side,exam)%n
    return [int(start+(offset+i)%n) for i in range(length)]


def scout_index(p,side,exam,i):
    return (224 if exam else 192)+(key("scout",p,side,exam)+i)%32


def plan():
    from informe_ocho import verify
    verify()
    commit(OUT/"cohortes.json",dict(rows=roster(),policy=policy_id(),prior82=sha(OLD82/"cierre.json"),
           prior81=sha(OLD81/"cierre.json")))
    return commit(OUT/"plan.json",dict(version=VERSION,prototype=sha(HERE/"PROTOCOLO.md"),
                  roster=sha(OUT/"cohortes.json"),previous=sha(PREV),receipt=sha(RECEIPT)))


def integrity():
    r=load_json(RECEIPT)
    assert (r["role"],r["seeds"])==("M8",256)
    assert sha(VAULT/"juego.py")==r["game_sha256"] and sha(VAULT/"semillas.json")==r["seeds_sha256"]
    return r


def registered():
    path=OUT/"registro.json"
    row=load_json(path)
    assert row["files"]=={f:sha(HERE/f) for f in FILES}
    assert row["plan"]==sha(OUT/"plan.json") and row["calibration"]==sha(OUT/"calibracion.json")
    assert load_json(OUT/"plan.json")["roster"]==sha(OUT/"cohortes.json")
    return sha(path)


def open_once():
    record=integrity()
    return commit(OUT/"apertura.json",dict(registry=registered(),receipt=sha(RECEIPT),game=record["game_sha256"],
                  seedbank=record["seeds_sha256"],allocation="0:128/128:192/192:224/224:256"))
