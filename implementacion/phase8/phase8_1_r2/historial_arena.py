"""Relectura de las 1.536 vidas G3 de MorphoArena conservadas en R1."""
import numpy as np
from base72 import load_json, sha
from diseno81 import RUNS, SIZE, commit
from diseno_r1 import MAPS, STAGES, group_home
from diseno_arena import OUT, PREV, genes, tie
from medidas_arena import FEATURES, WEIGHT, by_lineage, features, independent_panels


def archive():
    from informe_r1 import verify
    verify()
    prior = load_json(PREV/"artifacts/cierre.json")["files"]
    rows = {}
    count = 0
    for stage in STAGES:
        scores,details,raw = [],[],[]
        for r in RUNS:
            panels = []
            for p in (0,1):
                worlds = []
                for i in range(MAPS):
                    for o in (0,1):
                        path = group_home(stage,p,r,i,"morpho",o)/"medidas.json"
                        if sha(path)!=prior[str(path.relative_to(PREV))]:
                            raise ValueError("resumen histórico incompatible")
                        s = load_json(path)
                        assert s["genome_ids"][SIZE:]==[g.genome_hash for g in genes(r)]
                        entries = s["entries"][SIZE:]
                        v = np.array([features(x["curves"],s["world"]["order"],x["retention"]) for x in entries])
                        assert np.allclose(v[:,-3],[x["auc"] for x in entries]) and np.allclose(v[:,:3]@WEIGHT,v[:,-3])
                        worlds.append(v)
                        count += len(v)
                panels.append(np.mean(worlds,axis=0))
            metrics,parents = independent_panels(*panels,[tie(f"archivo/{stage}/{p}",r) for p in (0,1)])
            scores.append(metrics)
            details.append(parents)
            raw.append(np.asarray(panels).tolist())
        stats = by_lineage(scores)
        old = load_json(PREV/"artifacts"/(stage+"_resultado.json"))["cohorts"]["3"]["recipes"]["cruzado16"]["rho_morpho"]
        assert np.allclose(stats["rho_global"]["runs"],old["runs"])
        rows[stage] = dict(stats=stats,parents=details,populations=raw)
    assert count==1536
    commit(OUT/"archivo.json",dict(source=sha(PREV/"artifacts/cierre.json"),lives=count,features=FEATURES,stages=rows))
    for stage,r in rows.items():
        s=r["stats"]
        print(stage,{k:round(s[k]["mean"],3) for k in ("rho_norte","rho_sur","rho_recoleccion","especializacion","perfil_menos_global")},flush=True)
