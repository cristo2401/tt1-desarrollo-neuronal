"""Estimandos exteriores. Cada diferencia aporta exactamente una observación por corrida."""
import numpy as np
from scipy.stats import rankdata, t as student

from base72 import load_json
from diseno81 import ARMS, BANKS, GENERATIONS, OUT, RUNS
from evolucion81 import generation_file


def paired(values):
    v=np.asarray(values,dtype=float)
    assert v.shape==(len(RUNS),)
    delta=float(student.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
    center=float(v.mean())
    return dict(mean=center,ci=[center-delta,center+delta],runs=v.tolist(),panels=[float(v[:3].mean()),float(v[3:].mean())],
                positives=int((v>0).sum()))


def reduce_profiles(rows):
    output={k:float(np.mean([r[k] for r in rows])) for k in ("auc","terminal","retention","arrival","returns","max_stored")}
    times=[v for r in rows for v in r["first_time"]]
    output.update(restricted_time=float(np.mean([96 if v is None else v for v in times])),
                  reached=float(np.mean([v is not None for v in times])),
                  curves=np.mean([r["curves"] for r in rows],axis=0).tolist(),
                  final=np.mean([r["final"] for r in rows],axis=0).tolist(),
                  seats=np.mean([r["seats"] for r in rows],axis=0).tolist(),
                  events={k:float(np.mean([r["events"].get(k,0) for r in rows])) for k in
                          ("legal","sensible_rango","sensible_neutral","reactivar","explorar","copia")})
    return output


def analysis():
    manifest=load_json(OUT/"exterior_sellado.json")
    catalogues=load_json(OUT/"registro_exterior.json")["catalogues"]
    db={}
    for name in manifest["files"]:
        summary=load_json(OUT/name)
        w=summary["world"]
        i=int(w["panel"].split("/")[2])
        mirror=int(w["panel"].split("/")[-1])
        for ident,row in zip(summary["ids"],summary["entries"],strict=True):
            k=(i,w["bank"],mirror,ident)
            assert k not in db
            db[k]=row

    founder_scores=[]
    runs=[]
    twins, common_births=0,0
    def combined(run,ids):
        by_bank={b:[db[run,b,m,k] for m in (0,1) for k in ids] for b in BANKS}
        return {**{b:reduce_profiles(rows) for b,rows in by_bank.items()},
                "ambos":reduce_profiles(by_bank["flechas"]+by_bank["morpho"])}
    for run, catalogue in enumerate(catalogues):
        fixed=catalogue["founder"]
        frozen=fixed.split("/")[0]+"/congelado"
        founder_scores.append(combined(run,[fixed]))
        result={}
        for subject in catalogue["subjects"]:
            ident=subject["id"]
            for b in BANKS:
                for m in (0,1):
                    r=db[run,b,m,ident]
                    f=db[run,b,m,frozen]
                    assert r["arrival"]==f["arrival"]
                    common_births+=1
                    if not subject["active"]:
                        assert (r["action_sha"],r["curves"],r["final"],r["events"])==(f["action_sha"],f["curves"],f["final"],{})
                        twins+=1
        for arm in ARMS:
            arm_rows=[]
            for g in range(GENERATIONS):
                rec=catalogue["refs"][f"{arm}/{g}"]
                origins=load_json(generation_file(run,arm,g))
                ids=rec["slots"]
                groups={"muestra":rec["sample"],"campeon":[rec["leader"]]}
                if g in (0,3):
                    groups["poblacion"]=list(range(8))
                row={label:combined(run,[ids[str(j)][0] for j in slots]) for label,slots in groups.items()}
                row["congelado"]=combined(run,[ids[str(rec["leader"])][1]])
                if "ablated" in rec:
                    row["margen_restituido"]=combined(run,[rec["ablated"]])
                rate=[.9*2**x["values"][25] for x in origins["genomes"]]
                margin=[20**x["values"][20] for x in origins["genomes"]]
                if g in (0,3):
                    # Diagnóstico descriptivo posterior al cierre. Se usan los ocho, incluidos los perdedores.
                    train = [m["auc"] for m in origins["metrics"]]
                    def scores_at_orders(orders):
                        return [float(np.mean([db[run,b,m,ids[str(j)][0]]["auc"] for b in BANKS for m in orders]))
                                for j in range(8)]
                    def rho(a,b):
                        x,y=rankdata(a),rankdata(b)
                        return float(np.corrcoef(x,y)[0,1]) if np.ptp(x) and np.ptp(y) else None
                    outside=scores_at_orders((0,1))
                    row["rank_diagnostic"]=dict(selection_vs_exterior=rho(train,outside),
                                                exterior_A_vs_B=rho(scores_at_orders((0,)),scores_at_orders((1,))),
                                                selected_minus_population=outside[rec["leader"]]-float(np.mean(outside)),
                                                selection_minus_exterior_champion=train[rec["leader"]]-outside[rec["leader"]])
                row["selection"]=dict(rate_mean=float(np.mean(rate)),margin_mean=float(np.mean(margin)),
                                      rate_champion=rate[rec["leader"]],margin_champion=margin[rec["leader"]],
                                      eligible=sum(r["eligible"] for r in origins["metrics"]),
                                      ineligible_parents=sum(not origins["metrics"][p]["eligible"] for p in origins["parents"]),
                                      score=float(origins["metrics"][rec["leader"]]["auc"]))
                arm_rows.append(row)
            result[arm]=arm_rows
        runs.append(result)
    def values(arm,g,role="poblacion",bank="ambos",metric="auc"):
        return np.array([run[arm][g][role][bank][metric] for run in runs])
    changes={}
    contrasts={}
    for bank in ("ambos",*BANKS):
        changes[bank]={a:paired(values(a,3,bank=bank)-values(a,0,bank=bank)) for a in ARMS}
        contrasts[bank]={}
        focal=changes[bank]["curva"]["runs"]
        for a in ARMS[1:]:
            contrasts[bank][a]=paired(np.asarray(focal)-changes[bank][a]["runs"])
    champions={a:paired(values("curva",3,"campeon")-values(a,3,"campeon")) for a in ARMS[1:]}
    ablation={b:paired(values("curva",3,"campeon",b)-values("curva",3,"margen_restituido",b)) for b in ("ambos",*BANKS)}
    v=contrasts["ambos"]["terminal"]
    passes=v["mean"]>=2 and min(v["panels"])>0 and v["ci"][0]>0
    return dict(runs=runs,fixed=founder_scores,changes=changes,contrasts=contrasts,champion_contrasts=champions,
                ablation=ablation,primary_met=bool(passes),unique_frozen_lives=twins,common_births=common_births)
