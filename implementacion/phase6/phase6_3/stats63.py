"""Frozen paired eligibility, power calculation, endpoints, anatomy and resource accounting."""
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from scipy.stats import t as student_t
from base63 import OUT,PILOT,PANELS,ROOT,rng,unit
from calendar63 import ARMS,TYPES
from campaign_r8 import seal
from common53 import check
from experiment import sha
from neurodev_galaxy2.durability import load_json,save_json
from sensors53 import DOMAINS

ID={s:i for i,s in enumerate(ARMS)}
COMPARISONS=(("gradual","constante"),("gradual","repartido"),("gradual","autonomo"),("constante","autonomo"),
             ("repartido","autonomo"),("intermitente","repartido"),("gradual","intermitente"),("tardio","gradual"),
             ("autonomo","aleatorio"))
MAIN=("gradual","constante")
MATCHED=("gradual","repartido")

def life_rows(panel,life):
    tp,ap,sp=(unit(s,panel,life) for s in ("teaching","autonomy","scores"))
    t,a,s=(load_json(path) for path in (tp,ap,sp))
    assert t["sha"]==s["training_sha"] and a["sha"]==s["autonomy_sha"] and s["sha"]==sha(sp.with_suffix(".npz"))
    with np.load(sp.with_suffix(".npz"),allow_pickle=False) as f:
        world,cv,d,fresh,after=(f[q] for q in ("world","curve","novel","scratch","after"))
    with np.load(tp.with_suffix(".npz"),allow_pickle=False) as f:
        order=f["order"];queries=(f["query"]>=0).sum((2,3,4))
    rows=[]
    for j,c in enumerate(t["cases"]):
        k=c["k"];other=np.delete(world[j],k,axis=-1)
        body=defaultdict(list)
        for ai,arm in enumerate(a["cases"][j]["arms"]):
            for prefix,events in (("lesson",c["events"][ai]),("interference",arm["events"])):
                choices=[ev["plan"]["action"] for ev in events]
                for op in ("grow","reuse","wake"):
                    body[prefix+"_"+op].append(sum(act["op"]==op for act in choices))
                for op in ("park","prune"):
                    body[prefix+"_"+op].append(sum(act["victim"]>=0 and act["remove"]==op for act in choices))
            initial,final=arm["initial"],arm["events"][-1]
            body["retained_A"].append(int(arm["same"]))
            body["changed_prior_routes"].append(sum(final["routes"].get(tag)!=branch for tag,branch in initial["routes"].items()))
            for op in ("active","total"):
                body[op+"_immediate"].append(initial[op]);body[op+"_delayed"].append(final[op])
            for u,ev in enumerate(arm["novel_events"]):
                body["novel_grow_"+str(u)].append(int(ev["plan"]["action"]["op"]=="grow"))
        rows.append(dict(life=life,k=k,cap=c["cap"],status=c["status"],donor=c["assignment"]["random"],
                 A=world[j,:,:,k],others=other.mean(-1),worst=other.min(-1),curve=cv[j],D=d[j],fresh=fresh[j],
                 A_after_D=after[j,:,:,k],others_after_D=np.delete(after[j],k,axis=-1).mean(-1),
                 body={key:np.array(v) for key,v in body.items()},queries=queries[j],
                 different_steps=int(np.any(order[j,ID["gradual"]]!=order[j,ID["repartido"]],axis=(1,2)).sum())))
    return rows,t,a

def by_life(rows,fn,both=True):
    bag=defaultdict(lambda:defaultdict(list))
    for c in rows:
        val=fn(c)
        if val is not None and np.isfinite(val):bag[c["life"]][c["status"]].append(float(val))
    return np.array([np.mean([np.mean(v) for v in s.values()]) for _,s in sorted(bag.items()) if not both or len(s)==len(TYPES)])

@lru_cache(maxsize=None)
def draws(n):
    return rng("paired bootstrap",n).integers(n,size=(10000,n))

def estimate(rows,fn,both=True):
    x=by_life(rows,fn,both)
    if len(x)==0:return dict(n=0,mean=None,ci=None)
    return dict(n=len(x),mean=float(x.mean()),ci=np.quantile(x[draws(len(x))].mean(axis=1),(.025,.975)).tolist())

def diff(c,pair,m="A",t=-1):
    a,b=(ID[s] for s in pair)
    return c[m][a,t]-c[m][b,t]

def allocate():
    dest=OUT/"allocation_seal.json"
    if dest.exists():check(dest);return
    check(OUT/"pilot_scores.json")
    rows=[]
    for i in range(8):rows.extend(life_rows(PILOT,i)[0])
    series=[by_life(rows,lambda c,p=p:diff(c,p)) for p in (MAIN,MATCHED)]
    if any(len(v)<2 for v in series):raise RuntimeError("Not enough independent pilot lesions")
    sd=[float(x.std(ddof=1)) for x in series]
    sigma=max(.04,*sd);powers={}
    for n in (24,32,40,48,64,80):
        sim=rng("power",n).normal(.02,sigma,size=(15000,n))
        powers[str(n)]=float((sim.mean(1)>student_t.ppf(.975,n-1)*sim.std(1,ddof=1)/np.sqrt(n)).mean())
    n=next((int(k) for k,v in powers.items() if v>=.8),80)
    f=OUT/"allocation.json"
    save_json(f,dict(n=n,sd_pilot=sd,sd_simulation=sigma,powers=powers,ceiling=n==80 and powers["80"]<.8,
                     pilot_lives=len(series[0]),pilot_cases=len(rows),pilot_primary=estimate(rows,lambda c:diff(c,MAIN)),
                     pilot_equal_dose=estimate(rows,lambda c:diff(c,MATCHED))))
    seal(dest,[f,ROOT/"PROTOCOL.md",ROOT/"stats63.py",OUT/"pilot_scores.json"])
    print("Tamaño congelado:",n,"vidas por panel.",flush=True)

def panel_results(panel,n):
    rows=[];population=[];meta=[];cost=Counter()
    for i in range(n):
        block,t,a=life_rows(panel,i)
        rows.extend(block);population.extend(t["examined"]);meta.append(t)
        cost["teaching_cpu_s"]+=t["cpu_s"];cost["autonomy_cpu_s"]+=a["cpu_s"]
        for donors in t["donors"]:
            for v in donors:
                cost["teacher_training_examples"]+=768;cost["teacher_support_examples"]+=32
                cost["qualification_queries"]+=v["n_qual"];cost["matching_queries"]+=v["n_match"]
    def arm_summary(group,arm,both=True):
        a=ID[arm]
        return {m:[estimate(group,lambda c,t=t,m=m:c[m][a,t],both) for t in range(5)] for m in ("A","others","worst")}
    def paired(group,pair,both=True):
        return {m:[estimate(group,lambda c,t=t,m=m:diff(c,pair,m,t),both) for t in range(5)] for m in ("A","others","worst")}
    contrasts={a+"-"+b:paired(rows,(a,b)) for a,b in COMPARISONS}
    absolute={arm:arm_summary(rows,arm) for arm in ARMS}
    course={a:[estimate(rows,lambda c,t=t:c["curve"][ID[a],t]) for t in range(7)] for a in ARMS}
    # Stable arm indices in all nested calls, computed immediately in each comprehension.
    novel={}
    for u,name in enumerate(("cercana","distante")):
        absolute_d={arm:[estimate(rows,lambda c,t=t,a=ID[arm]:c["D"][a,u,t]) for t in range(6)] for arm in ARMS}
        absolute_d["nuevo_desde_cero"]=[estimate(rows,lambda c,t=t:c["fresh"][u,t]) for t in range(6)]
        nd={}
        for pair in (MAIN,MATCHED,("gradual","autonomo"),("constante","autonomo")):
            x,y=(ID[v] for v in pair)
            nd["-".join(pair)]=[estimate(rows,lambda c,t=t:c["D"][x,u,t]-c["D"][y,u,t]) for t in range(6)]
        nd["gradual-desde_cero"]=[estimate(rows,lambda c,t=t:c["D"][ID["gradual"],u,t]-c["fresh"][u,t]) for t in range(6)]
        carry={arm:{m:estimate(rows,lambda c,m=m,j=ID[arm]:c[m][j,u]) for m in ("A_after_D","others_after_D")} for arm in ARMS}
        novel[name]=dict(absoluto=absolute_d,contrastes=nd,retencion_tras_D=carry)
    body={}
    for key in rows[0]["body"]:
        body[key]={arm:estimate(rows,lambda c,j=ID[arm]:c["body"][key][j]) for arm in ARMS}
        for pair in (MAIN,MATCHED):
            x,y=(ID[s] for s in pair)
            body[key]["-".join(pair)]=estimate(rows,lambda c:c["body"][key][x]-c["body"][key][y])
    has=[c for c in rows if c["donor"] is not None]
    def subset(group,both=False):
        return dict(cases=len(group),mentor=sum(c["donor"] is not None for c in group),
                    primary=estimate(group,lambda c:diff(c,MAIN),both),same_dose=estimate(group,lambda c:diff(c,MATCHED),both),
                    versus_self=estimate(group,lambda c:diff(c,("gradual","autonomo")),both))
    sub={"con_profesor":subset(has,True)}
    sub.update({s:subset([c for c in rows if c["status"]==s]) for s in TYPES})
    sub.update({d:subset([c for c in rows if c["k"]==k]) for k,d in enumerate(DOMAINS)})
    sub.update({f"capacidad_{cap}":subset([c for c in rows if c["cap"]==cap],True) for cap in (1,2)})
    queries={s:dict(total=int(sum(c["queries"][ID[s]] for c in rows)),
                    media_por_oferta=float(np.mean([c["queries"][ID[s]] for c in rows])),
                    por_caso_con_mentor=sorted(set(int(c["queries"][ID[s]]) for c in has))) for s in ARMS}
    return dict(contrastes=contrasts,absoluto=absolute,curso=course,D=novel,anatomia=body,subgrupos=sub,consultas=queries,
            cobertura=dict(vidas=n,casos=len(rows),nuevos=sum(c["status"]=="nuevo" for c in rows),
                           lesionados=sum(c["status"]=="lesionado" for c in rows),
                           intentos_lesion=sum(c["status"]=="lesionado" for c in population),mentor=len(has),sin_mentor=len(rows)-len(has),
                           pasos_distintos_gradual_repartido=sum(c["different_steps"] for c in has),pasos_con_profesor=len(has)*6),
            coste=dict(cost))

def decisions(r):
    main=r["contrastes"]["gradual-constante"]
    primary,other=main["A"][-1],main["others"][-1]
    matched=r["contrastes"]["gradual-repartido"]["A"][-1]
    return dict(H6=primary["mean"]>=.02 and primary["ci"][0]>0 and other["ci"][0]>-.02,
                momento_positivo=matched["ci"][0]>0,momento_material=matched["mean"]>=.02,
                no_inferior_A=primary["ci"][0]>-.02,no_inferior_otras=other["ci"][0]>-.02,
                mitad_consultas=(r["consultas"]["gradual"]["total"]*2==r["consultas"]["constante"]["total"]
                                and r["consultas"]["gradual"]["total"]>0))

def analyze():
    end=OUT/"results_seal.json"
    if end.exists():check(end);return
    check(OUT/"confirm_scores.json")
    n=load_json(OUT/"allocation.json")["n"]
    result={p:panel_results(p,n) for p in PANELS}
    gates={p:decisions(v) for p,v in result.items()}
    path=OUT/"results.json"
    save_json(path,dict(panels=result,decisiones=gates,H6_replicada=all(d["H6"] for d in gates.values()),
             atribucion_al_momento=all(d["H6"] and d["momento_positivo"] for d in gates.values()),
             eficiencia_replicada=all(d["no_inferior_A"] and d["no_inferior_otras"] and d["mitad_consultas"] for d in gates.values())))
    seal(end,[path,OUT/"confirm_scores.json",OUT/"allocation_seal.json",ROOT/"stats63.py"])
