"""Paired differences are computed within a lesion before averaging at life level."""
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from scipy.stats import t as student_t
from base64tt import OUT,PANELS,addr,rng
from birth64 import NAMES as BIRTH
from integration64 import NAMES
from neurodev_galaxy2.durability import load_json,save_json
from sensors53 import ARITY
from campaign_r8 import seal
from common53 import check

D_STEPS=np.array([0,0,16,32,64,192])
@lru_cache(maxsize=None)
def resamples(n):
    return rng("paired bootstrap",n).integers(n,size=(10000,n))
def vector(pairs):
    cells=defaultdict(list)
    for i,value in pairs:cells[i].append(float(value))
    return np.array([np.mean(values) for _,values in sorted(cells.items())])
def interval(values):
    if not len(values):return dict(n=0,mean=None,ci=[None,None])
    return dict(n=len(values),mean=float(values.mean()),ci=np.quantile(values[resamples(len(values))].mean(1),[.025,.975]).tolist())
def cost(curve,threshold,steps):
    mask=(curve+1e-12>=threshold)
    return np.where(mask.any(axis=-1),steps[np.argmax(mask,axis=-1)],steps[-1]),~mask.any(axis=-1)

def series(p,n):
    values=defaultdict(list)
    counts=Counter();exposure=Counter()
    def push(key,v):values[key].append((i,v))
    for i in range(n):
        meta=load_json(addr("traces",p,i))
        counts["lives"]+=1
        for c in meta.get("examined",[]):
            counts["attempt_"+c["method"]]+=1
            if c["eligible"]:counts["eligible_"+c["method"]]+=1
        path=addr("scores",p,i,".npz")
        with np.load(path) as f: grades={s:f[s] for s in f.files}
        if not meta["cases"]:continue
        birth="b5" in p;matched={}
        if not birth:
            with np.load(addr("traces",p,i,".npz")) as tr:
                query=(tr["query"]>=0).sum((-1,-2,-3));params=tr["params"];slots=tr["slots"]
        for j,c in enumerate(meta["cases"]):
            k=c["k"];others=[t for t in range(4) if t!=k]
            g={s:v[j] for s,v in grades.items()}
            if birth:
                counts["birth_cases"]+=1
                counts["eng_selected_"+str(c["selected"])]+=1
                counts["som_selected_"+str(c["somatic_selected"])]+=1
                counts["selected_equals_random"]+=int(c["selected"]==c["random"])
                counts["last_equals_selected"]+=int(c["selected"]==2)
                counts["selection_support_evaluations"]+=6*c["n_selection"]
                scores=g["before"][:,k]
                for a,arm in enumerate(BIRTH):
                    push("birth_"+arm,scores[a])
                    for q,s in enumerate(("near","far")):
                        cv=g["D"][a,q]
                        for t,label in enumerate(("pre","support","16","32","64","192")):push(f"{arm}_{s}_{label}",cv[t])
                        time,censored=cost(cv,1/ARITY[k]+.20,D_STEPS)
                        push(f"{arm}_{s}_cost",time);push(f"{arm}_{s}_censored",censored)
                        push(f"{arm}_{s}_A_after",g["post"][a,q,k]);push(f"{arm}_{s}_others",g["post"][a,q,others].mean())
                for u,v in (("eng_elegido","eng_azar"),("eng_elegido","neutro"),("eng_elegido","som_elegido"),
                            ("eng_elegido","som_ultimo"),("eng_elegido","eng_ultimo"),("som_elegido","som_ultimo"),
                            ("exacto","neutro"),("som_elegido","neutro")):
                    a,b=BIRTH.index(u),BIRTH.index(v)
                    push(f"birth_{u}_vs_{v}",scores[a]-scores[b])
                    push(f"domain_{k}_{u}_vs_{v}",scores[a]-scores[b])
                    for q,s in enumerate(("near","far")):
                        push(f"D32_{s}_{u}_vs_{v}",g["D"][a,q,3]-g["D"][b,q,3])
                        push(f"D192_{s}_{u}_vs_{v}",g["D"][a,q,-1]-g["D"][b,q,-1])
                        push(f"A_after_{s}_{u}_vs_{v}",g["post"][a,q,k]-g["post"][b,q,k])
                for q,s in enumerate(("near","far")):
                    d=g["geneD"][:,q]
                    for a,gene in enumerate(meta["genotypes"]):
                        push(f"gene_{gene}_{s}_32",d[a,3])
                        push(f"gene_{gene}_{s}_192",d[a,-1])
                    for t,label in ((0,"pre"),(3,"32"),(5,"192")):push(f"genes_{s}_{label}",d[0,t]-d[1,t])
                    push(f"genes_{s}_A_after",g["genePost"][0,q,k]-g["genePost"][1,q,k])
                    push(f"genes_{s}_different_decision",float(c["gene_D"][0][q]!=c["gene_D"][1][q]))
                push("genes_history_divergence",np.mean([a!=b for a,b in zip(*c["gene_actions"],strict=True)]))
                continue
            m=c["method"];h=NAMES.index("h1");pr=g["before"][k];bare=g["bare"][k]
            cv=g["curve"];w=g["world"];a=w[:,-1,k];coll=w[:,-1][:,others].mean(-1)
            matched[(k,c["cap"],m)]=(a[h],coll[h],cv[h,0],g["D"][h,1,3])
            counts["teacher_available_"+m]+=int(c["assignment"]["random"] is not None)
            for t,arm in enumerate(NAMES):exposure[m+"_"+arm]+=int(query[j,t])
            if m!="paired":continue
            push("prelesion",pr);push("lesioned",bare);push("damage_exam",pr-bare)
            push("arrival",cv[2,0]-cv[0,0])
            push("interaction",(a[3]-a[2])-(a[1]-a[0]))
            push("interaction_immediate",(cv[3,-1]-cv[2,-1])-(cv[1,-1]-cv[0,-1]))
            push("domain_"+str(k)+"_interaction",(a[3]-a[2])-(a[1]-a[0]))
            push("domain_"+str(k)+"_arrival",cv[2,0]-cv[0,0])
            rc,cs=cost(cv,pr-.02,np.arange(7)*16)
            for t,arm in enumerate(NAMES):
                for name,val in (("arrival",cv[t,0]),("end",cv[t,-1]),("delay",a[t]),("others",coll[t]),
                                 ("others_change",(w[t,-1,others]-g["before"][others]).mean()),
                                 ("worst_other_change",(w[t,-1,others]-g["before"][others]).min()),
                                 ("restore_cost",rc[t]),("censored",cs[t]),("params",params[j,t,-1])):
                    push(arm+"_"+name,val)
            for u,v in (("h1","n0"),("h1","n1"),("h1","h0"),("n1","n0"),("h0","n0"),("h1","grid1"),
                        ("h0","grid0"),("h1","map1"),("h1","wrong1"),("h1","h_const"),("n1","n_const")):
                t,b=NAMES.index(u),NAMES.index(v)
                for name,val in (("delay",a[t]-a[b]),("end",cv[t,-1]-cv[b,-1]),("others",coll[t]-coll[b]),
                                 ("arrival",cv[t,0]-cv[b,0]),("saved",rc[b]-rc[t])):
                    push(f"{u}_vs_{v}_{name}",val)
            for q,s in enumerate(("near","far")):
                for t,arm in enumerate(("normal","selectivo","aleatorio","actual")):
                    push(f"replay_{arm}_{s}_slots",slots[j,q,t].mean())
                    for u,label in enumerate(("pre","support","16","32","64","192")):push(f"replay_{arm}_{s}_{label}",g["rD"][t,q,u])
                    push(f"replay_{arm}_{s}_A",g["rPost"][t,q,k]);push(f"replay_{arm}_{s}_others",g["rPost"][t,q,others].mean())
                    if t in (1,2,3):
                        b=2 if t==1 else 0
                        for name,v in (("32",g["rD"][t,q,3]-g["rD"][b,q,3]),("192",g["rD"][t,q,-1]-g["rD"][b,q,-1]),
                                       ("others",(g["rPost"][t,q,others]-g["rPost"][b,q,others]).mean()),
                                       ("A",g["rPost"][t,q,k]-g["rPost"][b,q,k])):
                            push(f"replay_diff_{arm}_{s}_{name}",v)
                for t,arm in enumerate(NAMES[:4]):
                    push(f"{arm}_{s}_D32",g["D"][t,q,3]);push(f"{arm}_{s}_D192",g["D"][t,q,-1])
                    push(f"{arm}_{s}_A_after",g["post"][t,q,k]);push(f"{arm}_{s}_others_after",g["post"][t,q,others].mean())
        for (k,cap,method),v in matched.items():
            other=matched.get((k,cap,"fixed"))
            if method=="paired" and other is not None:
                counts["matched_anatomy"]+=1
                for key,a,b in zip(("delay","others","arrival","far_D32"),v,other,strict=True):
                    push("dynamic_vs_fixed_"+key,a-b)
                    push("matched_fixed_"+key,b);push("matched_dynamic_"+key,a)
    return {k:vector(v) for k,v in values.items()},dict(counts),dict(exposure)

def allocate():
    f=OUT/"allocation.json";end=OUT/"allocation_seal.json"
    if end.exists():check(end);return
    v,counts,_=series(PANELS["pilot"][0],8)
    sd={s:float(v[s].std(ddof=1)) for s in ("interaction","arrival")}
    assert all(len(v[s])>=2 for s in sd)
    spread=max(.04,*sd.values());powers={}
    for n in (24,32,40,48,64,80):
        draw=rng("power",n).normal(.02,spread,size=(15000,n))
        powers[str(n)]=float((draw.mean(1)>student_t.ppf(.975,n-1)*draw.std(1,ddof=1)/np.sqrt(n)).mean())
    n=next((int(k) for k,w in powers.items() if w>=.8),80)
    save_json(f,dict(n=n,powers=powers,ceiling=powers[str(n)]<.8,sd=sd,spread=spread,pilot=counts))
    seal(end,[f,OUT/"pilot_scores.json",OUT/"design.json"])
    print(f"Asignación fijada: {n} vidas por panel; potencia simulada {powers[str(n)]:.3f}",flush=True)

def summarize(stage):
    name="integration" if stage=="confirm" else "birth"
    path=OUT/(name+"_results.json");end=OUT/(name+"_results_seal.json")
    if end.exists():check(end);return
    n=load_json(OUT/"allocation.json")["n"];panels={}
    for p in PANELS[stage]:
        series_,counts,exposures=series(p,n)
        panels[p]=dict(estimates={k:interval(v) for k,v in series_.items()},counts=counts,queries=exposures)
    def replicated(key,low=.0,material=.02):
        return all(v["estimates"].get(key,{}).get("n",0)>1 and v["estimates"][key]["mean"]>=material and
                   v["estimates"][key]["ci"][0]>low for v in panels.values())
    summary=dict(panels=panels,n=n)
    if stage=="confirm":
        substitution=all(row["estimates"]["interaction"]["mean"]<=-.02 and row["estimates"]["interaction"]["ci"][1]<0 for row in panels.values())
        summary.update(birth_gate=replicated("arrival"),synergy=replicated("interaction"),substitution=substitution,
                       joint_beats_singles=all(replicated("h1_vs_"+s+"_delay",material=0) and
                       replicated("h1_vs_"+s+"_others",low=-.02,material=-.02) for s in ("n1","h0")),
                       replay_gain=replicated("replay_diff_selectivo_far_32",material=0) and
                       replicated("replay_diff_selectivo_far_others",low=-.02,material=-.02))
    else:summary.update(selection_beats_random=replicated("birth_eng_elegido_vs_eng_azar"),
                        transfers=replicated("birth_eng_elegido_vs_neutro"),beats_somatic=replicated("birth_eng_elegido_vs_som_elegido"))
    save_json(path,summary)
    seal(end,[path,OUT/(stage+"_scores.json"),OUT/"allocation_seal.json",OUT/"design.json"])
