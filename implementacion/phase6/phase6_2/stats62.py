"""Preregistered choice, life-paired inference and prospective mentor analysis."""
from collections import defaultdict
import numpy as np
from scipy.stats import t as student_t
from base62 import OUT, PANELS, PILOT, ROOT, rng, unit
from campaign_r8 import seal
from common53 import check
from ecology62 import TEMPS
from neurodev_galaxy2.durability import load_json, save_json
from sensors53 import DOMAINS
from teach62 import ARMS
from experiment import sha

TYPES=("nuevo","lesionado")
INDEX={key:n for n,key in enumerate(ARMS)}

def life_data(panel,life):
    source=unit("traces",panel,life)
    record=load_json(source)
    score=unit("scores",panel,life)
    assert load_json(score)["trajectory_sha"]==record["array_sha"] and load_json(score)["array_sha"]==sha(score.with_suffix(".npz"))
    with np.load(score.with_suffix(".npz"),allow_pickle=False) as f:
        world,cv=f["world"],f["curve"]
    rows=[]
    for j,c in enumerate(record["cases"]):
        k=c["k"]
        other=np.delete(world[j],k,axis=-1)
        rows.append(dict(**c,life=life,A=world[j,:,:,k],others=other.mean(-1),worst=other.min(-1),curve=cv[j],
                         donors=record["teachers"][k],task=record["tasks"][k]))
    return record,rows

def contrast(c,metric="A",step=-1,high="adaptativo_prob",low="uniforme"):
    return c[metric][INDEX[high],step]-c[metric][INDEX[low],step]

def values_by_life(rows,fn,paired_types):
    values=defaultdict(lambda:defaultdict(list))
    for c in rows:
        value=fn(c)
        if value is not None and np.isfinite(value):
            values[c["life"]][c["status"]].append(float(value))
    result=[]
    for _,v in sorted(values.items()):
        if not paired_types or set(v)==set(TYPES):
            result.append(np.mean([np.mean(block) for block in v.values()]))
    return np.asarray(result)

def summarize(rows,fn,both=False):
    vals=values_by_life(rows,fn,both)
    if not len(vals): return dict(n=0,mean=None,ci=None)
    indices=rng("bootstrap",len(vals)).integers(len(vals),size=(10000,len(vals)))
    return dict(n=len(vals),mean=float(vals.mean()),ci=np.quantile(vals[indices].mean(1),[.025,.975]).tolist())

def calibrate():
    check(OUT/"pilot_scores.json")
    dest=OUT/"choice.json"
    sealfile=OUT/"choice_seal.json"
    if sealfile.exists():
        check(sealfile)
        return
    cases,grid=[],[]
    for i in range(8):
        record,rows=life_data(PILOT,i)
        cases.extend(rows)
        grid.append([[v["grid"] for v in donors] for donors in record["teachers"]])
    grid=np.asarray(grid) # life, domain, donor, temperature, (nll, entropy)
    nll=grid[...,0].mean((0,1,2))
    best=int(np.argmin(nll))
    ent=grid[:,:,:,best,1].mean((0,2))
    values=values_by_life(cases,contrast,True)
    if len(values)<2: raise ValueError("Insufficient pilot lesions for power calibration")
    observed=float(values.std(ddof=1))
    sigma=max(.03,observed)
    power={}
    for n in (24,32,40,48,64):
        draws=rng("power",n).normal(.02,sigma,(12000,n))
        critical=student_t.ppf(.975,n-1)
        power[n]=float((draws.mean(1)>critical*draws.std(1,ddof=1)/np.sqrt(n)).mean())
    n=next((count for count,p in power.items() if p>=.80),64)
    save_json(dest,dict(n=n,temperature=TEMPS[best],nll_grid=nll.tolist(),grid=TEMPS,entropy=ent.tolist(),
        alpha=.35,pilot_lives=len(values),pilot_cases=len(cases),pilot_sd=observed,power_sd=sigma,power={str(key):v for key,v in power.items()},
        pilot_primary=summarize(cases,contrast,True),pilot_lives_with_two_types=len(values)))
    seal(sealfile,[OUT/"pilot_scores.json",ROOT/"stats62.py",ROOT/"PROTOCOL.md",dest])
    print("Calibración congelada:",n,"vidas por panel, temperatura",TEMPS[best],flush=True)

def assigned_fit(rows):
    # Random teacher among comparable pairs. Unit for uncertainty is the entire student/donor family.
    eligible=[c for c in rows if c["assignment"]["pair"] and c["assignment"]["n_errors"]]
    if not eligible: return dict(n=0,slope=None,ci=None)
    groups=defaultdict(list)
    for c in eligible:
        d=c["assignment"]; j=d["random"]; donor=c["donors"][j]; k=c["k"]
        features=[1,d["complement"][j],donor["qual"],1-d["student_acc"],int(c["status"]=="lesionado"),
                  c["capacity"]-1,int(j>=2),c["task"]%2,*[int(k==v) for v in (1,2,3)]]
        groups[c["life"]].append((features,contrast(c)))
    xtx,xty=[],[]
    for cases in groups.values():
        xx,yy=map(np.asarray,zip(*cases,strict=True))
        xtx.append(xx.T@xx); xty.append(xx.T@yy)
    a,b=np.asarray(xtx),np.asarray(xty)
    def fit(a,b):
        return (np.linalg.pinv(a,hermitian=True)@b[...,None])[...,1,0]
    slope=fit(a.sum(0),b.sum(0))
    draws=rng("mentor regression",len(groups)).integers(len(groups),size=(3000,len(groups)))
    boot=fit(a[draws].sum(1),b[draws].sum(1))
    return dict(n=len(eligible),lives=len(groups),rank=int(np.linalg.matrix_rank(a.sum(0))),columns=a.shape[1],
                slope=float(slope),ci=np.quantile(boot,[.025,.975]).tolist())

def summarize_panel(panel,n):
    all_cases=[];examined=[];records=[]
    for i in range(n):
        rec,cases=life_data(panel,i)
        records.append(rec);examined.extend(rec["examined"]);all_cases.extend(cases)
    rows=all_cases
    result={}
    for label,subset,both in [("conjunto",rows,True),*((s,[c for c in rows if c["status"]==s],False) for s in TYPES)]:
        res={}
        for metric in ("A","others","worst"):
            res[metric]=[summarize(subset,lambda c,t=t:contrast(c,metric,t),both) for t in range(6)]
        for arm in ("uniforme","adaptativo_prob"):
            res[arm]=[summarize(subset,lambda c,t=t:c["A"][INDEX[arm],t],both) for t in range(6)]
        res["curve"]={arm:[summarize(subset,lambda c,t=t:c["curve"][INDEX[arm],t],both) for t in (0,1,2,4,8,12)]
                      for arm in ("uniforme","adaptativo_prob")}
        result[label]=res
    def u(c,high,low): return contrast(c,high=high,low=low)
    contrasts={
        "curriculo":lambda c:(u(c,"adaptativo","uniforme")+u(c,"adaptativo_prob","uniforme_prob"))/2,
        "probabilidades":lambda c:(u(c,"uniforme_prob","uniforme")+u(c,"adaptativo_prob","adaptativo"))/2,
        "interaccion":lambda c:u(c,"adaptativo_prob","adaptativo")-u(c,"uniforme_prob","uniforme"),
        "realimentacion":lambda c:u(c,"vivo_prob","adaptativo_prob"),
        "destilacion_vs_suavizado":lambda c:u(c,"adaptativo_prob","suavizado"),
        "alineado_vs_permutado":lambda c:u(c,"adaptativo_prob","permutado"),
        "personal_vs_otro":lambda c:u(c,"adaptativo","otro_alumno"),
        "adaptativo_duro_vs_uniforme":lambda c:u(c,"adaptativo","uniforme"),
        "prob_uniforme_vs_uniforme":lambda c:u(c,"uniforme_prob","uniforme")}
    result["factorial"]={s:summarize(rows,fn,True) for s,fn in contrasts.items()}
    pair=[c for c in rows if c["assignment"]["pair"]]
    avail=[c for c in rows if c["assignment"]["random"] is not None]
    def pair_effect(c):
        d=c["assignment"]
        high="hermano" if d["rule"]==d["pair"][0] else "externo"
        return u(c,high,"adaptativo_prob")
    result["emparejamiento"]=dict(n=len(pair),profesor=len(avail),casos=len(rows),
        decisiones_distintas=sum(c["assignment"]["rule"]!=c["assignment"]["random"] for c in pair),
        sin_errores=sum(not c["assignment"]["n_errors"] for c in pair),
        sin_mentor=len(rows)-len(avail),regla=summarize(pair,pair_effect),
        hermano_vs_externo=summarize(pair,lambda c:u(c,"hermano","externo")),
        solo_con_mentor=summarize(avail,contrast),ajuste=assigned_fit(rows),
        por_tipo={s:{"regla":summarize([c for c in pair if c["status"]==s],pair_effect),
                      "ajuste":assigned_fit([c for c in pair if c["status"]==s])} for s in TYPES})
    result["dominios"]={}
    for k,name in enumerate(DOMAINS):
        group=[c for c in rows if c["k"]==k]
        matched=[c for c in group if c["assignment"]["pair"]]
        quals=[m["qual"] for r in records for m in r["teachers"][k]]
        live=[c for c in group if c["assignment"]["random"] is not None]
        e0=[c["sent_entropy"][INDEX["adaptativo_prob"]] for c in live]
        e1=[c["sent_entropy"][INDEX["suavizado"]] for c in live]
        result["dominios"][name]=dict(casos=len(group),ofertas=len(live),pares=len(matched),
            calificacion_media=float(np.mean(quals)),lesiones=sum(c["status"]=="lesionado" for c in group),
            lesion_intentos=sum(c["status"]=="lesionado" and c["k"]==k for c in examined),
            conjunto=summarize(group,contrast),regla=summarize(matched,pair_effect),
            entropia_docente=float(np.mean(e0)) if e0 else None,entropia_control=float(np.mean(e1)) if e1 else None,
            **{s:summarize([c for c in group if c["status"]==s],contrast) for s in TYPES})
    result["cobertura"]=dict(intenciones=len(examined),vidas=n,alumnos_nuevos=sum(c["status"]=="nuevo" for c in rows),
        lesionados=sum(c["status"]=="lesionado" for c in rows),lesiones_intentadas=sum(c["status"]=="lesionado" for c in examined),
        curriculum_profesores=16*n,horas_cuerpo_cpu=sum(r["cpu_s"] for r in records)/3600,
        segundos_desarrollo_docente=sum(r["teacher_body_wall_s"] for r in records),
        p_rango=[min(c["parameters"] for c in rows),max(c["parameters"] for c in rows)])
    return result

def analyze():
    end=OUT/"results_seal.json"
    if end.exists():
        check(end)
        return
    check(OUT/"confirm_scores.json")
    n=load_json(OUT/"choice.json")["n"]
    panels={p:summarize_panel(p,n) for p in PANELS}
    criteria={}
    for p,r in panels.items():
        gain=r["conjunto"]["A"][-1]
        collateral=r["conjunto"]["others"][-1]
        criteria[p]={"material":gain["mean"]>=.02,"positivo":gain["ci"][0]>0,"colateral":collateral["ci"][0]>-.02}
    path=OUT/"results.json"
    save_json(path,dict(panels=panels,criteria=criteria,replicates=all(all(v.values()) for v in criteria.values())))
    seal(end,[path,OUT/"confirm_scores.json",OUT/"choice_seal.json",ROOT/"stats62.py"])
