"""Efectos emparejados de dosis y selección ciega al panel de destino."""
from collections import Counter

import numpy as np
from scipy.stats import t as student
from base72 import load_json, sha
from diseno81 import RUNS, commit
from diseno_r3 import ARMS, CANDIDATES, CONFIRM, DOSES, FROZEN, LOCI, OUT, PANELS, SHAM, key, trials
from efectos_arena import detectable_multiplier
from simulacion_r3 import METRICS

AREA, RET, TERMINAL=(METRICS.index(k) for k in ("global","retencion","terminal"))
EQUALITY=1e-12


def estimate(values,alpha=.05):
    x=np.asarray(values,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("se necesitan al menos dos bloques independientes finitos")
    mean=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(len(x)))
    err=float(student.ppf(1-alpha/2,len(x)-1)*se)
    return dict(mean=mean,ci=[mean-err,mean+err],sd=float(x.std(ddof=1)),n=len(x))


def read_panel(name):
    cells=trials(name)
    seal=load_json(OUT/(name+"_sellado.json"))
    assert len(seal["files"])==len(cells)
    grid=np.empty((len(RUNS),PANELS[name],2,3,2,len(ARMS),len(METRICS)))
    counts=[Counter() for _ in ARMS]
    neutral=Counter()
    for c in cells:
        path=c.home()/"resumen.json"
        if sha(path)!=seal["files"][str(path.relative_to(OUT))]:
            raise ValueError(f"resumen alterado en {path}")
        data=load_json(path)
        assert data["fields"]==list(METRICS)
        v=np.asarray([row["metrics"] for row in data["rows"]]).mean(axis=1)
        assert v.shape==(len(ARMS),len(METRICS)) and np.isfinite(v).all()
        grid[c.run,c.rep,c.layout,c.action,c.order]=v
        for i,(a,row) in enumerate(zip(ARMS,data["rows"],strict=True)):
            assert a.name==row["arm"]
            tally=counts[i]
            tally["vidas"]+=1
            tally["con_archivo_al_cierre"]+=int(row["with_archive"]>0)
            for kind,positions in row["divergence"].items():
                tally["distinto_"+kind]+=bool(positions)
            for event in ("legal","sensible_rango","sensible_neutral","reactivar","copia","explorar"):
                tally[event]+=row["events"].get(event,0)
        neutral["legal"]+=data["neutral"]["legal"]
        neutral["vidas_con_menu"]+=data["neutral"]["legal"]>0
        for dose,value in data["neutral"]["menus_changed"].items():
            neutral["cambios_"+dose]+=value
            neutral["vidas_"+dose]+=value>0
    # Cada fila agrupa 12 mundos emparentados dentro del bloque independiente.
    grid=grid.reshape(-1,12,len(ARMS),len(METRICS))
    return dict(cells=grid,blocks=grid.mean(1),counts=counts,neutral=neutral)


def choose(blocks):
    out={}
    for gene in LOCI:
        choices=[i for i,a in enumerate(ARMS) if a.gene==gene and abs(a.dose)==.5]
        differences={i:float((blocks[:,i,AREA]-blocks[:,0,AREA]).mean()) for i in choices}
        i=max(choices,key=lambda idx:abs(differences[idx]))
        delta=differences[i]
        out[gene]=dict(index=i,arm=ARMS[i].name,dose=ARMS[i].dose,dev_delta=delta,
                       direction=int(np.sign(delta)) if abs(delta)>EQUALITY else 0)
    return out


def dose_curves(blocks):
    out={}
    for i,a in enumerate(ARMS):
        differences=blocks[:,i]-blocks[:,0]
        out[a.name]=dict(area=estimate(blocks[:,i,AREA]),delta=estimate(differences[:,AREA]),
                         simultaneous=estimate(differences[:,AREA],.05/8),
                         metrics={k:estimate(differences[:,j]) for j,k in enumerate(METRICS)},
                         retention=estimate(blocks[:,i,RET]),terminal=estimate(blocks[:,i,TERMINAL]))
    return out


def freeze_development():
    data=read_panel("desarrollo")
    base=load_json(OUT/"desarrollo_sellado.json")["registry"]
    assert base==sha(OUT/"mecanismos.json")
    result=dict(seal=sha(OUT/"desarrollo_sellado.json"),mechanisms=base,choice=choose(data["blocks"]),
                curves=dose_curves(data["blocks"]),blocks=data["blocks"].tolist())
    commit(OUT/"eleccion.json",result)
    print("Contrastes intermedios fijados ·",[(x["arm"],round(x["dev_delta"],3)) for x in result["choice"].values()],flush=True)


def hits(diff,direction):
    x=np.asarray(diff).ravel()
    ties=int((np.abs(x)<=EQUALITY).sum())
    if not direction:
        return dict(n=len(x),ties=ties,hits=None,accuracy=None)
    good=int((direction*x>EQUALITY).sum())
    return dict(n=len(x),ties=ties,hits=good,accuracy=(good+.5*ties)/len(x))


def primary(gene,choice,panels,mechanics):
    i=choice["index"]
    direction=choice["direction"]
    values=[p["blocks"][:,i,AREA]-p["blocks"][:,0,AREA] for p in panels]
    delta=np.concatenate(values)
    directed=estimate(direction*delta,.05/2)
    observed=estimate(delta,.05/2)
    cells=np.concatenate([p["cells"][:,:,i,AREA]-p["cells"][:,:,0,AREA] for p in panels])
    pairs4=np.concatenate([x.reshape(len(RUNS),4).mean(1) for x in values])
    accuracy=dict(vida=hits(cells,direction),bloque=hits(delta,direction),cuatro=hits(pairs4,direction))
    per_panel=[estimate(x) for x in values]
    ret=[p["blocks"][:,i,RET]-p["blocks"][:,0,RET] for p in panels]
    retention=estimate(np.concatenate(ret),.10)  # Límite inferior unilateral del 95 %.
    by_series=np.stack([x.reshape(len(RUNS),4) for x in values]).mean((0,2))
    strong=all((p["blocks"][:,0,AREA]-p["blocks"][:,FROZEN,AREA]).mean()>=20 for p in panels)
    sham=all(all(p["counts"][SHAM][name]==0 for name in ("distinto_practica","distinto_examen","distinto_cuerpo")) for p in panels)
    switched=sum(p["neutral"]["cambios_"+str(choice["dose"])] for p in panels)
    if gene=="tasa":
        mechanism=mechanics["rate"]["nonzero"]>0
    else:
        mechanism=any(s["changed"][choice["arm"]]>0 for s in mechanics["margin"]["summary"].values())
    checks=dict(desarrollo=abs(choice["dev_delta"])>=1.,magnitud=directed["mean"]>=2.,
                ambos_paneles=bool(all(direction*p["mean"]>0 for p in per_panel)),
                intervalo=directed["ci"][0]>0,
                direccion=direction!=0 and accuracy["bloque"]["accuracy"]>=2/3,
                expresion=mechanism,gemelo_neutral=sham,control_positivo=strong)
    if gene=="margen":
        checks["oportunidad_natural"]=switched>0
    calibrator=all(checks.values())
    favorable=dict(direccion=direction==1,retencion_por_panel=bool(all(p["blocks"][:,i,RET].mean()>=40 for p in panels)),
                   retencion_emparejada=retention["ci"][0]>-2)
    return dict(**choice,observed=observed,directed=directed,panels=per_panel,retention=retention,
                six_series=estimate(by_series),budget=accuracy,checks=checks,calibrator=calibrator,
                improvement_checks=favorable,improvement=calibrator and all(favorable.values()),
                mde={str(n):observed["sd"]*detectable_multiplier(n) for n in (4,8,len(delta))})


def pick(scores,method,random_order):
    target=AREA if method=="curva" else TERMINAL
    if method not in ("curva","terminal"):
        raise ValueError(method)
    def merit(i):
        return (max(0.,40.-scores[i,RET]),-scores[i,target])
    order=sorted(CANDIDATES,key=lambda i:(*merit(i),random_order[i]))
    cutoff=merit(order[1])
    at_cut=sum(merit(i)==cutoff for i in order)
    return order[:2],at_cut


def selection(train,test,tag):
    tie=np.random.default_rng(key("desempate",tag)).permutation(len(CANDIDATES))
    out={}
    for method in ("curva","terminal"):
        parents,at_cut=pick(train,method,tie)
        held=test[parents].mean(0)
        out[method]=dict(parents=[ARMS[i].name for i in parents],ties_at_cut=at_cut,
                         area=float(held[AREA]),terminal=float(held[TERMINAL]),retention=float(held[RET]),
                         vs_population=float(held[AREA]-test[list(CANDIDATES),AREA].mean()))
    out["delta_area"]=out["curva"]["area"]-out["terminal"]["area"]
    return out


def external(panels):
    a,b=[p["blocks"] for p in panels]
    full=[selection(a.mean(0),b.mean(0),"a"),selection(b.mean(0),a.mean(0),"b")]
    small=[]
    for j,(x,y) in enumerate(zip(a,b,strict=True)):
        small.append([selection(x,y,("a",j)),selection(y,x,("b",j))])
    return dict(full=full,full_delta=float(np.mean([v["delta_area"] for v in full])),
                matched=small,block_delta=estimate([np.mean([v["delta_area"] for v in unit]) for unit in small]))


def confirmation():
    development=load_json(OUT/"eleccion.json")
    frozen=sha(OUT/"eleccion.json")
    assert all(load_json(OUT/(name+"_sellado.json"))["registry"]==frozen for name in CONFIRM)
    panels=[read_panel(name) for name in CONFIRM]
    blocks=np.concatenate([p["blocks"] for p in panels])
    certificate=load_json(OUT/"mecanismos.json")
    assert development["mechanisms"]==sha(OUT/"mecanismos.json")
    focal={g:primary(g,development["choice"][g],panels,certificate) for g in LOCI}
    counts={arm.name:dict(sum((p["counts"][i] for p in panels),Counter())) for i,arm in enumerate(ARMS)}
    # Preservar también las cuentas nulas de las oportunidades y de los cambios de conducta.
    for i,arm in enumerate(ARMS):
        for k in panels[0]["counts"][i]:
            counts[arm.name].setdefault(k,0)
    neutral={k:sum(p["neutral"][k] for p in panels) for k in panels[0]["neutral"]}
    control=[estimate(p["blocks"][:,0,AREA]-p["blocks"][:,FROZEN,AREA]) for p in panels]
    record=dict(frozen=frozen,panels={p:sha(OUT/(p+"_sellado.json")) for p in CONFIRM},fields=METRICS,
                arms=[a.name for a in ARMS],focal=focal,curves=dose_curves(blocks),control=control,
                by_panel={s:dose_curves(p["blocks"]) for s,p in zip(CONFIRM,panels,strict=True)},
                menus=neutral,counts=counts,selection=external(panels),blocks=blocks.tolist())
    commit(OUT/"resultado.json",record)
    print("Confirmación ·",[(g,v["arm"],round(v["observed"]["mean"],3),v["calibrator"],v["improvement"]) for g,v in focal.items()],flush=True)
