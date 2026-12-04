"""Fiabilidad y utilidad de seleccionar dos progenitores en un panel y medirlos en otro."""
import numpy as np
from scipy.stats import rankdata

from analisis81 import paired
from base72 import digest, load_json, sha
from design_r2 import read_group, write_group
from diseno81 import BANKS, RUNS, SIZE, commit
from diseno_r1 import COHORTS, FLOORS, MAPS, OUT, group_home, key, subjects

RECIPES = {"corta2":2, "fijo4":4, "equilibrado4":4, "cruzado4":4, "fijo8":8, "equilibrado8":8, "cruzado16":16}
ELIGIBLE = ("equilibrado4", "equilibrado8", "cruzado16")
METRICS = ("rho", "padres", "campeon", "ganancia", "rho_flechas", "rho_morpho", "planos", "admisibles")


def allocations(recipe, run):
    out = []
    for start in range(MAPS):
        for flip in (0,1):
            plans = []
            for bank in range(2):
                orientation = (run+flip+bank)%2
                if recipe in ("cruzado4","cruzado16"):
                    repeats = 1 if recipe=="cruzado4" else MAPS
                    slots = [((start+i)%MAPS,o) for i in range(repeats) for o in (0,1)]
                else:
                    repeats = RECIPES[recipe]//2
                    alternate = recipe.startswith("equilibrado")
                    slots = [((start+i)%MAPS,(orientation+int(alternate)*i)%2) for i in range(repeats)]
                plans.append(tuple(sorted(slots)))
            plan = tuple(plans)
            if plan not in out:
                out.append(plan)
    return out


def rho(a,b):
    x,y = rankdata(a),rankdata(b)
    if not np.ptp(x) or not np.ptp(y):
        return 0.
    return float(np.corrcoef(x,y)[0,1])


def ranking(scores, ret, tie):
    deficit = np.maximum(0., np.array([FLOORS[b] for b in BANKS])[:,None]-ret).sum(0)
    ordered = np.lexsort((tie, -scores, deficit))
    return ordered.tolist(), float((deficit==0).mean())


def evaluate_recipe(data, plan, tie):
    # Rangos de datos: panel, banco, mapa, orden, candidato, indicador (área o retención).
    measurements = np.stack([np.mean([data[:,b,i,o] for i,o in ways],axis=0)
                             for b,ways in enumerate(plan)],axis=1)
    areas = measurements[...,0]
    scores = areas.mean(1)
    rich = data[...,0].mean(axis=(1,2,3))
    ranks, eligible = zip(*(ranking(scores[p],measurements[p,...,1],tie[p]) for p in (0,1)),strict=True)
    parents = [r[:2] for r in ranks]
    gain = np.mean([rich[1-p,parents[p]].mean()-rich[1-p].mean() for p in (0,1)])
    metrics = dict(rho=rho(*scores), padres=len(set(parents[0]) & set(parents[1]))/2.,
                   campeon=float(parents[0][0]==parents[1][0]), ganancia=float(gain),
                   rho_flechas=rho(*areas[:,0]), rho_morpho=rho(*areas[:,1]),
                   planos=float(any(np.ptp(s)==0 for s in scores)), admisibles=float(np.mean(eligible)))
    details = dict(plan=plan, auc=scores.tolist(), retention=measurements[...,1].tolist(),
                   ranking=ranks, parents=parents, metrics=metrics)
    return metrics, details


def read_cube(stage, run, sealed):
    cube = np.empty((2,len(BANKS),MAPS,2,len(COHORTS)*SIZE,2))
    ordered = [v.genome_hash for v in subjects(run)]
    for p in (0,1):
        for b,bank in enumerate(BANKS):
            for i in range(MAPS):
                for o in (0,1):
                    path=group_home(stage,p,run,i,bank,o)/"medidas.json"
                    if sha(path)!=sealed["files"][str(path.relative_to(OUT))]:
                        raise ValueError(f"cambió el resumen de {path}")
                    record=load_json(path)
                    if record["genome_ids"]!=ordered or record["order"]!=o:
                        raise ValueError("población u orden inconsistentes")
                    cube[p,b,i,o]=[[r["auc"],r["retention"]] for r in record["entries"]]
    return cube


def order_diagnostic(data):
    info={}
    for bi,bank in enumerate(BANKS):
        x=data[:,bi,...,0]
        across_order=[rho(*x[p,i]) for p in (0,1) for i in range(MAPS)]
        across_maps=[rho(*x[:,i,o]) for i in range(MAPS) for o in (0,1)]
        order_effect=x[:,:,1]-x[:,:,0]
        variability=float(np.abs(order_effect-order_effect.mean(-1,keepdims=True)).mean())
        info[bank]=dict(orden=float(np.mean(across_order)),sorteo=float(np.mean(across_maps)),
                        interaccion=variability, amplitud=float(np.ptp(x.mean(axis=(0,1,2)))))
    return info


def stage_analysis(stage):
    sealed=load_json(OUT/(stage+"_sellado.json"))
    if len(sealed["files"])!=len(RUNS)*len(BANKS)*MAPS*4:
        raise ValueError("faltan mundos")
    detail=[]
    staged={str(g):[] for g in COHORTS}
    for run in RUNS:
        cube=read_cube(stage,run,sealed)
        for j,g in enumerate(COHORTS):
            data=cube[...,j*SIZE:(j+1)*SIZE,:]
            tie=[np.random.default_rng(key(stage,p,run,g,"empate")).permutation(SIZE) for p in (0,1)]
            recipes={}
            for recipe in RECIPES:
                trials=[]
                for plan in allocations(recipe,run):
                    metrics,trace=evaluate_recipe(data,plan,tie)
                    detail.append(dict(run=run,generation=g,recipe=recipe,**trace))
                    trials.append(metrics)
                recipes[recipe]={k:float(np.mean([t[k] for t in trials])) for k in METRICS}
            staged[str(g)].append(dict(run=run,recipes=recipes,order=order_diagnostic(data)))
    cohorts={}
    for g,rows in staged.items():
        stats={}
        for recipe,budget in RECIPES.items():
            vals=[r["recipes"][recipe] for r in rows]
            base=[r["recipes"]["corta2"]["rho"] for r in rows]
            rec={k:paired([v[k] for v in vals]) for k in METRICS}
            delta=paired([v["rho"]-b for v,b in zip(vals,base,strict=True)])
            rec.update(delta=delta, gain_per_1000_practice=(delta["mean"]*1000/((budget-2)*480) if budget>2 else None))
            stats[recipe]=rec
        cohorts[g]=dict(recipes=stats, equal_cost={f"{alt}_menos_{control}":
                      paired([r["recipes"][alt]["rho"]-r["recipes"][control]["rho"] for r in rows])
                      for alt,control in (("equilibrado4","fijo4"),("equilibrado4","cruzado4"),("equilibrado8","fijo8"))},
                      order={b:{k:paired([r["order"][b][k] for r in rows]) for k in rows[0]["order"][b]} for b in BANKS})
    trace_path=OUT/(stage+"_rankings.json.gz")
    if trace_path.exists():
        if digest(read_group(trace_path))!=digest(detail):
            raise ValueError("se alteraron las clasificaciones")
    else:
        write_group(trace_path,detail)
    record=dict(stage=stage, seal=sha(OUT/(stage+"_sellado.json")), rankings=sha(trace_path), cohorts=cohorts)
    commit(OUT/(stage+"_resultado.json"),record)
    return record


def choose(stats):
    for recipe in ELIGIBLE:
        s=stats[recipe]
        if s["rho"]["mean"]>=.40 and s["delta"]["mean"]>=.10 and s["padres"]["mean"]>=5/12:
            return recipe,True
    return "cruzado16",False


def qualify(s):
    return dict(concordancia=s["rho"]["mean"]>=.50,
                intervalo=s["rho"]["ci"][0]>0,
                mejora=s["delta"]["mean"]>=.10,
                padres=s["padres"]["mean"]>=.50,
                utilidad=s["ganancia"]["mean"]>0)


def freeze_choice():
    record=stage_analysis("desarrollo")
    recipe,meets=choose(record["cohorts"]["3"]["recipes"])
    chosen=dict(recipe=recipe,lives=RECIPES[recipe],development_met=meets,upstream=sha(OUT/"desarrollo_resultado.json"))
    stamp=commit(OUT/"eleccion.json",chosen)
    print(f"Receta fijada · {recipe} · {RECIPES[recipe]} vidas · admisible en desarrollo {meets}",flush=True)
    return stamp


def decision():
    chosen=load_json(OUT/"eleccion.json")
    result=stage_analysis("confirmacion")
    if chosen["upstream"]!=sha(OUT/"desarrollo_resultado.json"):
        raise ValueError("cambió la elección de desarrollo")
    s=result["cohorts"]["3"]["recipes"][chosen["recipe"]]
    checks=qualify(s)
    verdict=dict(chosen=sha(OUT/"eleccion.json"),confirmation=sha(OUT/"confirmacion_resultado.json"),
                 recipe=chosen["recipe"],checks=checks,repeat_evolution=all(checks.values()))
    commit(OUT/"decision.json",verdict)
    print(f"Confirmación · rho {s['rho']['mean']:.3f} · padres {s['padres']['mean']:.3f} · repetir {verdict['repeat_evolution']}",flush=True)
    return verdict
