"""Contrastes emparejados, reproducibilidad entre paneles y resolución de la medida."""
from functools import lru_cache
from itertools import combinations, product

import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncf, t as student

from analisis81 import paired
from base72 import load_json, sha
from diseno81 import RUNS, SIZE, commit
from diseno_arena import Cell, OUT, PANEL_REPS, genes, tie
from fiabilidad_r1 import rho
from medidas_arena import FEATURES, PAIRS, by_lineage, independent_panels

AXES = ("mapa","nacimiento","acciones")
PRIORITY = ("mapa","acciones","nacimiento")
GLOBAL = FEATURES.index("global")
CONFIRM = ("confirmacion_0","confirmacion_1")


def read_panel(name):
    seal = load_json(OUT/(name+"_sellado.json"))
    reps = PANEL_REPS[name]
    if len(seal["files"])!=len(RUNS)*reps*8:
        raise ValueError("panel incompleto")
    cohorts,controls = [],[]
    for r in RUNS:
        ids = [g.genome_hash for g in genes(r)]
        grid = np.empty((reps,2,2,2,2,2,SIZE,len(FEATURES)))
        references = []
        for rep,m,a,o in product(range(reps),range(2),range(2),range(2)):
            c = Cell(name,r,rep,m,a,o)
            path = c.home()/"resumen.json"
            if sha(path)!=seal["files"][str(path.relative_to(OUT))]:
                raise ValueError("medición alterada")
            data = load_json(path)
            assert data["features"]==list(FEATURES)
            assert data["slots"][:2*SIZE]==[[g,c.birth(b),True] for b in range(2) for g in ids]
            all_rows = np.asarray(data["metrics"])
            grid[rep,m,:,a,o] = all_rows[:2*SIZE].reshape(2,SIZE,2,len(FEATURES)).transpose(0,2,1,3)
            if c.controls():
                assert len(all_rows)==2*SIZE+2
                references.append(all_rows[-2:,:].mean(1))
            else:
                assert len(all_rows)==2*SIZE
        assert len(references)==reps and np.isfinite(grid).all()
        controls.append(np.array(references))
        cohorts.append(grid)
    return cohorts,controls


def matched(source):
    a,b = [x.reshape(-1,SIZE) for x in source]
    diff = b-a
    return dict(rho=float(np.mean([rho(x,y) for x,y in zip(a,b,strict=True)])),
                relativo=float(np.abs(diff-diff.mean(1,keepdims=True)).mean()),
                absoluto=float(np.abs(diff).mean()),
                plano=float(np.mean((np.ptp(a,axis=1)==0)|(np.ptp(b,axis=1)==0))))


def sources(grid):
    raw = grid[...,GLOBAL]
    judged = raw.mean(axis=5)
    edges = {name:matched(np.moveaxis(judged,axis,0)) for axis,name in enumerate(AXES,1)}
    edges["examen"] = matched(np.moveaxis(raw,5,0))
    centered = judged-judged.mean(-1,keepdims=True)
    factors = np.asarray(list(product((-1,1),repeat=3))).reshape(2,2,2,3)
    comp = {}
    for size in range(1,4):
        for idx in combinations(range(3),size):
            sign = np.prod(factors[...,list(idx)],axis=-1)
            coef = (centered*sign[None,:,:,:,None,None]).mean((1,2,3))
            comp["+".join(AXES[i] for i in idx)] = float(np.square(coef).mean())
    total = sum(comp.values())
    assert np.isclose(total,np.square(centered-centered.mean((1,2,3),keepdims=True)).mean())
    out = {n+"_"+k:v for n,stats in edges.items() for k,v in stats.items()}
    out.update({"fraccion_"+k:v/total if total else 0. for k,v in comp.items()})
    return out


def top(stats):
    return max(PRIORITY,key=lambda name:stats[name+"_relativo"]["mean"])


def diagnose():
    xs,cs = read_panel("diagnostico")
    summaries = by_lineage([sources(x) for x in xs])
    choice = top(summaries)
    registry = sha(OUT/"registro.json")
    sealed = load_json(OUT/"diagnostico_sellado.json")
    assert sealed["registry"]==registry
    commit(OUT/"diagnostico_resultado.json",dict(registry=registry,panel=sha(OUT/"diagnostico_sellado.json"),
           estimaciones=summaries,prediccion=choice,control=paired([float(np.diff(c[:,:,GLOBAL].mean(0))[0]*-1) for c in cs])))
    print("Principal fuente fijada:",choice, {k:round(summaries[k+"_relativo"]["mean"],3) for k in (*PRIORITY,"examen")},flush=True)


@lru_cache(maxsize=8)
def detectable_multiplier(blocks):
    df = blocks-1
    crit = student.ppf(.975,df)
    def residual(lam):
        # El cuadrado de la t no central sigue F(1,df,lam²). Esta cola bilateral es estable.
        return 1.-ncf.cdf(crit**2,1,df,lam**2)-.8
    return float(brentq(residual,0.,20.)/np.sqrt(blocks))


BOUNDS = ((0.,1.),(1.,3.),(3.,5.),(5.,np.inf))


def resolution(blocks,means):
    # Ocho bloques nuevos; cada observación empareja los ocho individuos en las mismas partidas.
    values = blocks[:,:,GLOBAL]
    differences = np.stack([values[:,i]-values[:,j] for i,j in PAIRS],axis=1)
    sd = differences.std(axis=0,ddof=1)
    typical_sd = float(np.median(sd))
    score = values.mean(0)
    metrics = dict(sd_tipico=typical_sd,mde4=typical_sd*detectable_multiplier(4),
                   mde8=typical_sd*detectable_multiplier(8),distancia_tipica=float(np.median(abs(differences.mean(0)))),
                   amplitud=float(np.ptp(score)),ventaja_primero=float(np.diff(np.sort(score)[-2:])[0]))
    buckets = [dict(n=0,same=0,tie=0) for _ in BOUNDS]
    zero = 0
    for train,test in (means,means[::-1]):
        for i,j in PAIRS:
            left,right = train[i,GLOBAL]-train[j,GLOBAL],test[i,GLOBAL]-test[j,GLOBAL]
            if not left:
                zero += 1
                continue
            b = next(k for k,(lo,hi) in enumerate(BOUNDS) if lo<=abs(left)<hi)
            buckets[b]["n"] += 1
            buckets[b]["same"] += int(left*right>0)
            buckets[b]["tie"] += int(right==0)
    pairs = [dict(pair=[i,j],sd=float(s),mean=float(d),mde4=float(s*detectable_multiplier(4)),
                  mde8=float(s*detectable_multiplier(8))) for (i,j),s,d in zip(PAIRS,sd,differences.mean(0),strict=True)]
    return metrics,dict(bins=buckets,source_ties=zero,pairs=pairs)


def criteria(stats):
    profiles = dict(especializacion=stats["especializacion"]["mean"]>=.4,
                    ic_especializacion=stats["especializacion"]["ci"][0]>0,
                    padres=stats["coincidencia_perfil"]["mean"]>=.5,
                    ventaja=stats["perfil_menos_global"]["mean"]>=1.,
                    ic_ventaja=stats["perfil_menos_global"]["ci"][0]>0)
    global_rank = dict(rho=stats["rho_global"]["mean"]>=.5,ic_rho=stats["rho_global"]["ci"][0]>0,
                       padres=stats["coincidencia_global"]["mean"]>=.5,utilidad=stats["ventaja_padres_global"]["mean"]>0)
    return dict(perfil=profiles,global_arena=global_rank,perfil_reproducible=all(profiles.values()),
                global_reproducible=all(global_rank.values()))


def confirm():
    diag = load_json(OUT/"diagnostico_resultado.json")
    for name in CONFIRM:
        assert load_json(OUT/(name+"_sellado.json"))["registry"]==sha(OUT/"diagnostico_resultado.json")
    panels = [read_panel(name) for name in CONFIRM]
    metrics,edges,prec,detailed,references = [],[],[],[],[]
    for r in RUNS:
        xs = [p[0][r] for p in panels]
        means = [x.mean(axis=(0,1,2,3,4,5)) for x in xs]
        m,parents = independent_panels(*means,[tie(name,r) for name in CONFIRM])
        blocks = np.concatenate([x.mean(axis=(1,2,3,4,5)) for x in xs])
        resolution_metrics,details = resolution(blocks,means)
        detailed.append(dict(run=r,means=[v.tolist() for v in means],blocks=blocks.tolist(),parents=parents,**details))
        metrics.append(m)
        edges.append(sources(np.concatenate(xs)))
        prec.append(resolution_metrics)
        controls = np.concatenate([p[1][r] for p in panels])[:,:,GLOBAL].mean(0)
        references.append(dict(plastico=float(controls[0]),congelado=float(controls[1]),diferencia=float(controls[0]-controls[1])))
    stats = by_lineage(metrics)
    eff = by_lineage(edges)
    primary = diag["prediccion"]
    rivals = {k:paired(np.subtract(eff[primary+"_relativo"]["runs"],eff[k+"_relativo"]["runs"]))
              for k in PRIORITY if k!=primary}
    result = dict(frozen=sha(OUT/"diagnostico_resultado.json"),estadistica=sha(OUT/"registro_estadistico.json"),
                  panels={s:sha(OUT/(s+"_sellado.json")) for s in CONFIRM},
                  estimaciones=stats,fuentes=eff,principal_confirmada=top(eff)==primary,contrastes_fuente=rivals,
                  sensibilidad=by_lineage(prec),fundador=by_lineage(references),criterios=criteria(stats),corridas=detailed)
    commit(OUT/"confirmacion_resultado.json",result)
    print("Confirmación ·",top(eff),"· rho global",round(stats["rho_global"]["mean"],3),
          "· perfiles",round(stats["perfil_menos_global"]["mean"],3),flush=True)
