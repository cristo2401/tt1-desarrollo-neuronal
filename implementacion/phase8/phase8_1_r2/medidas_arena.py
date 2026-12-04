"""Puntuaciones por visita y selección de progenitores sin consultar el panel de destino."""
from itertools import combinations

import numpy as np
from analisis81 import paired
from diseno81 import CUTS, RUNS, SIZE
from fiabilidad_r1 import rho

TASKS = ("norte","sur","recoleccion")
VISITS = ("norte_primera","sur_primera","recoleccion_primera","norte_retorno","sur_retorno")
FEATURES = (*TASKS,*VISITS,"global","igual","retencion")
WEIGHT = np.array([.4,.4,.2])
PAIRS = tuple(combinations(range(SIZE),2))


def features(curves,order,retention):
    curves = np.asarray(curves,dtype=float)
    if curves.shape!=(5,len(CUTS)) or sorted(order[:3])!=[0,1,2] or sorted(order[3:])!=[0,1]:
        raise ValueError("el currículo debe tener tres primeras visitas y dos retornos")
    blocks = np.trapezoid(curves,CUTS,axis=1)/96
    visits = np.array([blocks[list(order[:3]).index(t)] for t in range(3)]+
                      [blocks[3+list(order[3:]).index(t)] for t in range(2)])
    tasks = np.array([(visits[0]+visits[3])/2,(visits[1]+visits[4])/2,visits[2]])
    return np.r_[tasks,visits,blocks.mean(),tasks.mean(),retention]


def residual(tasks):
    return tasks-tasks.mean(1,keepdims=True)-tasks.mean(0,keepdims=True)+tasks.mean()


def select(table,method,ties):
    task = table[:,:3]
    deficit = np.maximum(0.,40.-table[:,-1])
    legacy = table[:,FEATURES.index("global")]
    equal = task.mean(1)
    if method=="perfil":
        def pair_key(pair):
            a,b = pair
            return (deficit[a]+deficit[b],-np.maximum(task[a],task[b]).mean(),
                    -(legacy[a]+legacy[b]),*sorted((ties[a],ties[b])))
        parents = min(PAIRS,key=pair_key)
    else:
        if method not in ("global","igual"):
            raise ValueError(method)
        scores = legacy if method=="global" else equal
        parents = tuple(np.lexsort((ties,-scores,deficit))[:2])
    a,b = sorted(parents,key=lambda j:ties[j])
    assigned = np.where(task[a]>=task[b],a,b)
    return [int(a),int(b)],assigned.tolist()


def independent_panels(left,right,ties):
    out = {}
    for j,name in enumerate(FEATURES):
        out["rho_"+name] = rho(left[:,j],right[:,j])
    specific = [residual(t[:,:3]) for t in (left,right)]
    for j,name in enumerate(TASKS):
        out["residuo_"+name] = rho(specific[0][:,j],specific[1][:,j])
    out["especializacion"] = float(np.mean([out["residuo_"+t] for t in TASKS]))
    details = {}
    for method in ("global","igual","perfil"):
        parents, routes, coverage, advantage, relative = [],[],[],[],[]
        for p,(train,test) in enumerate(((left,right),(right,left))):
            selected,assigned = select(train,method,ties[p])
            parents.append(selected)
            routes.append(assigned)
            held = test[assigned,np.arange(3)].mean()
            coverage.append(float(held))
            advantage.append(float(held-test[:,:3].mean()))
            relative.append(float(test[selected,-3].mean()-test[:,-3].mean()))
        out["coincidencia_"+method] = len(set(parents[0])&set(parents[1]))/2
        out["cobertura_"+method] = float(np.mean(coverage))
        out["ventaja_dirigida_"+method] = float(np.mean(advantage))
        out["ventaja_padres_"+method] = float(np.mean(relative))
        details[method] = dict(parents=parents,assignments=routes,held_scores=coverage)
    out["perfil_menos_global"] = out["cobertura_perfil"]-out["cobertura_global"]
    out["perfil_menos_igual"] = out["cobertura_perfil"]-out["cobertura_igual"]
    return out,details


def by_lineage(rows):
    if len(rows)!=len(RUNS):
        raise ValueError("la unidad de réplica es la genealogía")
    return {k:paired([row[k] for row in rows]) for k in rows[0]}
