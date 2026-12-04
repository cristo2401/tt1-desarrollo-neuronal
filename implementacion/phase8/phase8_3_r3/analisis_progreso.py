"""Área bajo el presupuesto completo y comparaciones preespecificadas por genealogía."""
from itertools import product
import numpy as np
from design_r2 import read_group
from diseno81 import commit
from stats_short import effect
from diseno_progreso import ARMS, CUTS, METRICS, METHODS, N, OUT, TASKS, advantage

PRIMARY = (("parciales_r2", (6,7), "r2", "sup"), ("rotadas_apagada",(1,), "apagada","ni"),
           ("convergentes_apagada",(6,), "apagada","ni"), ("tres_apagada",(7,), "apagada","ni"),
           ("arena_encendida",(0,), "encendida","ni"))
SECONDARY = (("progreso_inicial",(6,7),"misma_inicial","sup"),
             ("progreso_posterior",(6,7),"misma_posterior","sup"))


def curves(raw):
    return np.array([[r["score"] for r in row] for row in raw["reads"]], dtype=float).T


def line_at(y, start, weight):
    indices = {0:{0:0,1:1}, 4:{0:2,.5:3,1:4}, 16:{0:5,1:6}}
    return y[indices[start][weight]]


def measure(y, start, weight):
    i = CUTS.index(start)
    mixed = y[[5,6]].mean(0)
    chosen = line_at(y, start, weight)
    area = np.trapezoid(mixed[:i+1],CUTS[:i+1]) + np.trapezoid(chosen[i:],CUTS[i:])
    return [area/96, chosen[-1], np.trapezoid(chosen[4:],CUTS[4:])/80]


def analyse(stamp):
    all_units, all_detail = [], []
    for p in range(N):
        regimes, details = [], []
        for m in METHODS:
            folder = OUT/"vidas"/f"l{p:02d}"/m
            worlds, wdetail = [], []
            for side,rep in product(range(2),range(4)):
                tasks, branch = [], []
                for t in TASKS:
                    raw = read_group(folder/f"s{side}m{rep}_{t}.json.gz")
                    y = curves(raw)
                    vals = [measure(y,*raw["decisions"][a]) for a in ARMS]
                    tasks.append(vals)
                    branch.append(dict(before=advantage(raw["before"]["scores"]), after=advantage(raw["after"]["scores"]),
                                       decisions=[raw["decisions"][a] for a in ARMS], areas=[v[0] for v in vals]))
                worlds.append(tasks)
                wdetail.append(branch)
            regimes.append(np.mean(worlds,axis=0))
            details.append(wdetail)
        all_units.append(regimes)
        all_detail.append(details)
    units = np.asarray(all_units)
    by_line = units.mean(1)[:,:,:,0]
    effects = {}
    for family in (PRIMARY,SECONDARY):
        for name, tasks, ref, kind in family:
            delta = (by_line[:,tasks,0]-by_line[:,tasks,ARMS.index(ref)]).mean(1)
            effects[name] = effect(delta, len(family), kind, -5 if kind=="ni" else 2)
    commit(OUT/"resultados.json",dict(source=stamp, units=units.tolist(), detail=all_detail, arms=ARMS,
           metrics=METRICS, methods=METHODS,tasks=TASKS, effects=effects,
           passed=all(effects[row[0]]["passed"] for row in PRIMARY)))
