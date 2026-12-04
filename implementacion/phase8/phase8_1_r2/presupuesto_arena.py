"""Comparación secundaria a ocho vidas de arena, el presupuesto exterior por banco de R1."""
from itertools import product

import numpy as np
from base72 import load_json, sha
from diseno81 import RUNS, commit
from diseno_arena import HERE, OUT, tie
from efectos_arena import CONFIRM, read_panel
from medidas_arena import by_lineage, independent_panels


def register_budget():
    return commit(OUT/"registro_presupuesto.json",dict(diagnosis=sha(OUT/"diagnostico_resultado.json"),
                  code=sha(HERE/"presupuesto_arena.py"),eligible_for_decision=False,
                  budgets=[8,64],exam_decks=[1,2],
                  design="cuatro bloques por panel, los dos órdenes por bloque; rotar simétricamente cada celda y lectura admisible"))


def compare():
    stamp=register_budget()
    panels=[read_panel(p)[0] for p in CONFIRM]
    results={}
    for budget,decks in product((8,64),(1,2)):
        rows=[]
        for r in RUNS:
            ties=[tie(p,r) for p in CONFIRM]
            metrics=[]
            corners=list(product((0,1),repeat=3)) if budget==8 else [None]
            for corner in corners:
                for d in ((0,1) if decks==1 else (None,)):
                    means=[]
                    for panel in panels:
                        x=panel[r] if corner is None else panel[r][:,corner[0],corner[1],corner[2]]
                        # En ambos casos las tres últimas dimensiones son lectura, genoma, indicador.
                        selected=x if d is None else np.take(x,[d],axis=-3)
                        means.append(selected.mean(tuple(range(selected.ndim-2))))
                    metrics.append(independent_panels(*means,ties)[0])
            rows.append({k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]})
        results[f"v{budget}_e{decks}"]=by_lineage(rows)
    main=load_json(OUT/"confirmacion_resultado.json")["estimaciones"]
    assert all(np.allclose(v["runs"],main[k]["runs"]) for k,v in results["v64_e2"].items())
    commit(OUT/"presupuestos.json",dict(registry=stamp,confirmation=sha(OUT/"confirmacion_resultado.json"),recipes=results))
