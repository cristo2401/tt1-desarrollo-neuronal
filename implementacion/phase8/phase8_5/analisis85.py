"""Inferencia por linaje, recuentos físicos y reproducibilidad."""
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import t
from base72 import load_json, sha
from diseno81 import commit
from desarrollo85 import ARMS, EXTRA
from ensayo85 import HERE, OUT, delta_events, genomes, key, read_family
from relevo85 import BLOCK, ORDER

CONTRASTS = (("mutante","una_mut"),("mutante","cuatro"),("mutante","sin_poda"),("mutante","copia"),
             ("mutante","G0_mutante"))
FIELDS = ("area","final","retornos","media_almacen","pico")


def metrics(row):
    exam = np.array(row["exams"])
    assert exam.shape == (25,3) and np.isfinite(exam).all() and np.all((exam>=0)&(exam<=100))
    curves = [exam[3*b:3*b+4,task] for b,task in enumerate(ORDER)]
    previous = {}
    arrivals = []
    mastered = kept = 0
    for b,task in enumerate(ORDER):
        if task in previous:
            score = float(curves[b][0])
            arrivals.append(score)
            if previous[task] >= 70:
                mastered += 1
                kept += int(score >= 70)
        previous[task] = curves[b][-1]
    # Muestreo común de almacenamiento físico después de cada partida, con eventos a la edad registrada.
    storage = np.full(BLOCK*len(ORDER),row["birth"]["total"])
    for ev in row["events"]:
        storage[ev["age"]-1:] = ev["after"]["total"]
    nums = [np.trapezoid(curves,dx=1/3,axis=1).mean(),exam[-1].mean(),np.mean(arrivals),storage.mean(),storage.max()]
    return np.array(nums),np.array(curves),[mastered,kept]


def interval(x, alpha):
    x = np.asarray(x)
    d = t.isf(alpha/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=float(x.mean()),ci=[float(x.mean()-d),float(x.mean()+d)],
                panels=[float(y.mean()) for y in np.array_split(x,2)], units=x.tolist())


def validate(row, genome, arm, age):
    cp = row["checkpoint"]
    assert row["gene"] == cp["germ"]["genome_hash"] == genome.genome_hash
    assert cp["arm"] == arm and cp["germ"]["parent_ids"] == list(genome.parent_ids)
    assert cp["child"]["phenotype"]["member"]["age"] == age
    expression = [0.]*3 if arm=="neutro" else [genome.values[i] for i in EXTRA]
    expected = [.46+.22*expression[0],round(80+36*expression[1]),.6+.38*expression[2]]
    assert cp["expression"] == expected
    assert row["birth"]["live"] == (list(range(4)) if arm=="cuatro" else [0]) and not row["birth"]["cold"]
    live,cold = row["birth"]["live"],row["birth"]["cold"]
    counts = Counter()
    for event in row["events"]:
        pre,post = event["before"],event["after"]
        assert (pre["live"],pre["cold"]) == (live,cold)
        live,cold = post["live"],post["cold"]
        assert set((k,i) for k,i in event["ops"] if k != "asigna") == set(delta_events(pre,post))
        assert post["active"] == 32 and post["total"] == 16*(1+len(live)+len(cold))
        counts.update(op for op,i in event["ops"])
    assert (live,cold) == (row["end"]["live"],row["end"]["cold"])
    if arm in ("una_mut","una_copia","cuatro","sin_poda"):
        assert not counts["poda"]
    if arm in ("una_mut","una_copia","cuatro"):
        assert not counts["crece"]
    return counts


def analyse(stamp):
    units = np.zeros((16,2,len(ARMS),len(FIELDS)))
    curves = np.zeros((2,len(ARMS),8,4))
    events = defaultdict(Counter)
    retention = defaultdict(lambda:np.zeros(2,int))
    affected = defaultdict(Counter)
    immediate = defaultdict(list)
    parent_events = Counter()
    world_diffs = []
    for p in range(16):
        for side in (0,1):
            family = read_family(p,side,stamp)
            for j,origin in enumerate((0,3)):
                father,clone,mutant = genomes(p,side,origin)
                parent_events.update(validate(family["adults"][str(origin)],father,"mutante",192))
                assert clone.values == father.values and sum(x!=y for x,y in zip(mutant.values,father.values)) == 2
                for v in (0,1):
                    group = family["children"][str(origin)][str(v)]
                    obs = {}
                    for i,arm in enumerate(ARMS):
                        row = group[arm]
                        genome = clone if arm in ("copia","una_copia") else mutant
                        counts = validate(row,genome,arm,384)
                        label = f"{origin}/{arm}"
                        affected[label].update(counts.keys())
                        events[label].update(counts)
                        m,c,r = metrics(row)
                        obs[arm] = m[0]
                        retention[label] += r
                        units[p,j,i] += m/4
                        curves[j,i] += c/64
                        for event in row["events"]:
                            if "pre" in event:
                                keys = "+".join(op for op,source in event["ops"])
                                immediate[f"{label}/{keys}"].append(float(np.mean(event["post"])-np.mean(event["pre"])))
                    world_diffs.append(dict(p=p, side=side, origen=origin, variante=v, areas=obs))
    estimates = {}
    for a,b in CONTRASTS:
        other = units[:,0,0,0] if b=="G0_mutante" else units[:,1,ARMS.index(b),0]
        effect = interval(units[:,1,ARMS.index(a),0]-other,.05/len(CONTRASTS))
        effect["supera"] = bool(effect["mean"]>=2 and effect["ci"][0]>0)
        estimates[b] = effect
    diagnostics = {}
    for a,b,j1,j2 in (("mutante","neutro",1,1), ("historico","historico",1,0),
                       ("una_mut","una_copia",1,1)):
        diagnostics[f"{j1}/{a}-{j2}/{b}"] = interval(units[:,j1,ARMS.index(a),0]-units[:,j2,ARMS.index(b),0],.05)
    result = dict(diagnostics=diagnostics,stamp=stamp,fields=FIELDS,arms=ARMS,units=units.tolist(),means=units.mean(0).tolist(),
                  curves=curves.tolist(),contrasts=estimates,events=dict(events),affected=dict(affected),
                  retention={k:v.tolist() for k,v in retention.items()},adult_events=parent_events,
                  immediate={k:dict(n=len(v),mean=float(np.mean(v))) for k,v in immediate.items()},
                  worlds=world_diffs,adults=64,children=1024,practice=64*192+1024*384)
    commit(OUT/"resultados.json",result)
    return result


def number(x):
    return f"{x:.2f}".replace(".",",")


def report(r):
    from matplotlib import pyplot as plt
    c = np.array(r["curves"])[1].mean(-1)
    fig, ax = plt.subplots(figsize=(8,4),layout="constrained")
    for arm,label in (("mutante","Desarrollo completo"),("sin_poda","Sin poda"),("cuatro","Cuatro preasignadas"),
                      ("una_mut","Una rama"),("historico","Histórico")):
        ax.plot(np.arange(8),c[ARMS.index(arm)],marker="o",label=label)
    ax.set_xticks(range(8),[f"{i+1} · {'ABC'[k]}" for i,k in enumerate(ORDER)])
    ax.set(xlabel="Bloque de 48 partidas y tarea",ylabel="Acierto medio en cuatro cortes (%)",ylim=(0,100))
    ax.legend(ncol=2,fontsize=9)
    ax.grid(axis="y",alpha=.25)
    fig.savefig(OUT/"desarrollo.png",dpi=150)
    plt.close(fig)
    lines = ["# 8.5 · Resultados de desarrollo autónomo","","Se completaron 64 vidas parentales y 1.024 vidas filiales en 16 corridas. Cada F2 practicó 384 partidas sin profesor. Las cuatro observaciones emparejadas de cada corrida combinan dos lados y dos variantes de la misma familia de juego. Se ejecutaron 405.504 partidas de práctica entre ambas generaciones, con 40 decisiones por partida. Los exámenes congelados enumeran la distribución uniforme del juego.","","![Curvas en las distintas visitas](artifacts/desarrollo.png)","","## Descendientes de G3","","| Condición | Área de acierto | Acierto final medio A/B/C | Acierto al volver | Coeficientes almacenados medios |","|---|---:|---:|---:|---:|"]
    names = ("Mutante completo","Copia completa","Mutante de una rama","Copia de una rama","Cuatro preasignadas","Sin poda","Expresión neutralizada","Histórico prolongado")
    for label,vals in zip(names,r["means"][1],strict=True):
        lines.append("| "+" | ".join([label,*map(number,vals[:4])])+" |")
    lines += ["","## Contrastes principales","","Cada fila resta el comparador al mutante completo de ascendencia G3. Los intervalos simultáneos de 95 % usan la variación entre 16 corridas y condicionan sobre el diseño de mundos. Se fijó una ventaja práctica mínima de dos puntos y un límite inferior positivo.","","| Comparador | Diferencia de área | IC simultáneo | Paneles | Cumple |","|---|---:|---:|---:|---|"]
    for name,label in zip((b for a,b in CONTRASTS),("Una rama","Cuatro preasignadas","Sin poda","Copia genética","Ascendencia G0"),strict=True):
        d = r["contrasts"][name]
        lines.append(f"| {label} | {number(d['mean'])} | {number(d['ci'][0])} a {number(d['ci'][1])} | {number(d['panels'][0])} / {number(d['panels'][1])} | {'Sí' if d['supera'] else 'No'} |")
    lines += ["","## Cambios físicos y conservación","","| Condición G3 | Crecimientos | Podas definitivas | Vidas con poda / 64 | Regresos competentes conservados / elegibles |","|---|---:|---:|---:|---:|"]
    for arm,label in zip(ARMS,names,strict=True):
        k = f"3/{arm}"
        ev = r["events"][k]
        prev,kept = r["retention"][k]
        lines.append(f"| {label} | {ev.get('crece',0)} | {ev.get('poda',0)} | {r['affected'][k].get('poda',0)} | {kept}/{prev} |")
    lines += ["","La retención cuenta retornos con al menos 70 % en el examen de salida de la visita anterior a esa tarea. Los denominadores dependen del método. En el controlador histórico se cuenta como pérdida definitiva también la expulsión del archivo cuando es reemplazado. En el controlador nuevo toda poda borra físicamente pesos residentes. Los registros identifican rama y edad y conservan las puntuaciones inmediatamente antes y después de cada intervención del controlador nuevo, con el gradiente ya aplicado en ambos extremos.","","## Alcance","","Los bloques de ADN son instrucciones parametrizadas que controlan crecimiento, inicialización y poda de residuales lineales. El reloj y las operaciones disponibles son fijos. La variación en esos bloques se introdujo en F1 y se transmitió a F2. Las generaciones históricas G0 y G3 sólo habían evolucionado tasa y margen. Las mutaciones filiales se sortearon sin selección por aptitud. Los cuatro residentes preasignados tienen el mismo techo de 80 coeficientes y el mismo coste activo de 32; la memoria del controlador y del optimizador se contabiliza fuera de esos coeficientes. Las balizas y la firma son observables. La prueba cubre transferencia entre contextos dentro de este juego. Los resultados de M8 conservan su alcance.","","[Protocolo](PROTOCOLO.md) · [Resultados por linaje y eventos](artifacts/resultados.json) · [Auditoría](artifacts/auditoria.json) · [Reproducción](README.md)"]
    lines += ["","## Diagnósticos secundarios","","Diferencias de área emparejadas, con intervalos individuales exploratorios del 95 %.","","| Comparación | Media | Intervalo |","|---|---:|---:|"]
    for label,d in zip(("Expresar los tres loci frente a neutralizarlos en el mutante G3",
                        "Control histórico prolongado de ascendencia G3 frente a G0",
                        "Mutante frente a copia en una sola rama, ascendencia G3"),
                        r["diagnostics"].values(),strict=True):
        lines.append(f"| {label} | {number(d['mean'])} | {number(d['ci'][0])} a {number(d['ci'][1])} |")
    lines += ["","La interpretación de las mutaciones compara el efecto medio de la distribución aplicada. Una mutación individual puede ayudar en un contexto y perjudicar en otro. Las comparaciones de edad y parentesco usan ramas aprendidas durante la propia vida de cada hijo."]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
