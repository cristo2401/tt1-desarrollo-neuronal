"""Informe, figura de efectos y cierre verificable de 8.1-R4."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from base72 import atomic_text, load_json, sha
from diseno81 import commit
from diseno_r4 import ANCHORS, ARCH, FIELDS, HERE, LINES, METHODS, OUT, PANELS, PREV, SCREEN, SIZE
from estadistica_r4 import equal_panels, interval
from informe_arena import ci, k, n, sign
from retorno_r4 import POLICIES
from seleccion_r4 import record_path
from birth80 import MARGIN, RATE

NAMES = dict(curva="Curva de aprendizaje", terminal="Marcador terminal", por_tasa="Menor tasa heredada",
             deriva="Deriva", solo_tasa="Curva con margen fijo")
POLICY = dict(normal="Margen 1", alto="Margen 20", apagado="Reactivación deshabilitada", copia="Copia de margen 1")
STAGES = ("seleccion_g0", "seleccion_g1", *PANELS, *ARCH)
STAGE_NAMES = ("Selección G0", "Selección G1", "Descendientes A", "Descendientes B", "Retornos A", "Retornos B")


def fmt_stat(obj):
    return "Sin estimación" if obj["ci"] is None else sign(obj["mean"]) + " " + ci(obj)


def chart(result):
    evolution, archive = result["evolution"], result["archive"]
    fig, axs = plt.subplots(1,2,figsize=(12.8,5.7),gridspec_kw={"width_ratios":[1.13,1]})
    fig.subplots_adjust(left=.17,right=.965,top=.77,bottom=.28,wspace=.71)
    fig.suptitle("¿Qué se transmite al seleccionar y qué aporta volver a una rama?",
                 x=.035,y=.965,ha="left",fontsize=17.5,weight="bold",color="#1e3945")
    fig.text(.036,.875,"MorphoArena pública  ·  dos rondas de selección  ·  dos paneles nuevos",
             fontsize=11,color="#48616b")
    sets = ([evolution["comparisons"][r]["area"] for r in METHODS[1:]],
            [archive["comparisons"][s]["area"] for s in ("normal","apagado")])
    labels = ([NAMES[m] for m in METHODS[1:]], ["Margen 1", "Reactivación\ndeshabilitada"])
    titles = ["Ventaja de seleccionar por curva", "Ventaja de usar margen 20"]
    colors = ("#136c79", "#ac582e")
    for j, (ax, estimates, categories, color) in enumerate(zip(axs, sets, labels, colors, strict=True)):
        ax.axvspan(-2,2,color="#f1f1ea",zorder=0)
        ax.axvline(0,color="#66757b",lw=1)
        for y, est in enumerate(estimates):
            if est["ci"] is None:
                ax.text(.05,y,"Sin estimación",va="center")
                continue
            lo,hi = est["ci"]
            ax.errorbar(est["mean"],y,xerr=[[est["mean"]-lo],[hi-est["mean"]]],fmt="o",markersize=7,
                        ecolor=color,color=color,capsize=4,elinewidth=2,zorder=3)
            ax.annotate(sign(est["mean"]),(est["mean"],y),xytext=(0,10),textcoords="offset points",
                        ha="center",fontsize=9,color=color)
        ax.set_yticks(range(len(categories)),categories)
        ax.set_ylim(len(categories)-.45,-.65)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:n(v,int(bool(v%1)))))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="x",alpha=.16)
        ax.set_title(titles[j],loc="left",fontsize=12,weight="bold",pad=16)
        ax.set_xlabel(["Cambio de área entre G0 y G2 (puntos)","Área durante los dos retornos (puntos)"][j],labelpad=10)
        ax.tick_params(axis="y",length=0)
    count = [archive["panels"][p]["eligible"] for p in ARCH]
    fig.text(.036,.109,f"La selección se compara en {LINES} linajes. Los retornos se comparan en {sum(count)} mundos con archivo entre {2*SCREEN} cribados.",
             fontsize=9,color="#435963")
    fig.text(.036,.055,"Barras con cobertura simultánea del 95 % dentro de cada prueba. La franja gris abarca diferencias de −2 a +2 puntos.",
             fontsize=9,color="#435963")
    fig.savefig(OUT/"descendencia.png",dpi=155,metadata={"Software":"TT1 8.1-R4"})
    plt.close(fig)


def selection_table(ev):
    lines = ["## Aprendizaje de todos los descendientes", "",
             "Los ocho miembros de cada cohorte nacieron con el cuerpo y la memoria reiniciados. Todos practicaron 480 partidas. Se evaluaron también copias limpias de los ocho genomas iniciales en los mismos mundos. Cada réplica de la tabla es una población independiente con su propio sorteo de fundadores, mutaciones y mapas.",
             "", "| Regla | Área G0 | Área G2 | Cambio G2−G0 | Área hasta la partida 24 en G2 | Tiempo hasta criterio en G2 | Visitas que llegan al criterio | Retención G2 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i,m in enumerate(METHODS):
        g0,g2 = ev["stats"][m]["g0"],ev["stats"][m]["g2"]
        lines.append(f"| {NAMES[m]} | {n(g0['area']['mean'])} | {n(g2['area']['mean'])} | {sign(g2['area']['mean']-g0['area']['mean'])} | {n(g2['temprana']['mean'])} | {n(g2['tiempo']['mean'])} | {n(g2['alcanza']['mean'],1)} % | {n(g2['retencion']['mean'])} |")
    lines += ["", "El tiempo es la media de partidas de práctica necesarias para observar dos cortes consecutivos con al menos 60 puntos en las tres primeras adquisiciones. Las visitas que agotan el horizonte reciben 96 partidas. El porcentaje contiguo permite distinguir los casos censurados. El área temprana promedia los cinco tramos y la retención puntúa las dos habilidades distintas de la última.",
              "", "| Elegir por curva frente a | Ventaja de cambio en A | En B | Cambio medio e IC simultáneo del 95 % | Diferencia de retención final | Cumple el criterio completo |",
              "|---|---:|---:|---:|---:|:---:|"]
    for m in METHODS[1:]:
        c = ev["comparisons"][m]
        lines.append(f"| {NAMES[m]} | {sign(c['panels'][0])} | {sign(c['panels'][1])} | {fmt_stat(c['area'])} | {sign(c['retention']['mean'])} | {'Sí' if c['passed'] else 'No'} |")
    lines += ["", "Los intervalos emparejados se calculan con 20 linajes y protegen los cuatro contrastes. El umbral práctico es 2 puntos, junto con signo favorable en ambos paneles, retención y controles. La regla por tasa escoge los valores más bajos sin consultar marcadores. La búsqueda con margen fijo también selecciona por curva y sólo muta la tasa. Los cinco brazos reciben la misma práctica y los mismos exámenes por plaza.",
              "", "| Regla | Tasa media heredada en G2 | Margen medio heredado en G2 | Linajes que comparten ambos padres con curva en G0 | En G1 |",
              "|---|---:|---:|---:|---:|"]
    plans = [[load_json(record_path(r,g)) for r in range(LINES)] for g in range(2)]
    for m in METHODS:
        genes = [p["values"] for row in plans[1] for p in row["rules"][m]["descendencia"]]
        # En G1 las plazas pueden representar genomas diferentes entre reglas.
        overlap = []
        for stage in plans:
            same = 0
            for row in stage:
                def vectors(method):
                    d = row["rules"][method]
                    return sorted(tuple(d["population"][i]["values"]) for i in d["parents"])
                same += vectors("curva") == vectors(m)
            overlap.append(same)
        rates, margins = [.9*2**g[RATE] for g in genes],[20**g[MARGIN] for g in genes]
        lines.append(f"| {NAMES[m]} | {n(np.mean(rates),3)} | {n(np.mean(margins),2)} | {overlap[0]}/{LINES} | {overlap[1]}/{LINES} |")
    lines += ["", "La coincidencia exige igualdad de ambos vectores genéticos, aunque los nombres de los individuos sean distintos. El pedigrí guarda cada selección, los valores parentales y las innovaciones compartidas entre métodos. [Padres G0](artifacts/padres_g0_sellado.json) · [Padres G1](artifacts/padres_g1_sellado.json)"]
    sample, anchors = np.asarray(ev["sample"]), np.asarray(ev["anchors"])
    fixed = anchors[:, :, ANCHORS.index("lenta"), 0]
    founder = anchors[:, :, ANCHORS.index("fundador"), 0]
    fixed_gap = interval((sample[:, :, 0, 1, 0]-fixed).mean(0))
    founder_gap = interval((sample[:, :, 0, 1, 0]-founder).mean(0))
    lines += ["", f"Como diagnóstico adicional sobre los mismos paneles, fijar la tasa en 0,45 y el margen en 1 produjo {n(fixed.mean())} puntos de área. El fundador original obtuvo {n(founder.mean())}. La población G2 seleccionada por curva quedó a {fmt_stat(fixed_gap)} puntos de la tasa fija de 0,45 y a {fmt_stat(founder_gap)} del fundador. Son diferencias directas de G2 con intervalos nominales del 95 %. Los cuatro contrastes primarios anteriores evalúan el cambio desde G0."]
    return lines


def match_section(ev):
    matched = ev["matched"]
    rows = matched["rows"]
    lines = ["## Padres de marcador terminal parecido", ""]
    if not rows:
        return lines+["Ningún linaje produjo una pareja con retención de al menos 40, marcadores terminales a menos de dos puntos y preferencias opuestas según área y marcador. Se conserva este resultado de cobertura."]
    selection = np.mean([r["selection"] for r in rows],axis=0)
    outside = np.asarray([r["exterior"] for r in rows])
    exterior = matched["stats"]
    line_wins = int((outside.mean(1)[:,0] > 0).sum())
    lines += [f"Se encontraron {len(rows)} parejas elegibles entre {LINES} linajes. En la selección, el padre con mejor curva aventajaba al otro en {sign(selection[0])} puntos de área y terminaba con {sign(selection[1])} puntos de marcador. Los identificadores de ambas opciones quedaron congelados en G0. Las vidas exteriores son copias nacidas por transmisión de esos progenitores y comenzaron desde cero.",
              "", "| Elección por curva dentro de la pareja | Panel A | Panel B | Promedio exterior e IC nominal del 95 % |",
              "|---|---:|---:|---:|"]
    for k0,i in (("Área",0),("Marcador terminal",1),("Área temprana",3),("Partidas hasta criterio",4)):
        lines.append(f"| {k0} | {sign(outside[:,0,i].mean())} | {sign(outside[:,1,i].mean())} | {fmt_stat(exterior[FIELDS[i]])} |")
    lines += ["", f"En {line_wins} de {len(rows)} linajes la diferencia exterior de área favoreció al hijo del padre con mejor curva. Esta comparación mide si la distinción que permitió seleccionar la pareja vuelve a aparecer en mapas nuevos. La exigencia registrada para interpretar el intervalo es de ocho linajes."]
    return lines


def extra_archive(arc):
    raw = [np.asarray(arc["panels"][panel]["raw"], dtype=float).reshape(-1,4,8) for panel in ARCH]
    contrasts = {}
    for left, right in ((1,0), (1,2), (2,0)):
        differences = [v[:,left,0]-v[:,right,0] for v in raw]
        pooled = np.concatenate(differences)
        contrasts[POLICIES[left]+"_"+POLICIES[right]] = dict(
            effect=equal_panels(differences, .05/3), panels=[interval(x) for x in differences],
            wins=int((pooled>1e-12).sum()), ties=int((np.abs(pooled)<=1e-12).sum()), n=len(pooled))
    totals = {p:dict(wakes=int(sum(v[:,i,6].sum() for v in raw)),
                     lives=int(sum((v[:,i,6]>0).sum() for v in raw))) for i,p in enumerate(POLICIES)}
    return dict(source=sha(OUT/"resultado.json"), exploratory=True, family=3, comparisons=contrasts, activity=totals)


def returns_section(arc, extra):
    a,b = [arc["panels"][p] for p in ARCH]
    lines = ["## ¿Cuándo ayuda reactivar una rama?", "",
             f"Se cribaron todos los {2*SCREEN} prefijos previstos. En el panel A llegaron al primer retorno con archivo {a['eligible']} de {SCREEN} fundadores, y en el B, {b['eligible']} de {SCREEN}. Los cuatro cuerpos de cada bifurcación compartían los mismos pesos, fichas, experiencia y archivo al terminar la partida 288. En {a['exposed_first']+b['exposed_first']} de esos mundos la fuente archivada había intervenido al menos una vez en la práctica de la primera patrulla que volvía.",
             "", "| Política durante los retornos | Área A | Área B | Puntos al llegar | Área temprana | Retención | Reactivaciones por mundo |",
             "|---|---:|---:|---:|---:|---:|"]
    for i,p in enumerate(POLICIES):
        if a["means"] is None or b["means"] is None:
            continue
        xa,xb = np.array(a["means"][i]),np.array(b["means"][i])
        mean = (xa+xb)/2
        lines.append(f"| {POLICY[p]} | {n(xa[0])} | {n(xb[0])} | {n(mean[1])} | {n(mean[2])} | {n(mean[3])} | {n(mean[6],1)} |")
    lines += ["", "El marcador al llegar usa el examen congelado inmediatamente anterior a practicar en cada retorno. La columna de reactivaciones cuenta intercambios ejecutados en práctica. El control deshabilitado sigue pudiendo guardar ramas y actualizar pesos y conserva las opciones nativas restantes.",
              "", "| Margen 20 frente a | Diferencia A | Diferencia B | Diferencia media e IC simultáneo del 95 % | Ventaja ≥2 confirmada | Equivalencia dentro de ±2 |",
              "|---|---:|---:|---:|:---:|:---:|"]
    for ref in ("normal","apagado"):
        c = arc["comparisons"][ref]
        pa,pb = c["panels"]
        va,vb = [sign(v["mean"]) if v["n"] else "Sin datos" for v in (pa,pb)]
        lines.append(f"| {POLICY[ref]} | {va} | {vb} | {fmt_stat(c['area'])} | {'Sí' if c['benefit'] else 'No'} | {'Sí' if c['equivalence'] else 'No'} |")
    lines += ["", "Se asigna el mismo peso a cada panel y se usan varianzas independientes de los mundos de cada panel. Se exigían ocho mundos elegibles por panel. La equivalencia requiere que ambos extremos del intervalo estén dentro de ±2 puntos. La diferencia causal informada se aplica a organismos que ya tienen archivo al volver a una habilidad. [Todas las bifurcaciones y marcadores](artifacts/resultado.json)"]
    add = extra["comparisons"]["apagado_normal"]
    usage = extra["activity"]
    lines += ["", "### Comparación adicional entre el acceso original y deshabilitar la reactivación", "",
              f"Después de ver los resultados registrados se calcularon las tres comparaciones posibles entre las políticas, corrigiendo los tres intervalos a la vez. Deshabilitar la reactivación frente al margen 1 dio {fmt_stat(add['effect'])} puntos. Ganó en {add['wins']} de {add['n']} mundos. El margen 1 reactivó ramas {k(usage['normal']['wakes'])} veces, y el margen 20 lo hizo {k(usage['alto']['wakes'])} veces en {usage['alto']['lives']} mundos. Este diagnóstico localiza una pérdida asociada a la política de acceso original en estos cuerpos. Queda pendiente identificar qué intercambios concretos desplazaron una rama más útil. [Comparaciones adicionales y recuento de acciones](artifacts/comparacion_archivo_adicional.json)"]
    return lines


def resources(ev, audit):
    counts = audit["counts"]
    lines = ["## Cobertura y comprobaciones", "",
             f"En el panel A, el fundador que podía practicar aventajó al congelado en {n(ev['plastic_gap'][0])} puntos de área. En B la ventaja fue de {n(ev['plastic_gap'][1])}. Los contrastes de la tasa 0,45 frente a 1,80 fueron {sign(ev['reference_gap'][0])} y {sign(ev['reference_gap'][1])} en los dos paneles. La copia neutral ejecutada aparte reprodujo los mismos exámenes, huellas de práctica y estados corporales que el fundador.",
             "", "| Etapa | Vidas lógicas completas | Vidas físicas completas | Práctica simulada | Partidas de examen | Tiempo de pared, min |",
             "|---|---:|---:|---:|---:|---:|"]
    for s,label in zip(STAGES,STAGE_NAMES,strict=True):
        c=counts[s]
        time=load_json(OUT/(s+"_tiempo.json"))
        lines.append(f"| {label} | {k(c['logical']) if 'logical' in c else 'Por prefijo'} | {k(c['physical']) if 'physical' in c else 'Por bifurcación'} | {k(c['practice'])} | {k(c['exams'])} | {n(time['wall_s']/60,1)} |")
    total = lambda field: sum(c.get(field,0) for c in counts.values())
    by_rule = 2*LINES*SIZE*12
    ret_worlds = sum(counts[p].get("eligible",0) for p in ARCH)
    lines += ["", f"Cada método recibió {k(by_rule)} vidas lógicas en las dos rondas de selección, y {k(2*LINES*SIZE*8)} al comparar su población inicial y final en ambos paneles. En la campaña evolutiva hubo {k(total('logical'))} exposiciones completas y se simularon {k(total('physical'))} trayectorias completas distintas o controles independientes. Se comparte una trayectoria sólo cuando los vectores coinciden y el nacimiento y la plasticidad son iguales. La criba sumó 512 prefijos y {k(ret_worlds*4)} continuaciones. Se ejecutaron {k(total('practice'))} partidas de práctica o exposición y {k(total('exams'))} exámenes individuales en total.",
              "", f"Se usó la CPU de 16 núcleos con el entorno Mamba del proyecto y el mismo simulador vectorizado que R3. Los tramos consumieron {n(total('cpu_sec')/3600,2)} horas de CPU acumulada. La auditoría verificó {k(total('states'))} estados, los {k(audit['offspring'])} nacimientos con su pedigrí y {k(sum(audit['keys'][s] for s in STAGES))} semillas exógenas nuevas, disjuntas de las comprobadas en R1, R2 y R3. Reconstruyó marcadores desde los márgenes de las partidas en ambos asientos y reprodujo tramos físicos. [Auditoría](artifacts/auditoria.json) · [Instrucciones de reproducción](README.md)"]
    return lines


def interpretation(ev, arc):
    curve, terminal, rate, drift = [ev["stats"][m]["g2"] for m in ("curva","terminal","por_tasa","deriva")]
    diff = ev["comparisons"]
    retained = ev["matched"]
    standard, blocked = (arc["comparisons"][m] for m in ("normal","apagado"))
    eligible = [arc["panels"][p]["eligible"] for p in ARCH]
    intro = [
        f"**Seleccionar padres por su curva mejoró a los hijos frente a la deriva en {n(diff['deriva']['area']['mean'])} puntos de área.** El intervalo simultáneo del 95 % fue {ci(diff['deriva']['area'])} y la diferencia fue favorable en los dos paneles. Su magnitud quedó por debajo de los 2 puntos fijados para esta comparación. Frente a elegir padres por marcador terminal, la diferencia fue {fmt_stat(diff['terminal']['area'])} puntos. Ese intervalo excluye una ventaja de 2 puntos en cualquiera de los sentidos.",
        "",
        f"**Elegir directamente las tasas más bajas produjo la mayor área media en G2**, {n(rate['area']['mean'])}, frente a {n(curve['area']['mean'])} por curva, {n(terminal['area']['mean'])} por marcador terminal y {n(drift['area']['mean'])} por deriva. La comparación curva menos tasa fue {fmt_stat(diff['por_tasa']['area'])}. El intervalo incluye una diferencia de cero. La población sólo puede heredar variaciones de tasa y margen.",
        "",
        f"**Las diferencias entre padres de marcador parecido se atenuaron en sus hijos.** En {len(retained['rows'])} linajes se pudo fijar una pareja antes de abrir el exterior. El hijo del padre preferido por la curva ganó {fmt_stat(retained['stats']['area'])} puntos de área frente al de su pareja. En G2, sobre las poblaciones completas, el tiempo restringido hasta criterio fue {n(curve['tiempo']['mean'])} partidas para curva y {n(terminal['tiempo']['mean'])} para terminal. Alcanzaron el criterio el {n(curve['alcanza']['mean'],1)} % y el {n(terminal['alcanza']['mean'],1)} % de las primeras visitas, respectivamente.",
        "",
        f"**La prueba de memoria dispuso de {sum(eligible)} cuerpos con una rama archivada antes del retorno**, entre 512 prefijos fijados de antemano. Desde el mismo cuerpo, subir el margen de 1 a 20 cambió el área de retorno en {fmt_stat(standard['area'])} puntos. Frente a guardar las ramas y deshabilitar su reactivación, el cambio fue {fmt_stat(blocked['area'])} puntos. [Diseño y criterios registrados](PROTOCOLO.md)",
    ]
    decision = [
        "Cerraría la comparación de reglas en esta arena pública. La selección por curva obtiene una ganancia pequeña frente a la deriva y no alcanza el criterio frente a ninguna de las cuatro alternativas. Ajustar la tasa es una referencia competitiva que cualquier mecanismo evolutivo posterior debería superar. El resultado describe 20 poblaciones, dos rondas y dos loci. La capacidad de producir mejores aprendices frente a rivales que evolucionan sigue abierta.",
        "",
    ]
    if blocked["benefit"]:
        decision.append("En los retornos, el umbral alto añade una ventaja práctica frente a guardar las ramas sin reactivarlas. Esta evidencia apoya probar el mismo mecanismo con rivales cambiantes y medir por separado su efecto cuando se dispone de archivo.")
    elif blocked["equivalence"]:
        decision.append("En los retornos, el margen alto y la reactivación deshabilitada quedan dentro de la banda de equivalencia fijada. Esto limita cuánto cabe atribuir a despertar ramas en este currículo. La siguiente prueba puede incluir rivales en los que recuperar una habilidad archivada sea decisivo.")
    elif blocked["area"]["ci"] is not None and blocked["area"]["ci"][1] < 0:
        decision.append("Guardar las ramas y deshabilitar su reactivación dio mayor área que el margen 20 en este currículo. Conviene conservar ese control cuando cambien los rivales y separar el coste de desplazar una rama residente del beneficio de despertar la archivada.")
    else:
        decision.append("La comparación con reactivación deshabilitada deja abierta la utilidad específica del margen 20. El contraste adicional mostró una pérdida al usar la reactivación original. En un nuevo currículo mediría por separado si la rama archivada todavía resuelve la habilidad que vuelve y cuánto cuesta desplazar la rama que ocupa su plaza. Esa comprobación distinguiría dos posibles causas del mismo descenso.")
    decision += ["", "La extensión propuesta es un piloto 8.2 de coevolución con jueces públicos comunes, poblaciones independientes y rivales congelados como control. Mantendría la tasa fija 0,45, la selección por tasa y el control de archivo deshabilitando sólo la reactivación como referencias. La validación reservada M8 corresponde a 8.4. [Plan de Phase 8](../PLAN.md)"]
    return intro, decision


def manifest():
    files = [p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py",".md",".sh")]
    files.extend(p for p in OUT.rglob("*") if p.is_file() and p.name!="cierre.json" and p.suffix in (".gz",".json",".png"))
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(files)}


def report():
    result = load_json(OUT/"resultado.json")
    audit = load_json(OUT/"auditoria.json")
    if not audit["verified"] or audit["result"]!=sha(OUT/"resultado.json"):
        raise ValueError("la auditoría no corresponde a la campaña")
    evolution, arc = result["evolution"],result["archive"]
    extra = extra_archive(arc)
    commit(OUT/"comparacion_archivo_adicional.json", extra)
    intro, decision = interpretation(evolution, arc)
    lines = ["# 8.1-R4 · ¿Qué selección produce mejores aprendices?", "", *intro, "",
             "![Comparación de las reglas de selección y de las políticas de retorno](artifacts/descendencia.png)", ""]
    for section in (selection_table(evolution),match_section(evolution),returns_section(arc, extra),resources(evolution,audit)):
        lines += section+[""]
    lines += ["## Decisión", "", *decision, ""]
    chart(result)
    atomic_text(HERE/"RESULTS.md","\n".join(lines))
    commit(OUT/"cierre.json",dict(previous=sha(PREV/"artifacts/cierre.json"),files=manifest()))


def verify():
    from informe_r3 import verify as previous
    previous()
    finished = load_json(OUT/"cierre.json")
    if finished["previous"]!=sha(PREV/"artifacts/cierre.json") or finished["files"]!=manifest():
        raise ValueError("los archivos difieren del cierre de 8.1-R4")
    print("Cierre 8.1-R4 ·",len(finished["files"]),"archivos verificados",flush=True)
