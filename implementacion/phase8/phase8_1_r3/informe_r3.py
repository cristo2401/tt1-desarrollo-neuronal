"""Informe y figura reproducibles a partir de las dos confirmaciones auditadas."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from base72 import atomic_text, load_json, sha
from diseno81 import commit
from diseno_r3 import ARMS, CONFIRM, HERE, LOCI, OUT, PANELS, PREV, key, trials
from informe_arena import ci, k, n, sign

NAMES = {"tasa": "Tasa de aprendizaje", "margen": "Margen de reactivación"}
STYLES = {"tasa": ("#116878", "o"), "margen": ("#a65022", "s")}
BUDGETS = ("vida", "bloque", "cuatro")
WORLD = {"desarrollo": "Desarrollo", "confirmacion_a": "Confirmación A", "confirmacion_b": "Confirmación B"}


def pct(value):
    return "sin dirección fijada" if value is None else n(100 * value, 1) + " %"


def draw(result):
    curves, focal = result["curves"], result["focal"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#253943"})
    fig, (ax, recognition) = plt.subplots(1, 2, figsize=(12.8, 5.65), width_ratios=(1.12, 1))
    fig.subplots_adjust(left=.085, right=.97, top=.77, bottom=.24, wspace=.36)
    fig.suptitle("Qué diferencias heredables distingue MorphoArena", x=.035, y=.973, ha="left",
                 fontsize=20, weight="bold", color="#1c3540")
    fig.text(.036, .877, "Un fundador  ·  48 bloques independientes de confirmación  ·  dos paneles públicos nuevos",
             fontsize=11, color="#455d69")
    ax.axhspan(-2, 2, color="#eef0ed", zorder=0)
    ax.axhline(0, color="#627380", lw=.9)
    recognition.axhline(50, color="#8c9597", lw=1, ls=":")
    recognition.axhline(200/3, color="#617378", lw=1, ls="--")
    for idx, gene in enumerate(LOCI):
        color, marker = STYLES[gene]
        arms = sorted([a for a in ARMS if a.gene == gene or a.name == "fundador"], key=lambda a: a.dose)
        x = np.array([a.dose for a in arms])
        stats = [curves[a.name]["simultaneous"] for a in arms]
        y = np.array([s["mean"] for s in stats])
        intervals = np.array([s["ci"] for s in stats])
        # Desplazamiento horizontal mínimo para distinguir los dos intervalos de cada dosis.
        offset = (idx - .5) * .046
        ax.errorbar(x + offset, y, yerr=np.array([y - intervals[:, 0], intervals[:, 1] - y]),
                    label=NAMES[gene], color=color, marker=marker, ms=6, lw=1.6, capsize=3.5)
        budget = focal[gene]["budget"]
        rates = [np.nan if budget[b]["accuracy"] is None else 100 * budget[b]["accuracy"] for b in BUDGETS]
        recognition.plot(np.arange(3), rates, marker=marker, ms=7, color=color, lw=1.8)
        for j, rate in enumerate(rates):
            if np.isfinite(rate):
                recognition.annotate(n(rate, 1) + " %", (j, rate), xytext=(0, 9 if idx == 0 else -15),
                                     textcoords="offset points", ha="center", color=color, fontsize=9)
    ax.set(title="Efecto sobre la curva de aprendizaje", xlabel="Valor del gen intervenido",
           ylabel="Cambio de área frente al fundador (puntos)")
    ax.set_xticks([-1, -.5, 0, .5, 1], ["−1", "−0,5", "0", "+0,5", "+1"])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    recognition.set(title="Reconocimiento de la dirección prevista", xlabel="Vidas por variante en cada comparación",
                    ylabel="Aciertos con mapas nuevos (%)", xlim=(-.24, 2.24), ylim=(-2, 108))
    recognition.set_xticks([0, 1, 2], ["1 vida", "12 vidas\n1 bloque", "48 vidas\n4 bloques"])
    recognition.set_yticks([0, 25, 50, 200/3, 75, 100])
    recognition.yaxis.set_major_formatter(FuncFormatter(lambda x, p: "66,7" if 66 < x < 67 else str(int(x))))
    for panel in (ax, recognition):
        panel.title.set_fontsize(12)
        panel.title.set_weight("bold")
        panel.set_axisbelow(True)
        panel.grid(axis="y", alpha=.13)
    fig.text(.036, .077, "Los intervalos cubren simultáneamente las ocho dosis al 95 %. La franja marca ±2 puntos.",
             fontsize=9, color="#475966")
    fig.text(.036, .035, "Dosis y signo fijados en desarrollo. Los empates aportan medio acierto. El umbral del 66,7 % se aplica a 12 vidas.",
             fontsize=9, color="#475966")
    fig.savefig(OUT / "dosis.png", dpi=155, metadata={"Software": "TT1 Phase 8.1-R3"})
    plt.close(fig)


def focus_section(result):
    rows = [
        "## ¿Qué efecto se repitió en dos paneles nuevos?", "",
        "Área de aprendizaje en puntos sobre 100. El cambio es variante menos fundador, emparejados en cada mundo. El área resume el rendimiento a lo largo de cinco tramos de práctica. La retención evalúa al final las dos habilidades distintas de la última practicada.", "",
        "| Intervención elegida | Desarrollo | Panel A | Panel B | Cambio confirmado e IC simultáneo del 95 % | Cambio de retención |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for gene in LOCI:
        f = result["focal"][gene]
        a, b = f["panels"]
        rows.append(f"| {NAMES[gene]}, gen {sign(f['dose'])} | {sign(f['dev_delta'])} | {sign(a['mean'])} | {sign(b['mean'])} | {sign(f['observed']['mean'])} {ci(f['observed'])} | {sign(f['retention']['mean'])} |")
    rows += ["", "El intervalo principal corrige las dos comparaciones de esta tabla. Los 48 bloques aportan las observaciones independientes. Las 12 vidas por bloque y los dos exámenes por vida se promedian primero. Las seis series equilibran los órdenes del currículo y comparten un único fundador.",
             "", "| Contraste | Aciertos con 1 vida (576 comparaciones) | Con 12 vidas (48 bloques) | Con 48 vidas (12 grupos) | IC del 95 % al agrupar primero en seis series |",
             "|---|---:|---:|---:|---:|"]
    for gene in LOCI:
        f = result["focal"][gene]
        score = [pct(f["budget"][b]["accuracy"]) for b in BUDGETS]
        rows.append(f"| {NAMES[gene]} | " + " | ".join(score) + f" | {ci(f['six_series'])} |")
    rows += ["", "Los empates aportan medio acierto. El protocolo exige al menos dos tercios con 12 vidas. La lectura de 48 vidas dispone de doce grupos y sirve para describir el efecto del presupuesto. Las dos restantes usan parte de las mismas vidas.",
             "", "## Las ocho dosis frente al mismo fundador", "",
             "| Gen | Valor genético | Valor físico | Área | Cambio e IC simultáneo del 95 % | Retención final | Rendimiento terminal |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS[:9]:
        stats = result["curves"][arm.name]
        if arm.name == "fundador":
            label, value, delta = "Fundador", "0,90 y 1,00", "Referencia"
        else:
            label = NAMES[arm.gene]
            factor = .9 * 2**arm.dose if arm.gene == "tasa" else 20**arm.dose
            value = n(factor, 3).rstrip("0").rstrip(",")
            delta = sign(stats["simultaneous"]["mean"]) + " " + ci(stats["simultaneous"])
        rows.append(f"| {label} | {n(arm.dose, 1)} | {value} | {n(stats['area']['mean'])} | {delta} | {n(stats['retention']['mean'])} | {n(stats['terminal']['mean'])} |")
    rows += ["", "Los intervalos de esta tabla protegen las ocho comparaciones de dosis. En la tasa 1,27 ese ajuste más amplio incluye el cero. El intervalo de la comparación principal, que protege los dos contrastes fijados en desarrollo, lo excluye. El rendimiento terminal promedia las tres habilidades al acabar la vida.",
             "", "| Contraste primario | Primera patrulla norte | Retorno norte | Primera patrulla sur | Retorno sur | Recolección |",
             "|---|---:|---:|---:|---:|"]
    for gene in LOCI:
        f = result["focal"][gene]
        metrics = result["curves"][f["arm"]]["metrics"]
        entries = [sign(metrics[name]["mean"]) for name in ("norte_primera", "norte_retorno", "sur_primera", "sur_retorno", "recoleccion")]
        rows.append(f"| {NAMES[gene]} | " + " | ".join(entries) + " |")
    rows.extend(["", "Estas diferencias por habilidad describen dónde aparece el cambio de la curva. Cada patrulla aparece dos veces y recolección una vez. [Mediciones por bloque y por habilidad](artifacts/resultado.json)"])
    return rows


def archive_breakdown(result):
    """Desglose posterior al cierre de las mediciones, condicionado en el gemelo fundador."""
    arms = [a for a in ARMS if a.gene == "margen"]
    records = {}
    for panel in CONFIRM:
        for trial in trials(panel):
            report = load_json(trial.home() / "resumen.json")
            slot = report["fields"].index("global")
            scores = {r["arm"]: np.mean([deck[slot] for deck in r["metrics"]]) for r in report["rows"]}
            tag = (panel, trial.run, trial.rep)
            if tag not in records:
                records[tag] = [[], []]
            exposed = int(report["neutral"]["legal"] > 0)
            records[tag][exposed].append([scores[a.name] - scores["fundador"] for a in arms])
    groups = sorted(records)
    block_values = [[np.asarray(rows).reshape(-1, len(arms)) for rows in records[g]] for g in groups]
    counts = np.array([[len(rows) for rows in g] for g in block_values])
    totals = np.array([[rows.sum(axis=0) for rows in g] for g in block_values])
    assert np.all(counts.sum(axis=1) == 12) and counts[:, 1].sum() == result["menus"]["vidas_con_menu"]
    resamples = 10000
    rng = np.random.default_rng(key("desglose_archivo", 0))
    panel_indices = [np.array([i for i, g in enumerate(groups) if g[0] == panel]) for panel in CONFIRM]
    sample = np.column_stack([rng.choice(idx, size=(resamples, len(idx))) for idx in panel_indices])
    selected_counts = counts[sample, 1].sum(axis=1)
    if np.any(selected_counts == 0):
        raise ValueError("remuestreo sin oportunidad de reactivación")
    draws = totals[sample, 1].sum(axis=1) / selected_counts[:, None]
    stats = {}
    for i, arm in enumerate(arms):
        summary = {}
        for exposed, label in enumerate(("sin_oportunidad", "con_oportunidad")):
            x = np.concatenate([g[exposed][:, i] for g in block_values])
            summary[label] = dict(n=len(x), mean=float(x.mean()), positive=int((x > 1e-12).sum()),
                                  negative=int((x < -1e-12).sum()), ties=int((np.abs(x) <= 1e-12).sum()))
        summary["ic_con_oportunidad"] = np.quantile(draws[:, i], [.025, .975]).tolist()
        assert np.isclose(totals[:, :, i].sum()/counts.sum(), result["curves"][arm.name]["delta"]["mean"])
        stats[arm.name] = summary
    return dict(source=sha(OUT / "resultado.json"), exploratory=True, replicates=resamples, stats=stats,
                groups=[dict(panel=g[0], series=g[1], block=g[2], counts=c.tolist(), sums=s.tolist())
                        for g, c, s in zip(groups, counts, totals, strict=True)])


def expression_section(result, mech, breakdown):
    menus, counts = result["menus"], result["counts"]
    fixed = mech["margin"]["summary"]
    arena, arrows = fixed["arena_R2"], fixed["flechas_8_0"]
    rate = mech["rate"]
    founder = counts["fundador"]
    rows = ["## Qué hizo cada gen en el organismo", "",
            f"En {k(rate['nonzero'])} de {k(rate['matched'])} primeras actualizaciones hubo gradiente medible. En las cinco tasas se comprobó sobre el vector completo que los pesos cambiaron en la proporción 2^x ante la misma partida. En los mundos nuevos la dosis intermedia elegida de tasa cambió la huella de práctica en {k(counts[result['focal']['tasa']['arm']]['distinto_practica'])} de {k(founder['vidas'])} vidas.",
            "", f"El fundador tuvo {k(menus['legal'])} ocasiones de decidir sobre una rama archivada, repartidas en {k(menus['vidas_con_menu'])} de {k(founder['vidas'])} vidas de confirmación. Ejecutó {k(founder['reactivar'])} reactivaciones. Los cambios a estado fijo cuentan qué habría decidido otra dosis ante exactamente la misma oportunidad. Las últimas dos columnas miden lo que realmente ocurrió al dejar vivir a cada variante.",
            "", "| Margen físico | Decisiones distintas en el mismo estado del fundador | Vidas del fundador con tal decisión | Vidas de la variante con práctica distinta | Con algún examen distinto |",
            "|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        if arm.gene == "margen":
            d = str(arm.dose)
            c = counts[arm.name]
            rows.append(f"| {n(20**arm.dose, 3)} | {k(menus['cambios_'+d])} | {k(menus['vidas_'+d])} | {k(c['distinto_practica'])} | {k(c['distinto_examen'])} |")
    focus = result["focal"]["margen"]["arm"]
    rows += ["", f"En el control físico histórico había archivo en {arena['with_archive']} de {arena['inspected']} estados de MorphoArena y en {arrows['with_archive']} de {arrows['inspected']} de flechas. Al barrer las consignas en esos estados, el margen intermedio elegido cambió {arena['changed'][focus]} de {arena['legal']} decisiones en MorphoArena y {arrows['changed'][focus]} de {arrows['legal']} en flechas. Se ejecutó un par de decisiones divergentes por dosis y banco para verificar que cambiaba el cuerpo. Este barrido fuerza oportunidades de uso, por lo que su frecuencia tiene un denominador distinto de las vidas naturales. [Controles de expresión y testigos de cambio de rama](artifacts/mecanismos.json)",
             "", "### Cuánto influye que exista una oportunidad de reactivar", "",
             "Este desglose exploratorio se añadió después de ver la confirmación. Cada mundo se clasifica por si el fundador llegó a tener una oportunidad de reactivar durante su práctica. Se usa la misma clasificación para las cuatro variantes. Los intervalos descriptivos remuestrean 10.000 veces los bloques completos dentro de cada panel. Las decisiones repetidas de una vida comparten aprendizaje e historia.",
             "", "| Margen | Δ de área en las 502 vidas sin oportunidad | Δ en las 74 con oportunidad (IC del 95 %) | Vidas que mejoran / empeoran / empatan entre esas 74 |",
             "|---:|---:|---:|---:|"]
    for arm in ARMS:
        if arm.gene == "margen":
            detail = breakdown["stats"][arm.name]
            yes = detail["con_oportunidad"]
            interval = ci({"ci": detail["ic_con_oportunidad"]})
            rows.append(f"| {n(20**arm.dose, 3)} | {sign(detail['sin_oportunidad']['mean'])} | {sign(yes['mean'])} {interval} | {yes['positive']} / {yes['negative']} / {yes['ties']} |")
    rows += ["", "El margen de 20 concentró toda su ganancia en las vidas en las que el fundador podía reactivar. Queda por contrastar si un umbral tan alto protege porque evita reactivaciones perjudiciales o si una política que guarda las ramas y prescinde de reactivarlas obtiene una ventaja parecida. [Desglose reproducible por bloque de semillas](artifacts/desglose_archivo.json)"]
    return rows


def selection_section(result):
    sel = result["selection"]
    rows = ["## Qué padres volvieron a rendir en otros mapas", "",
            "En cada panel se eligieron dos de los nueve genomas activos con el mismo presupuesto, primero por área y después por marcador terminal. Ambas reglas priorizan alcanzar 40 puntos de retención. Las puntuaciones de la tabla proceden del panel que la selección desconocía.",
            "", "| Origen → evaluación | Regla | Genomas elegidos | Área exterior | Marcador terminal exterior | Retención exterior |",
            "|---|---|---|---:|---:|---:|"]
    for direction, record in zip(("A → B", "B → A"), sel["full"], strict=True):
        for method, label in (("curva", "Área"), ("terminal", "Terminal")):
            r = record[method]
            names = ", ".join("`" + name + "`" for name in r["parents"])
            rows.append(f"| {direction} | {label} | {names} | {n(r['area'])} | {n(r['terminal'])} | {n(r['retention'])} |")
    diff = sel["block_delta"]
    rows += ["", f"Con paneles completos, seleccionar por área produjo {sign(sel['full_delta'])} puntos medios de área exterior frente a seleccionar por marcador terminal. Al elegir con un solo bloque y evaluar en su pareja independiente, la diferencia fue {sign(diff['mean'])}, IC del 95 % {ci(diff)}, sobre {diff['n']} parejas. Los dos sentidos de cada pareja se promediaron antes de calcular el intervalo. Son nueve variantes conocidas. Una comparación entre descendientes a lo largo de varias generaciones sigue requiriendo un ensayo propio."]
    return rows


def verification_section(result, audit):
    counts = audit["counts"]
    total = lambda field: sum(v[field] for v in counts.values())
    controls = [n(s["mean"]) for s in result["control"]]
    rows = ["## Controles, coste y reproducción", "",
            f"La copia genética neutral tuvo las mismas decisiones, huellas de práctica, exámenes y estados físicos que el fundador en las {k(total('groups'))} condiciones. Congelar el aprendizaje redujo el área media en {controls[0]} puntos en A y {controls[1]} en B. En una vida cada organismo recibió 480 partidas de práctica o exposición y 1.504 partidas de examen, con aprendizaje congelado durante los exámenes.",
            "", "| Etapa | Bloques independientes | Vidas incluidas | Partidas de práctica o exposición | Partidas de examen | Minutos de simulación |",
            "|---|---:|---:|---:|---:|---:|"]
    for stage, reps in PANELS.items():
        c = counts[stage]
        clock = load_json(OUT / (stage + "_tiempo.json"))
        rows.append(f"| {WORLD[stage]} | {6*reps} | {k(c['lives'])} | {k(c['practice'])} | {k(c['exam_games'])} | {n(clock['wall_s']/60, 1)} |")
    partitions = sum(audit["partitions"][p] for p in PANELS)
    rows += ["", f"En total se completaron {k(total('lives'))} vidas, {k(total('practice'))} partidas de práctica o exposición y {k(total('exam_games'))} de examen. Se habilitó el aprendizaje en {k(total('plastic_practice'))} partidas de práctica. Se usó el simulador vectorizado en CPU con 12 trabajadores del entorno Mamba del proyecto. La auditoría reconstruyó los marcadores a partir de los márgenes, comprobó {k(total('states'))} estados y verificó la separación de {k(partitions)} semillas exógenas nuevas respecto de R1, R2 y los demás paneles.",
             "", f"Se reprodujo desde el checkpoint anterior un tramo completo, con once organismos, en cada una de las tres etapas. Se verificaron las {k(audit['statistics']['pairs_verified'])} selecciones de parejas. En un control de transmisión, {len(audit['transmission']['matched'])} descendientes nacieron con el vector genético de su progenitor, cuerpo y memoria reiniciados, y produjeron exactamente la primera actualización esperada. Este control técnico de un nacimiento por genoma queda fuera de los cómputos de la campaña. [Auditoría independiente](artifacts/auditoria.json) · [Reproducción](README.md)"]
    return rows


def conclusions(result):
    rate, margin = (result["focal"][g] for g in LOCI)
    curves = result["curves"]
    slow, fast, strict = (curves[arm]["simultaneous"] for arm in ("tasa_m100", "tasa_p100", "margen_p100"))
    return [
        f"**Subir la tasa de aprendizaje de 0,90 a 1,27 perjudicó al fundador en ambos paneles nuevos.** El área cayó {n(abs(rate['observed']['mean']))} puntos sobre 100, con un intervalo simultáneo del 95 % de {ci(rate['observed'])}. La dirección prevista apareció en {rate['budget']['bloque']['hits']} de 48 bloques y en {rate['budget']['cuatro']['hits']} de 12 grupos de cuatro bloques. La caída en desarrollo había sido de {n(abs(rate['dev_delta']))} puntos. En confirmación quedó por debajo de los 2 puntos exigidos para usar esta dosis como referencia intermedia reproducible.",
        "",
        f"**El margen actúa en partidas reales y su efecto medio depende de la dosis.** Subirlo de 1 a 4,47 habría cambiado {k(result['menus']['cambios_0.5'])} decisiones del fundador en {result['menus']['vidas_0.5']} de sus {result['counts']['fundador']['vidas']} vidas de confirmación. El cambio de área observado fue {sign(margin['observed']['mean'])} puntos, IC {ci(margin['observed'])}. Las dos intervenciones intermedias quedan por debajo del criterio completo fijado en el protocolo.",
        "",
        f"**Las dosis extremas delimitan una escala de efectos.** En las comparaciones secundarias registradas, reducir la tasa a 0,45 dio {sign(slow['mean'])} puntos, IC {ci(slow)}. Duplicarla hasta 1,80 dio {sign(fast['mean'])}, IC {ci(fast)}. Exigir un margen de 20 dio {sign(strict['mean'])}, IC {ci(strict)}. Los intervalos protegen simultáneamente las ocho dosis. La mejora de la tasa más lenta y el daño de la más rápida permiten plantear una prueba de evolución con referencias conocidas.",
        "",
        "Los resultados describen 7.920 vidas de un único fondo genético en MorphoArena pública. El fundador, las ocho variantes y ambos controles compartieron los mismos sorteos. La selección de dosis, el sentido de su efecto y los criterios quedaron fijados antes de abrir los dos paneles de confirmación. [Protocolo](PROTOCOLO.md) · [Elección fijada en desarrollo](artifacts/eleccion.json)",
    ]


def decision(result):
    sel = result["selection"]
    transfers = [x["curva"]["vs_population"] for x in sel["full"]]
    return [
        "## Siguiente prueba dentro de 8.1", "",
        f"Las dos reglas eligieron las mismas tasas, 0,45 y 0,636, en ambos sentidos. La pareja superó en {n(transfers[0])} y {n(transfers[1])} puntos de área al promedio de los nueve genomas en los paneles externos respectivos. Con estos candidatos, un marcador final ya distingue las dos tasas que destaca la curva. La comparación deja abierta la superioridad de elegir por curva cuando los candidatos difieren en rapidez de aprendizaje y llegan a un nivel final parecido.",
        "",
        "Proponemos una 8.1-R4 pequeña, con mundos nuevos, varios linajes y descendientes con cuerpo limpio. La pregunta sería si seleccionar por curva produce hijos que aprenden más rápido que seleccionar por marcador final, por la tasa sola o por deriva, con el mismo presupuesto. Usaríamos 0,45, 0,90 y 1,80 como referencias públicas de sensibilidad, y fijaríamos antes de confirmar una comparación entre candidatos de rendimiento final parecido. Para el margen, proponemos un currículo de retorno en el que el organismo llegue al cambio de rival con una rama archivada, y un control que conserve el archivo con la reactivación deshabilitada. La coevolución 8.2 y el examen reservado M8 siguen pendientes.",
    ]


def manifest():
    files = [p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py", ".sh", ".md")]
    files += [p for p in OUT.rglob("*") if p.is_file() and p.name != "cierre.json" and p.suffix in (".json", ".gz", ".png")]
    return {str(p.relative_to(HERE)): sha(p) for p in sorted(files)}


def report():
    result = load_json(OUT / "resultado.json")
    audit = load_json(OUT / "auditoria.json")
    if not audit["verified"] or audit["result"] != sha(OUT / "resultado.json"):
        raise ValueError("los resultados requieren auditoría")
    mech = load_json(OUT / "mecanismos.json")
    breakdown = archive_breakdown(result)
    commit(OUT / "desglose_archivo.json", breakdown)
    rows = ["# 8.1-R3 · Calibración genética de MorphoArena", ""]
    rows += conclusions(result)
    rows += ["", "![Efecto de cada dosis y frecuencia de reconocer la dirección en entornos nuevos](artifacts/dosis.png)", ""]
    for section in (focus_section(result), expression_section(result, mech, breakdown), selection_section(result), verification_section(result, audit)):
        rows += section + [""]
    rows += decision(result) + [""]
    draw(result)
    atomic_text(HERE / "RESULTS.md", "\n".join(rows))
    commit(OUT / "cierre.json", {"predecessor": sha(PREV / "artifacts/cierre.json"), "files": manifest()})


def verify():
    from informe_arena import verify as verify_parent
    verify_parent()
    closure = load_json(OUT / "cierre.json")
    if closure["predecessor"] != sha(PREV / "artifacts/cierre.json") or closure["files"] != manifest():
        raise ValueError("alguna fuente o producto difiere del cierre de R3")
    print("Cierre 8.1-R3 ·", len(closure["files"]), "archivos verificados", flush=True)
