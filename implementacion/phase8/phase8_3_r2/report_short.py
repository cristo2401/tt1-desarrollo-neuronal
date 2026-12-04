"""Informe, figura y verificación del cierre de la revisión 8.3-R2."""
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from base72 import atomic_text, load_json, sha
from design_r2 import read_group
from design_short import ALPHAS, ARMS, CUTS, HERE, METHODS, N, OUT, PREV, TASKS
from diseno81 import commit
from estadistica_r4 import interval
from informe_arena import ci, k, n, sign

NAMES = ("Arena familiar", "Flechas rotadas", "Una respuesta conservada", "Dos respuestas conservadas",
         "Flechas directas", "Rival alternante")
DISPLAY_X = [0, 4, 4, 8, 16, 16, 24, 40, 64, 96]
CUT_INDICES = [CUTS.index(x) for x in DISPLAY_X]


def learning_chart(expected):
    arms = ("corto", "largo", "on", "off")
    means = np.zeros((2, len(arms), len(DISPLAY_X)))
    contexts = 0
    for p, method in product(range(N), METHODS):
        folder = OUT/"vidas"/f"l{p:02d}"/method
        for row in load_json(folder/"resumen.json")["rows"]:
            for task in (0, 1):
                prefix = f"s{row['side']}m{row['rep']}_{TASKS[task]}"
                records = read_group(folder/(prefix+".json.gz"))["records"]
                curves = np.array([[r["score"] for r in cut] for cut in records]).T
                mix = curves[[6, 8]].mean(0)[CUT_INDICES]
                short, long = row["choices"][task]
                for i, (physical, decision) in enumerate(((3+ALPHAS.index(short), 4),
                        (6+ALPHAS.index(long), 16), (2, 0), (0, 0))):
                    y = curves[physical, CUT_INDICES].copy()
                    if decision:
                        end = DISPLAY_X.index(decision)+1
                        y[:end] = mix[:end]
                    means[task, i] += y
            contexts += 1
    means /= contexts
    np.testing.assert_allclose(np.trapezoid(means, DISPLAY_X, axis=2)/96,
                               expected[:2, [ARMS.index(a) for a in arms], 0], rtol=0, atol=1e-10)
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 5.3), sharey=True)
    fig.subplots_adjust(left=.08, right=.98, bottom=.25, top=.79, wspace=.13)
    fig.suptitle("Cuándo conviene activar la rama heredada", x=.06, y=.96,
                 ha="left", fontsize=19, weight="bold")
    fig.text(.06, .866, "Puntuación en mapas de examen a lo largo de 96 partidas, con el soporte incluido.",
             fontsize=11)
    for task, ax in enumerate(axs):
        ax.axvspan(0, 4, color="#dddddd", alpha=.36)
        ax.axvline(16, color="#777777", lw=.7, alpha=.6)
        for j, (label, color, style) in enumerate((("Decide en 4", "#007668", "-"),
                 ("Decide en 16", "#97600b", "--"), ("Empieza encendida", "#833f63", ":"),
                 ("Empieza apagada", "#325575", "-."))):
            ax.plot(DISPLAY_X, means[task, j], label=label, color=color, ls=style,
                    lw=2.6 if j < 2 else 1.7, marker="o" if j == 0 else None, ms=3.5)
        ax.set_title(NAMES[task], loc="left", fontsize=13, weight="bold")
        ax.set_ylim(-2, 102)
        ax.set_xticks([0, 4, 16, 40, 64, 96])
        ax.set_xlabel("Partidas consumidas")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    axs[0].set_ylabel("Puntuación (0–100)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .07),
               ncol=4, frameon=False)
    fig.text(.06, .03, "Los saltos en 4 y 16 muestran la aplicación de cada decisión. Cada curva promedia 16 genealogías.",
             fontsize=9, color="#3c4f57")
    fig.savefig(OUT/"soporte.png", dpi=150, metadata={"Software": "TT1 8.3-R2"})
    plt.close(fig)


def table(headers, rows):
    return ["| "+" | ".join(headers)+" |", "|---"+"|---:"*(len(headers)-1)+"|",
            *["| "+" | ".join(map(str, row))+" |" for row in rows]]


def contrasts(effects, titles):
    rows = []
    for key, title in titles:
        v = effects[key]
        label = "Exploración del signo" if v["passed"] is None else ("Cumple" if v["passed"] else "Pendiente")
        rows.append([title, sign(v["mean"]), ci(v), *map(sign, v["panels"]), label])
    return table(["Contraste de área", "Δ", "IC simultáneo del 95 %", "Panel A", "Panel B", "Criterio"], rows)


def report():
    data = load_json(OUT/"resultados.json")
    audit = load_json(OUT/"auditoria.json")
    assert audit["verified"] and audit["source"] == sha(OUT/"resultados.json")
    units = np.asarray(data["units"]).mean(1)
    means = units.mean(0)
    adult = np.asarray(data["adult"]).mean((0, 1))
    choices = np.asarray(data["alphas"])
    areas = np.array(audit["context_areas"]).reshape(N, len(METHODS), 8, len(TASKS), len(ARMS))
    eff = data["effects"]
    cost = audit["cost"]
    timer = load_json(OUT/"tiempo.json")
    learning_chart(means)
    texts = []
    def paragraph(text):
        texts.extend([text, ""])
    def rows(lines):
        texts.extend([*lines, ""])
    paragraph("# 8.3-R2 · Cuatro partidas para decidir cómo usar la herencia")
    paragraph("El hijo que decidió tras cuatro partidas y dedicó las otras 92 a aprender recuperó "
              f"{n(eff['recupera_arena']['mean'])} puntos de área en arena familiar y "
              f"{n(eff['recupera_rotadas']['mean'])} en flechas rotadas frente a decidir tras dieciséis. "
              "Cumplió tres de los cuatro criterios principales. En flechas, empezar con la rama apagada "
              "desde el nacimiento aún ofreció una ventaja. Su intervalo deja abierta una pérdida superior "
              "al margen de cinco puntos aceptado de antemano.")
    paragraph("Se conservaron los 96 paquetes parentales sellados y se generaron cuatro mundos nuevos por donante y escenario. "
              "El protocolo emparejó genoma, rama, nacimiento, mapas y azar entre gemelos. La inferencia utiliza 16 genealogías. "
              "Cada panel incluye ocho. Se estudiaron seis escenarios públicos con una regla de activación fija. "
              "Estos resultados evalúan la expresión de una rama ya seleccionada en una tarea nueva.")
    paragraph("![Curvas de aprendizaje en arena y flechas rotadas](artifacts/soporte.png)")
    paragraph("## Resultado principal")
    rows(contrasts(eff, (("recupera_arena", "Arena, corto − largo"),
                         ("recupera_rotadas", "Rotadas, corto − largo"),
                         ("conserva_arena", "Arena, corto − encendida inmediata"),
                         ("conserva_rotadas", "Rotadas, corto − apagada inmediata"))))
    paragraph("El área es la puntuación media (0–100) a lo largo de las 96 partidas. Incluye la mezcla de ambas políticas mientras se observa el soporte y los saltos al instalar la elegida. La superioridad exige ≥2 puntos de media, límite inferior positivo y mejoras en ambos paneles. Para conservar el rendimiento de la referencia favorable se exigieron límite inferior y medias de panel por encima de −5. Los cuatro intervalos se corrigieron juntos por Bonferroni.")
    arm_names = (("corto", "Decisión en 4"), ("largo", "Decisión en 16"), ("espera", "Decisión en 4, espera hasta 16"),
                 ("on", "Encendida al nacer"), ("off", "Apagada al nacer"), ("mitad", "Mitad al nacer"))
    rows(table(["Política", "Partidas de práctica", "Área arena", "Arena a 96", "Área rotadas", "Rotadas a 96"],
               [[label, games, *[n(means[t, ARMS.index(arm), stat]) for t in (0, 1) for stat in (0, 1)]]
                for (arm, label), games in zip(arm_names, (92, 80, 80, 96, 96, 96), strict=True)]))
    paragraph("## Cuánto importaron las doce partidas")
    rows(table(["Escenario", "Practicar desde 4 con igual decisión (IC nominal)", "Decidir en 4 frente a 16 con igual práctica (IC nominal)"],
               [[NAMES[t], *[sign(v["mean"])+" "+ci(v) for left, right in (("corto", "espera"), ("espera", "largo"))
                             for v in [interval(units[:, t, ARMS.index(left), 0] - units[:, t, ARMS.index(right), 0])]]]
                for t in range(len(TASKS))]))
    paragraph("Ambas diferencias suman exactamente corto menos largo. En arena toda la ganancia vino de comenzar antes. En flechas rotadas las doce partidas adicionales aportaron 9,52 puntos. Con el mismo tiempo de práctica, decidir con un solo mapa costó 0,18 puntos en promedio. Los intervalos de esta descomposición son descriptivos, emparejados por genealogía.")
    paragraph("## Qué hizo el selector cuando la rama era parcialmente compatible")
    rows(table(["Escenario", "Elecciones con 4 (0 / ½ / 1)", "Con 16 (0 / ½ / 1)", "Acuerdo de 384", "Área corta", "Área larga", "Área binaria a 4"],
               [[NAMES[t], *[" / ".join(str(int((choices[:, :, :, t, j] == a).sum())) for a in ALPHAS) for j in (0, 1)],
                 str(int((choices[:, :, :, t, 0] == choices[:, :, :, t, 1]).sum())),
                 *[n(means[t, ARMS.index(a), 0]) for a in ("corto", "largo", "binario")]] for t in range(len(TASKS))]))
    paragraph("En las dos reglas intermedias cambia la asociación entre orientación y acción. Cada orientación se conservó la misma cantidad de veces entre las cuatro réplicas. El selector observa las recompensas de la rama encendida y apagada. Para leer si ese retorno inicial anticipaba el aprendizaje posterior se examinó la probabilidad de acertar cada uno de los cuatro símbolos al llegar, ponderados por igual. Los tres controles de área empiezan a practicar tras las mismas cuatro partidas.")
    def glyph_row(t):
        gl = np.mean([world[TASKS[t]] for lot in audit["glyphs"] for world in lot], axis=0)
        return [NAMES[t], *map(n, gl), *[n(means[t, ARMS.index(a), 0]) for a in ("c0", "c05", "c1")]]
    rows(table(["Escenario", "Acierto inicial 0 (%)", "Acierto ½", "Acierto 1", "Área con 0", "Área con ½", "Área con 1"],
               [glyph_row(t) for t in (1, 2, 3, 4)]))
    rows(contrasts(eff, (("una_c0", "Una conservada, mitad − apagada"), ("una_c1", "Una conservada, mitad − encendida"),
                         ("dos_c0", "Dos conservadas, mitad − apagada"), ("dos_c1", "Dos conservadas, mitad − encendida"))))
    paragraph("Usar media intensidad mejoró el área frente al peso completo en ambas reglas parciales. Empezar apagado obtuvo la mayor área de los tres controles en ambas. Con dos asociaciones conservadas, encender la rama elevó el acierto inmediato de 25,00 % a 43,86 %, y aun así su área durante las 96 partidas cayó de 52,43 a 35,52 con igual soporte. Aquí las recompensas al llegar favorecen una decisión que dificulta el aprendizaje posterior.")
    details = []
    for t in (2, 3):
        mask = choices[:, :, :, t, 0] == .5
        delta = areas[:, :, :, t, ARMS.index("corto")] - areas[:, :, :, t, ARMS.index("binario")]
        details.append(f"{sign(delta[mask].mean())} puntos de área en los {int(mask.sum())} casos con {NAMES[t].lower()}")
    paragraph("En los casos donde la regla de tres pesos y la binaria eligieron distinto, atenuar frente a encender dio "
              + " y ".join(details)+". Este promedio descriptivo corresponde sólo al subconjunto que eligió mitad.")
    paragraph("## Qué ayudó al adulto a adaptarse")
    rows(table(["Cuerpo en flechas rotadas", "Revisiones en 96 partidas", "Área", "Puntuación final"],
               [["Joven con rama encendida", 1, n(means[1, ARMS.index("on"), 0]), n(means[1, ARMS.index("on"), 1])]]
               + [[name, rev, n(v[0]), n(v[1])] for name, rev, v in zip(
                   ("Adulto, rutas heredadas", "Adulto, rutas unificadas", "Calendario juvenil, rutas heredadas", "Calendario juvenil, rutas unificadas"),
                   (6, 6, 1, 1), adult, strict=True)]))
    rows(contrasts(eff, (("calendario", "Calendario adulto − juvenil con rutas heredadas"),
                         ("rutas", "Rutas heredadas − unificadas con calendario adulto"),
                         ("interaccion", "Interacción calendario × rutas"))))
    paragraph(f"Se igualaron los pesos de todas las ramas y los gemelos adultos partieron del mismo estado a las 480 partidas. "
              f"Unificar el destino inicial de las etiquetas lo cambió efectivamente en {cost['route_changed']} de 384 casos. "
              "Las rutas y la anatomía pudieron seguir cambiando tras la intervención. Pasar al programa educativo juvenil, manteniendo edad y rutas, redujo el área en 34,01 puntos. "
              "La estimación para conservar las rutas heredadas fue +0,88 y su intervalo incluye cero. El calendario agrupa frecuencia de revisión, regla de desarrollo y refijación de la referencia. La contribución individual de esos componentes sigue abierta.")
    paragraph("## Decisión para Phase 8")
    paragraph("R2 establece que reducir el coste de observación mejora el aprendizaje acumulado en ambos escenarios principales. La dificultad que queda mejor identificada es anticipar cuánto se podrá aprender con cada inicialización. "
              "La siguiente prueba pública que haría antes de M8 es enfrentar la regla de retorno inmediato a una que observe el cambio tras unas pocas actualizaciones en copias idénticas. Cobraría cada partida de esas copias a su presupuesto, incluiría la referencia de empezar apagado y registraría de antemano el margen en flechas rotadas y en reglas parciales nuevas. Reservaría M8 para evaluar después la regla fijada.")
    paragraph("## Reproducción")
    paragraph(f"Se verificaron {k(cost['contexts'])} combinaciones de donante, mundo y escenario. Las {k(cost['physical'])} trayectorias físicas representan {k(cost['logical'])} trayectorias de política al reutilizar gemelos idénticos. La campaña consumió {k(cost['practice'])} partidas físicas de práctica y {k(cost['support'])} de soporte, además de {k(cost['exam'])} episodios individuales de examen y {k(cost['scouts'])} observaciones auxiliares en arena. En flechas cada episodio se puntuó frente a cinco niveles de rival.")
    paragraph(f"El simulador vectorizado se ejecutó con {timer['workers']} procesos de CPU en Mamba. Completó el entrenamiento en {n(timer['wall_s'],1)} segundos de pared. Los recibos suman {n(cost['cpu_seconds']/60,1)} minutos de CPU y un máximo de {n(cost['peak_mib'],0)} MiB por proceso. La auditoría reconstruyó las decisiones y áreas de todos los encuentros, verificó {k(sum(audit['seeds'].values()))} semillas distintas dentro de la revisión, comprobó las edades y reprodujo de extremo a extremo un caso de cada uno de los seis escenarios. Seis pruebas automatizadas cubren también el árbitro de flechas y la recuperación tras interrupción.")
    paragraph("[Protocolo registrado](PROTOCOLO.md) · [Datos por genealogía](artifacts/resultados.json) · [Auditoría](artifacts/auditoria.json) · [Comandos y ejes](README.md)")
    atomic_text(HERE/"RESULTS.md", "\n".join(texts))
    commit(OUT/"cierre.json", dict(previous=sha(PREV/"artifacts/cierre.json"), files=manifest()))


def manifest():
    files = [p for p in HERE.iterdir() if p.is_file() and p.suffix in (".md", ".py", ".sh")]
    files.extend(p for p in OUT.rglob("*") if p.is_file() and p.suffix in (".json", ".gz", ".png") and p.name != "cierre.json")
    return {str(p.relative_to(HERE)): sha(p) for p in sorted(files)}


def verify():
    from informe import verify as previous
    previous()
    closure = load_json(OUT/"cierre.json")
    if closure["previous"] != sha(PREV/"artifacts/cierre.json") or closure["files"] != manifest():
        raise ValueError("la revisión 8.3-R2 difiere del cierre")
    print("Cierre 8.3-R2 ·", len(closure["files"]), "archivos verificados", flush=True)
