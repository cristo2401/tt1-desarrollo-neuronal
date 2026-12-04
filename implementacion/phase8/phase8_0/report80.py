"""Resultados descriptivos por sorteo emparejado, recursos medidos y figura científica."""
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from banks80 import BANKS, CUTS, PAIRS, PILOT
from base72 import atomic_text, load_json, save_json, sha
from birth80 import ARMS, HERE, OUT
from design_r2 import read_group
from escala80 import LEVELS
from pilot80 import folder, paths


def mean(xs):
    return float(np.mean(list(xs)))


def auc(xs):
    return float(np.trapezoid(xs, CUTS) / CUTS[-1])


def describe_one(bank, unit):
    home = folder(PILOT, bank, unit)
    blocks = [read_group(paths(home, b)[0]) for b in range(5)]
    receipts = [load_json(paths(home, b)[1]) for b in range(5)]
    scale = {}
    if bank == "flechas":
        for r in read_group(home / "escala.json.gz")["rows"]:
            scale[r["arm"], r["block"], r["cut"], r["task"]] = r
    rows = {}
    for i, arm in enumerate(ARMS):
        curves, exact, calibrated, components = [], [], [], []
        arrivals, endings, final_tasks, previous, anchor_loss = [], [], {}, {}, []
        seats, blind_deltas, crossing, caps = [], [], [], []
        cues = Counter()
        events = Counter()
        legal = sensitive = total = 0
        for b, state in enumerate(blocks):
            r = state["rows"][i]
            task = state["task"]
            exams = [x for x in r["exams"] if x["mode"] == "sensor" and x["task"] == task]
            assert [x["cut"] for x in exams] == list(CUTS)
            y = [x["score"] for x in exams]
            curves.append(y)
            arrivals.append(y[0])
            endings.append(y[-1])
            caps.append(r["max_stored"])
            seats.extend(x["seats"] for x in exams)
            if b == 0 and y[0] >= 60:
                when = 0
            else:
                when = next((CUTS[j] for j in range(1, len(y)) if y[j-1] >= 60 and y[j] >= 60), None)
            crossing.append(when)
            if bank == "flechas":
                exact.append([x["accuracy"] for x in exams])
                panel = [scale[arm, b, c, task] for c in CUTS]
                calibrated.append([x["score"] for x in panel])
                components.append({str(v):auc([x["by_level"][str(v)] for x in panel]) for v in LEVELS})
            else:
                blind = next(x for x in r["exams"] if x["mode"] == "directo")
                blind_deltas.append(y[0]-blind["score"])
            for x in r["exams"]:
                if x["cut"] != 96 or x["mode"] != "sensor":
                    continue
                metric = x.get("accuracy", x["score"])
                if x["task"] == task:
                    previous.setdefault(task, metric)
                if b == 4:
                    final_tasks[x["task"]] = metric
            for e in r["events"]:
                events[e["action"][0]] += 1
                adv = e["wake_advantage"]
                legal += int(adv is not None)
                sensitive += int(adv is not None and 1 < adv <= 20)
                total += 1
            cues.update(tuple(x["cue"]) for x in r["practice"])
        anchor_loss = {k:final_tasks[k]-previous[k] for k in sorted(previous)}
        matrix = np.array(curves)
        rows[arm] = dict(curves=curves, unit_auc=mean([auc(c) for c in curves]),
                         mean_arrival=mean(arrivals), mean_end=mean(endings), returns0=mean(arrivals[3:]),
                         final_tasks=final_tasks, acquired=previous, change_to_final=anchor_loss,
                         final_mean=mean(list(final_tasks.values())), seats=np.mean(seats, axis=0).tolist(),
                         floor=int((matrix <= 5).sum()), ceiling=int((matrix >= 95).sum()),
                         time60=crossing, legal=legal, sensitive=sensitive, opportunities=total,
                         actions=dict(events), max_stored=max(caps), active=32, cue_diversity=len(cues),
                         silent_cues=cues[(0., 0., 0., 1.)],
                         blind_gain=blind_deltas, exact=exact, calibrated=calibrated,
                         exact_auc=mean([auc(y) for y in exact]) if exact else None,
                         panel_auc=mean([auc(y) for y in calibrated]) if calibrated else None,
                         by_level={str(v):mean([c[str(v)] for c in components]) for v in LEVELS} if components else {})
    # Verifica igualdad conductual completa para interpretar el gen de margen.
    def outcome(r):
        return {k:r[k] for k in ("events","practice","exams","physical")}
    equal = all(outcome(s["rows"][0]) == outcome(s["rows"][2]) for s in blocks)
    return dict(unit=unit, order=blocks[0]["order"], arms=rows, margin_equals_founder=equal,
                wall_s=sum(r["wall_s"] for r in receipts), cpu_s=sum(r["cpu_s"] for r in receipts),
                peak_rss_mib=max(r["peak_rss_mib"] for r in receipts))


def fig(units):
    colors = {"fundador":"#076678", "tasa":"#b75125", "congelado":"#666876"}
    labels = {"fundador":"Fundador y variante de margen", "tasa":"Tasa de 0,45", "congelado":"Gemelo congelado"}
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 6.8), sharex=True, sharey=True)
    for i, bank in enumerate(BANKS):
        for j, blocks in enumerate(((0,1,2), (3,4))):
            ax = axes[i, j]
            for arm in colors:
                assert all(s["margin_equals_founder"] for s in units[bank])
                field = "calibrated" if bank == "flechas" else "curves"
                ys = np.array([np.mean(np.asarray(u["arms"][arm][field])[list(blocks)], axis=0) for u in units[bank]])
                if arm == "fundador":
                    ax.fill_between(CUTS, ys.min(0), ys.max(0), color=colors[arm], alpha=.15, linewidth=0)
                ax.plot(CUTS, ys.mean(0), marker="o", markersize=4, color=colors[arm], label=labels[arm],
                        linewidth=2.0, linestyle="--" if arm=="congelado" else "-")
            ax.set_xscale("symlog", linthresh=8, linscale=.85)
            ax.set_xticks(CUTS, labels=CUTS)
            ax.set_ylim(-4, 104)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y", color="#dadfdf", alpha=.8, linewidth=.65)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(("Primera visita a una habilidad", "Regreso a una habilidad")[j], fontsize=12, pad=10)
            if i == 1:
                ax.set_xlabel("Partidas practicadas en el bloque")
            if j == 0:
                ax.set_ylabel(("Flechas · panel de cinco rivales", "MorphoArena · partida oficial")[i]+"\nPuntuación sobre 100")
    fig.suptitle("Cómo cambia el rendimiento durante una vida", fontsize=17, fontweight="bold", y=.97)
    h, l = axes[0,0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5,.052))
    fig.text(.5, .032, "Media de tres sorteos emparejados. La franja cubre el rango entre sorteos del fundador.",
             ha="center", fontsize=9, color="#4c5657")
    fig.subplots_adjust(left=.12, right=.975, top=.86, bottom=.19, hspace=.22, wspace=.11)
    fig.savefig(OUT/"curvas.png", dpi=165, facecolor="white")
    plt.close(fig)


def fmt(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def vector(xs, digits=2):
    return " · ".join(fmt(x, digits) for x in xs)


def write_report(units, audit, pre):
    def field(bank, arm, key):
        return [s["arms"][arm][key] for s in units[bank]]
    def avg(bank, arm, key):
        return mean(field(bank, arm, key))
    def source(bank, arm):
        return [s["arms"][arm] for s in units[bank]]
    def delta(bank, a, b, key):
        return np.asarray(field(bank,a,key)) - field(bank,b,key)
    def corpus(bank, key):
        return sum(field(bank,"fundador",key))
    n_menus = sum(q["menus"] for q in pre["margin"]["public_grid"])
    changed = sum(q["changed"] for q in pre["margin"]["public_grid"])
    witness = pre["margin"]["witness"]
    lines = [
        "# 8.0 · Nacimiento y aprendizaje en dos bancos públicos", "",
        "**El aprendiz puede nacer limpio y mejorar durante una vida en ambos bancos.** En las tres semillas el fundador superó a su gemelo congelado. El gen de tasa modificó las curvas. El gen de margen modificó decisiones en cuerpos con archivo bajo una intervención controlada y produjo trayectorias idénticas al fundador en las seis vidas naturales comparadas. Con estos resultados se puede abrir un piloto de selección por aprendizaje en 8.1. La pregunta sobre mejora heredable entre generaciones queda abierta.", "",
        "## Qué midió el piloto", "",
        "Tres sorteos independientes emparejaron cuatro brazos en dos bancos, con 24 trayectorias de 480 partidas. Los 18 aprendices tuvieron 8.640 actualizaciones. Los seis gemelos permanecieron congelados durante sus 2.880 exposiciones. Cada mapa se jugó en ambos asientos. Hubo una corrida adicional de integridad con ocho trayectorias, excluida de las medias. Las secuencias sorteadas fueron " +
        ", ".join("→".join(s["order"]) for s in units["flechas"]) + ". Las tres empiezan por B. Las estimaciones del piloto quedan condicionadas a esos órdenes y a los tres rivales elegidos en la arena. [Protocolo](PROTOCOL.md) · [Calibración previa al piloto](CALIBRACION.md)", "",
        "La medida de la tabla es el área bajo la curva dividida por las 96 partidas del bloque, promediada por bloques y después por sorteo. Una puntuación alta premia llegar antes a un buen nivel. El acierto de flechas integra las cuatro entradas posibles con sus probabilidades exactas. La utilidad oficial puntúa victoria, empate y derrota con 100, 50 y 0 puntos. El panel calibrado promedia la utilidad frente a cinco precisiones fijas del rival.", "",
        "| Medida sobre 100 | Fundador | Tasa 0,45 | Margen 20 | Congelado |",
        "|---|---:|---:|---:|---:|"]
    for bank, k, label in (("flechas","exact_auc","Flechas · acierto esperado"),
                           ("flechas","unit_auc","Flechas · utilidad frente al rival de 55 %"),
                           ("flechas","panel_auc","Flechas · utilidad del panel de cinco rivales"),
                           ("morpho","unit_auc","MorphoArena · utilidad frente al rival del bloque")):
        lines.append("| "+label+" | "+" | ".join(fmt(avg(bank,a,k)) for a in ARMS)+" |")
    lines += ["", "![Curvas del piloto](artifacts/curvas.png)", "",
              "| Efecto emparejado por semilla, en puntos de área | Semilla 0 | Semilla 1 | Semilla 2 |",
              "|---|---:|---:|---:|"]
    for bank, a, b, k, label in (("flechas","fundador","congelado","panel_auc","Fundador menos congelado · flechas calibradas"),
                                 ("morpho","fundador","congelado","unit_auc","Fundador menos congelado · MorphoArena"),
                                 ("flechas","tasa","fundador","panel_auc","Tasa 0,45 menos fundador · flechas calibradas"),
                                 ("morpho","tasa","fundador","unit_auc","Tasa 0,45 menos fundador · MorphoArena")):
        lines.append("| "+label+" | "+" | ".join(fmt(v) for v in delta(bank,a,b,k))+" |")
    lines += ["", "La tasa de 0,90 favoreció al fundador en las tres semillas de flechas. En MorphoArena la variante más lenta ganó en una semilla y perdió en dos. Con tres sorteos, estas diferencias permiten diseñar un contraste posterior. La unidad de evidencia sigue siendo el sorteo emparejado. El número de movimientos indica el coste de conseguir la medida.", "",
              "## Cómo responde el instrumento", "",
              "| Banco | Puntuación media por asiento del fundador | Cortes con ≤5/100 | Cortes con ≥95/100 | Retornos antes de practicar |",
              "|---|---:|---:|---:|---:|"]
    for bank in BANKS:
        items=source(bank,"fundador")
        seats=np.array([r["seats"] for r in items]).mean(0)
        lines.append(f"| {bank} | {vector(seats)} | {corpus(bank,'floor')}/75 | {corpus(bank,'ceiling')}/75 | {fmt(avg(bank,'fundador','returns0'))} |")
    lines += ["", "Los cortes y los asientos de esta tabla usan la utilidad oficial del rival del bloque. En integridad se observó techo de 100/100 en los cinco cierres de flechas. Antes del piloto se registró una segunda escala. Al fijar la precisión del rival en 25 %, 55 %, 75 %, 90 % y 97,5 %, el área del fundador fue " +
              vector(mean([r["by_level"][str(v)] for r in source("flechas","fundador")]) for v in LEVELS) +
              ". Se reprodujeron las acciones y los márgenes de todos los exámenes originales de flechas al recomputar su componente de 55 %. Los cinco marcadores comparten movimientos.", "",
              "En MorphoArena, una observación auxiliar de ocho pasos en otro mapa precede a cada partida de práctica. En el examen, al inicio de los cinco bloques, se compara esa ayuda contra entrar directamente en el mismo mapa. En las tres semillas, la ventaja media del fundador tras observar fue " +
              vector(mean(xs) for xs in field("morpho","fundador","blind_gain")) + " puntos. Al nacer, los dos modos usaron la misma rama y dieron las mismas acciones. En " +
              f"{corpus('morpho','silent_cues')}/1.440 muestras de práctica el explorador pasó los ocho pasos sin ver al rival. El valor de la observación para elegir una ruta queda abierto. La exposición pública adicional forma parte de este resultado.", "",
              "| Banco y marcador de retención tras la quinta etapa | A | B | C |",
              "|---|---:|---:|---:|"]
    for bank, name in (("flechas","Flechas · acierto exacto"),("morpho","MorphoArena · utilidad")):
        rows = source(bank,"fundador")
        for label, key in ((name,"final_tasks"),("Cambio desde su primera adquisición","change_to_final")):
            lines.append("| "+label+" | "+" | ".join(fmt(mean(r[key][task] for r in rows)) for task in ("A","B","C"))+" |")
    lines += ["", "Los exámenes de retención vuelven a las tres tareas con el organismo congelado. La combinación de víctimas, rutas y práctica posterior puede cambiar el resultado de cada tarea. En flechas, por ejemplo, el acierto final de C fue "+
              vector(r["final_tasks"]["C"] for r in source("flechas","fundador"))+" %. En la arena se evalúan mapas nuevos y cada corte de 16 partidas ofrece una resolución de 3,125 puntos. La dispersión entre mapas también contribuye a los cambios.", "",
              "Como diagnóstico de resolución, 60 puntos en dos cortes sucesivos se confirmaron en "+
              str(sum(v is not None for r in source("flechas","fundador") for v in r["time60"]))+
              "/15 bloques del fundador en flechas y en "+
              str(sum(v is not None for r in source("morpho","fundador") for v in r["time60"]))+
              "/15 en la arena. Un corte positivo en el nacimiento admite tiempo cero. El detalle por bloque y las censuras están en los datos. Para una comparación de velocidad en 8.1 conviene estrechar los intervalos de examen. [Resultados por semilla y por corte](artifacts/resultados.json)", "",
              "## Nacimiento, acceso y reanudación", "",
              "- El decodificador expresa los índices 25 (tasa de los pesos) y 20 (margen de acceso), con los otros 62 en cero. Los padres de la prueba acumularon 19.200 movimientos cada uno. Uno terminó con archivo y el otro con dos ramas residentes. Al intercambiar al progenitor, los hijos reprodujeron la huella natal, la secuencia de acciones y la primera actualización. Los dos órganos de salida comparten la brújula congelada. El cuerpo nace con una rama, con 32 pesos entrenables activos y almacenados. Puede almacenar hasta 64 bajo el límite físico. La genealogía queda fuera de la observación.",
              "- En la liga histórica se reconstruyeron dos individuos durante cinco bloques. Los diez checkpoints del cuerpo y sus fichas coincidieron con el R4 certificado. La norma de la primera actualización pasó de "+fmt(pre["birth"]["first_update_norm"],5)+" a "+fmt(pre["birth"]["slow_update_norm"],5)+" al reducir a la mitad el alelo expresado.",
              "- En dos mapas con diferente estado oculto, los mismos ocho pasos públicos dieron entradas, firma, ruta y acciones idénticas. Los reinicios en una partida abierta, antes de decidir el primer movimiento de la partida 14 del cuarto bloque, reprodujeron el bloque completo en ambos bancos y en los cuatro brazos. La restauración volvió a expresar ambos genes. La secuencia exterior de azar se reconstruye con la dirección de la partida y del asiento. [Pruebas de integridad](artifacts/integridad_previa.json) · [Auditoría](artifacts/auditoria.json)", "",
              "En partidas naturales el fundador tuvo "+str(corpus("flechas","legal"))+" menús de flechas con reactivación legal y "+str(corpus("morpho","legal"))+
              " en MorphoArena. Entre los dos bancos, "+str(corpus("flechas","sensitive")+corpus("morpho","sensitive"))+" menús naturales separaron los márgenes de 1 y 20 puntos. Todas las trazas de práctica, decisiones y exámenes del mutante de margen y el fundador coincidieron por semilla. En la prueba controlada se presentó la misma rejilla de firmas a tres cuerpos de desarrollo con archivo. Cambiaron "+
              f"{changed}/{n_menus} decisiones. Con una ventaja prevista de {fmt(witness['advantage'],3)} puntos, el fundador reactivó la rama archivada y el margen de 20 conservó la residente. Esto verifica la expresión física del gen. La frecuencia natural observada limita las conclusiones sobre su valor adaptativo.", "",
              "## Presupuesto del siguiente piloto", ""]
    hw = audit["hardware"]
    panel = load_json(OUT/"piloto_maquina.json")
    secs = {bank:audit["solo_lives"][bank]["wall_s"] for bank in BANKS}
    cpu_total = sum(s["cpu_s"] for v in units.values() for s in v)
    mem = max(s["peak_rss_mib"] for v in units.values() for s in v)
    lines += [f"El lote primario ejecutó 11.520 partidas de exposición y 13.248 de examen, además de 95.232 pasos de observación imputados a los participantes. Son 1.085.952 pasos simultáneos con ese cargo, equivalentes a dos acciones por paso. La implementación comparte el muestreo del explorador entre brazos cuando la entrada es idéntica. La escala adicional de flechas obtiene cuatro evaluaciones contrafactuales por cada uno de sus 6.144 partidos de examen utilizando los mismos movimientos.", "",
              "| Coste en este equipo | Flechas | MorphoArena |", "|---|---:|---:|",
              "| Vida individual del fundador con exámenes y cotejo, segundos | "+" | ".join(fmt(secs[b],3) for b in BANKS)+" |",
              "| Lote de cuatro hermanos, segundos por vida amortizada | "+" | ".join(fmt(mean(s["wall_s"]/4 for s in units[b]),3) for b in BANKS)+" |",
              "| CPU por vida en ese lote, segundos | "+" | ".join(fmt(mean(s["cpu_s"]/4 for s in units[b]),3) for b in BANKS)+" |", "",
              f"Con seis procesos de CPU, las 24 vidas tardaron {fmt(panel['wall_s'])} s desde el arranque del grupo de trabajadores. Consumieron {fmt(cpu_total)} s de CPU medidos dentro de los bloques ({fmt(cpu_total/3600,4)} horas). El máximo observado fue {fmt(mem,1)} MiB de RAM residente por proceso de campaña. El equipo dispone de {fmt(hw['ram_gib'],1)} GiB de RAM y {hw['threads']} hilos. Registro inicial, importaciones anteriores al grupo, reanálisis, perfil y auditoría se miden aparte del lote.", "",
              f"Para 8.1, 8 genomas × 4 generaciones × 2 vidas × 3 corridas dan 192 vidas por condición. Distribuir 96 a cada banco cuesta aproximadamente **{fmt(96*sum(secs.values())/60,1)} minutos en serie** a los tiempos individuales medidos. Evaluar las 192 en cada banco (384 vidas) costaría **{fmt(192*sum(secs.values())/60,1)} minutos en serie**. Enviar las mismas cargas en lotes de composición idéntica a 8.0 proyectaría {fmt(192*panel['wall_s']/24,0)} y {fmt(384*panel['wall_s']/24,0)} s, respectivamente. Es una referencia optimista de rendimiento en paralelo. 8.1 tendrá dependencias entre generaciones, hijos plásticos, evaluación exterior y coste de selección adicionales. Se deben cronometrar antes de presupuestar la campaña completa.", ""]
    if hw["cuda_available"]:
        small, large = hw["batches"][0], hw["batches"][-1]
        lines.append("En la RTX 5090 probamos la predicción en doble precisión con observaciones reales. El mayor error absoluto frente a NumPy fue "+f"{max(r['max_error'] for r in hw['batches']):.2e}"+
                     f". Para cuatro estados, NumPy tardó {fmt(small['numpy_ms'],3)} ms y CUDA con transferencias {fmt(small['roundtrip_ms'],3)} ms. Para 8.192 estados fueron {fmt(large['numpy_ms'],3)} y {fmt(large['roundtrip_ms'],3)} ms. El máximo de memoria CUDA asignada por el perfil fue {fmt(max(r['peak_cuda_mib'] for r in hw['batches']),1)} MiB. La simulación de las vidas empleó CPU y cero horas de entrenamiento en GPU. El perfil cubre la predicción. El resto de cada partida incluye la cuadrícula, el archivo, el bosque y el aprendizaje. [Medidas completas](artifacts/auditoria.json)")
    else:
        lines.append("La comprobación de CUDA en este entorno quedó sin dispositivo funcional. Las cifras de campaña proceden de la CPU.")
    lines += ["", "## Decisión para 8.1", "",
              "**Abrir la comparación entre seleccionar por curva de aprendizaje y seleccionar por victoria final**, con rivales fijos, deriva y búsqueda de tasa como controles. Usaría la escala calibrada de flechas, equilibraría explícitamente A/B como primera tarea y mediría la retención y ambos asientos en MorphoArena. Para atribuir una mejora al acceso estructural hace falta un banco público que produzca con frecuencia archivos y decisiones cercanas al margen, fijado en desarrollo antes de comparar linajes. Los controles de 8.0 ya permiten distinguir un efecto de tasa de un efecto de acceso.", "",
              "Durante la preparación, reabrir el primer registro reveló una diferencia de representación entre tuplas en memoria y listas JSON. Se corrigió la comparación canónica antes de la primera partida del piloto y se repitió la integridad. Los diez bloques comprimidos coincidieron byte por byte con la primera ejecución. Se conserva el registro inicial. M8 permanece bajo la custodia de su juez. [Registro del piloto](artifacts/registro.json) · [Escala fijada](artifacts/escala_registro.json) · [Guía de reproducción](README.md)", ""]
    atomic_text(HERE/"RESULTS.md", "\n".join(lines))


def closure_files():
    documents = [HERE / name for name in ("README.md","RESULTS.md","PROTOCOL.md","CALIBRACION.md","run.sh","reproducir.sh",
                 "birth80.py","banks80.py","pilot80.py","escala80.py","audit80.py","perfil80.py","report80.py","test80.py")]
    products = [OUT / name for name in ("registro.json","escala_registro.json","integridad_previa.json","integridad_maquina.json",
                "piloto_maquina.json","auditoria.json","resultados.json","curvas.png")]
    for directory in ("integridad", "piloto"):
        products.extend(p for p in (OUT/directory).rglob("*") if p.suffix in (".json",".gz"))
    initial = HERE/"registro_inicial"
    products.extend(p for p in initial.rglob("*") if p.suffix in (".json",".gz",".txt"))
    return {str(p.relative_to(HERE)):sha(p) for p in documents+products}


def verify_closure():
    from design_r4 import blockfile
    from escala80 import commit_scale
    from pilot80 import register
    register()
    commit_scale()
    for record in load_json(OUT/"integridad_previa.json")["historical"]:
        path = blockfile("victimas_principal", 0, record["block"]-1)
        if sha(path) != record["historical_file_sha"]:
            raise ValueError("cambió la referencia histórica de R4")
    record = load_json(OUT/"cierre.json")
    if record["files"] != closure_files():
        raise ValueError("hay diferencias en el cierre")
    print(f"{len(record['files'])} archivos del cierre verificados", flush=True)


def main():
    units = {bank:[describe_one(bank, i) for i in range(3)] for bank in BANKS}
    audit = load_json(OUT / "auditoria.json")
    pre = load_json(OUT / "integridad_previa.json")
    assert audit["verified"] and all(r["margin_equals_founder"] for bank in units.values() for r in bank)
    save_json(OUT/"resultados.json", dict(units=units, threshold=60, cuts=list(CUTS), scale=list(LEVELS)))
    fig(units)
    write_report(units, audit, pre)
    if not (OUT/"cierre.json").exists():
        save_json(OUT/"cierre.json", dict(files=closure_files()), exclusive=True)
    verify_closure()


if __name__ == "__main__":
    main()
