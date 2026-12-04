"""Report and independently verify both the registered study and the prospective retention follow-up."""
from pathlib import Path
import numpy as np
from base71 import ROOT, OUT, PANELS, ARMS, load_json, save_json, seal, verify, worker_lock
from neurodev_galaxy2.durability import atomic_text
from world71 import CUTS
from stats71 import panel_stats
from review71 import audit
from anclas71 import EXTRA, run as follow_up

LABEL = {"dinamico":"TT1 dinámico","congelado":"Gemelo congelado","anatomia":"Gemelo con anatomía fijada",
         "banco":"Banco fijo entrenable","expuesto_C":"Gemelo expuesto a C","sigue_A":"Continúa ante A"}
COLORS = {"dinamico":"#075e91","anatomia":"#c7511a","congelado":"#67559a","banco":"#29745b","sigue_A":"#97722b"}


def num(v,d=2):
    return f"{v:,.{d}f}".replace(",","_").replace(".",",").replace("_"," ").replace("-","−")


def fmt(e):
    return f"{num(e['mean'])} [{num(e['lo'])}, {num(e['hi'])}]"


def chart(est,extra):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11.8,4.6),sharey=True,layout="constrained")
    for ax,p in zip(axes,PANELS,strict=True):
        d=est[p]["estimates"]
        for arm in ("dinamico","anatomia","congelado","banco"):
            rows=[d[f"{arm}/B{t}"] for t in CUTS]
            ax.fill_between(CUTS,[r["lo"] for r in rows],[r["hi"] for r in rows],color=COLORS[arm],alpha=.10)
            ax.plot(CUTS,[r["mean"] for r in rows],marker="o",label=LABEL[arm],color=COLORS[arm],lw=2)
        ref=d["recolector/B"]
        ax.axhspan(ref["lo"],ref["hi"],color="#444",alpha=.09)
        ax.axhline(ref["mean"],ls="--",color="#444",label="Recolector programado")
        ax.set_title("Panel principal" if p=="principal" else "Réplica")
        ax.set_xticks(CUTS)
        ax.set_xlabel("Episodios de práctica ante B")
        ax.grid(axis="y",alpha=.2)
        ax.set_ylim(0,75)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Puntuación en B (0–100)")
    axes[0].legend(loc="upper left",fontsize=8,ncols=2,frameon=False)
    fig.suptitle("Aprendizaje en B desde el mismo punto de partida de los gemelos",fontsize=14)
    fig.savefig(OUT/"curvas.png",dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,3.9),sharex=True,sharey=True,layout="constrained")
    arms=("sigue_A","anatomia","dinamico","congelado")
    for ax,p in zip(axes,PANELS,strict=True):
        group=extra["panels"][p]["groups"]["anclas"]
        ax.set_title(("Principal" if p=="principal" else "Réplica")+f" · {group['n']} vidas con A aprendida")
        ax.axvline(-3,ls="--",color="#99512d",lw=1.2,label="Margen de conservación (−3)")
        ax.axvline(0,color="#555",lw=.8)
        for y,arm in enumerate(arms):
            e=group["estimates"][arm]["retention"]
            ax.errorbar(e["mean"],y,xerr=[[e["mean"]-e["lo"]],[e["hi"]-e["mean"]]],
                        fmt="o",color=COLORS[arm],capsize=4,lw=2)
        ax.set_yticks(range(len(arms)),[LABEL[a] for a in arms])
        ax.set_xlabel("Cambio de puntuación en A (puntos)")
        ax.set_ylim(-.6,3.6)
        ax.grid(axis="x",alpha=.17)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Conservación de A tras 32 encuentros · estimación e IC del 95 %",fontsize=13)
    fig.savefig(OUT/"retencion.png",dpi=170)
    plt.close(fig)


def body(est, extra, aud):
    reg=load_json(OUT/"registro.json")["size"]["chosen"]
    valid=load_json(OUT/"calificacion.json")
    ereg=load_json(EXTRA/"registro.json")
    technical=load_json(OUT/"tecnica.json")
    blocks=load_json(OUT/"bloqueos.json")["groups"]
    def pair(k,fmt_=fmt):
        return [fmt_(est[p]["estimates"][k]) for p in PANELS]
    def means(k):
        return " y ".join(pair(k,lambda e:num(e["mean"])))
    def row(name,values):
        return "| "+" | ".join([name,*values])+" |"
    def two(name,k):
        return row(name,pair(k))
    def e_pair(arm,k,group="anclas"):
        return [extra["panels"][p]["groups"][group]["estimates"][arm][k] for p in PANELS]
    counts=[extra["panels"][p]["groups"]["anclas"]["n"] for p in PANELS]
    holds=all(extra["panels"][p]["retains"] for p in PANELS)
    loses=all(extra["panels"][p]["loses"] for p in PANELS)
    decision=("El dinámico conservó A dentro del margen de tres puntos en ambos paneles." if holds else
              "Ambos paneles mostraron una pérdida de A que excedió los tres puntos." if loses else
              "La conservación de una A ya aprendida quedó sin confirmar al margen de tres puntos.")
    table=["| Medida en puntos | Principal [IC 95 %] | Réplica [IC 95 %] |","|---|---:|---:|"]
    text=["# Phase 7.1 · Qué aprende un organismo durante un encuentro competitivo","",
          f"**TT1 aprendió durante su vida.** En dos paneles de {reg['n']} vidas independientes, la ganancia media de la curva en B superó a la del gemelo congelado por {means('primario')} puntos. El comparador que conservó su anatomía y actualizó sus pesos ganó más. El contraste de especialización por rival fue pequeño e incierto. {decision}","",
          "## Aprendizaje frente a un rival nuevo","",
          "Los cuatro gemelos compartieron educación y A. El banco fijo entrenable tuvo su propia historia desde el nacimiento. El recolector fue el mismo control programado de 7.0. El brazo expuesto a C practicó en la zona contraria a B y se examinó en los mismos mapas. Todos jugaron ambos asientos. La escala asigna 100 por victoria, 50 por empate y 0 por derrota.","",
          *table,two("Ganancia media de la curva, dinámico menos congelado (primario)","primario"),
          two("Ganancia media, anatomía fijada desde A","anatomia/gain"),two("Dinámico menos anatomía fijada, ganancia media","estructura"),
          two("Dinámico menos banco fijo, ganancia media desde su propia llegada","vs_banco_ganancia"),
          two("Dinámico menos banco fijo en B32","vs_banco_final"),two("Dinámico menos recolector en B32","vs_recolector"),"",
          "La ganancia promedia el área sobre el nivel de llegada durante los 32 episodios. Un clon cuya política permanece idéntica tiene ganancia exactamente cero en estos mapas y asientos emparejados. Los intervalos remuestrean vidas completas 10 000 veces.","",
          "| Brazo | Llegada P / R | B4 P / R | B16 P / R | B32 P / R |","|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        text.append(row(LABEL[arm],[" / ".join(pair(f"{arm}/B{t}",lambda e:num(e["mean"]))) for t in CUTS]))
    text += [row("Recolector",[" / ".join(pair("recolector/B",lambda e:num(e["mean"])))]*4),"",
             "![Curvas de aprendizaje e intervalos por panel](artifacts/curvas.png)","",
             "## Qué se aprendió del adversario","",*table,two("Gemelo expuesto a B menos expuesto a C, examen en B","B_espec"),
             two("Gemelo expuesto a C menos expuesto a B, examen en C","C_espec"),
             two("Interacción media de especialización","espec"),"",
             "Entrenar contra cualquiera de las dos patrullas mejoró el desempeño. El promedio cruzado fue próximo a cero en ambas réplicas. La comparación respalda aprendizaje de habilidades compartidas por estos rivales. Una liga podrá evaluar la adaptación específica con adversarios más distintos.","",
             "| Transferencia al cierre, puntos | Dinámico P / R | Congelado P / R | Banco P / R | Recolector P / R |",
             "|---|---:|---:|---:|---:|"]
    for k,label in (("B","B, terreno habitual"),("B_pilares","B, dos pilares nuevos"),("alternante","Alternante, terreno habitual"),
                    ("alternante_pilares","Alternante, dos pilares"),("seguidor","Seguidor, terreno habitual"),("seguidor_pilares","Seguidor, dos pilares")):
        cells=[]
        for arm in ("dinamico","congelado","banco","recolector"):
            key=f"{arm}/"+("B32" if k=="B" and arm!="recolector" else k)
            cells.append(" / ".join(pair(key,lambda e:num(e["mean"]))))
        text.append(row(label,cells))
    text += ["","Alternante y Seguidor fueron dos implementaciones retenidas hasta la confirmación. Las inferencias se refieren a estos oponentes concretos. [Estimaciones y desglose del principal](artifacts/principal_estimaciones.json) · [Réplica](artifacts/replica_estimaciones.json)","",
             "## Conservar A y recuperar la capacidad","",
             f"En el currículo corto el dinámico llegó a B con {means('dinamico/Apre')} puntos frente a A. Al regresar, antes de volver a practicar, su puntuación en A había subido {means('dinamico/ret')} puntos. El criterio poblacional de conservación pasó. Sólo {est['principal']['anchor']['n']} y {est['replica']['anchor']['n']} vidas cumplían el criterio de dominio previo de A. Este suelo limita la interpretación de la ganancia agregada.","",
             *table,two("A tras la educación de navegación","Aeducacion"),two("A antes de B","dinamico/Apre"),
             two("A al volver, antes de practicar","dinamico/Apost"),two("A tras 16 episodios de regreso","dinamico/R16"),
             two("Regreso al umbral anterior antes o al episodio 16 (%)","dinamico/recovered"),
             two("Episodios restringidos hasta recuperar A, máximo 16","dinamico/n_rec"),"",
             f"**Seguimiento con A aprendida.** Se diseñó después de observar el suelo en el estudio central. Un piloto independiente fijó {ereg['length']} episodios de práctica ante A. En dos cohortes nuevas de {ereg['n']} vidas, {counts[0]} y {counts[1]} alcanzaron al menos 50 puntos y mejoraron al menos 15 en mapas de clasificación. Un examen independiente midió su nivel inicial y final. {decision} [Protocolo del seguimiento](ANCLA.md) · [Registro del seguimiento](artifacts/anclas/registro.json) · [Resultados completos](artifacts/anclas/resultado.json)","",
             "| Gemelo, vidas con A aprendida | A antes de B, P / R | A posterior, P / R | Cambio en A principal [IC 95 %] | Cambio en A réplica [IC 95 %] | Recupera en ≤16 episodios P / R (%) |",
             "|---|---:|---:|---:|---:|---:|"]
    for arm in ("dinamico","anatomia","congelado","sigue_A"):
        def av(k): return " / ".join(num(e["mean"]) for e in e_pair(arm,k))
        text.append(row(LABEL[arm],[av("A0"),av("A32"),*[fmt(v) for v in e_pair(arm,"retention")],av("recovered")]))
    text+=["",f"En esas vidas, el cambio de B del dinámico tras los 32 encuentros fue de {' y '.join(num(e['mean']) for e in e_pair('dinamico','gain_B'))} puntos. El nivel inicial de competencia modificó tanto el margen de mejora como el significado del resultado de memoria. La conservación es una media de cohorte. Algunas vidas quedaron por debajo de su nivel previo incluso tras practicar de nuevo.","","![Conservación de A en vidas que la habían aprendido](artifacts/retencion.png)","",
           "El seguimiento conserva también todas las vidas asignadas y los resultados de B y de reaprendizaje. El gemelo que sigue practicando A informa el coste de dedicar ese mismo tiempo a B. El umbral de recuperación es la puntuación previa en A menos tres puntos. El tiempo restringido incluye a los censurados al episodio 16.","",
           "| Contraste en las vidas con A aprendida | Principal [IC 95 %] | Réplica [IC 95 %] |","|---|---:|---:|"]
    for label,arm,k in (("Dinámico, cambio en B","dinamico","gain_B"),("Dinámico menos seguir ante A, examen A","diferencias","oportunidad"),
                        ("Dinámico menos anatomía fijada, examen A","diferencias","estructura_A"),("Dinámico, episodios restringidos hasta recuperar A","dinamico","restricted")):
        text.append(row(label,[fmt(v) for v in e_pair(arm,k)]))
    text+=["","## Qué hizo la anatomía","",
           "Bloquear las decisiones estructurales después de A y seguir ajustando los pesos elevó la ganancia en B en ambos paneles. El banco fijo de nacimiento siguió permitiendo que R13 reasignara o reiniciara slots. El contraste con ese banco fue impreciso. El contraste entre gemelos incluye elegir ruta, retirar, recuperar, construir y aplicar la protección decidida en la transacción.","",
           "| Decisiones del dinámico durante B | Principal | Réplica |","|---|---:|---:|"]
    for k,label in (("visitas","Decisiones"),("reuse","Reusar"),("grow","Crecer"),("wake","Reactivar"),("retira_prune","Podar una rama"),("retira_park","Archivar una rama"),("protegido","Aplicar protección")):
        text.append(row(label,[str(aud["panels"][p]["operations"]["dinamico"].get(k,0)) for p in PANELS]))
    text+=["","Una decisión puede retirar una rama y crear o reactivar otra en el mismo paso. En el piloto se reconstruyeron 64 transacciones y se bifurcó el estado para ejecutar u omitir esa transacción. Durante los cuatro episodios siguientes ambos gemelos mantuvieron su estructura. Los grupos se solapan y sus medias describen estas ocho vidas.","",
           "| Transacción observada | Casos | Efecto inmediato, puntos | Tras cuatro episodios, puntos |","|---|---:|---:|---:|"]
    for k,label in (("grow","Crecer"),("reuse","Reusar"),("wake","Reactivar"),("prune","Podar"),("park","Archivar")):
        r=blocks[k]
        text.append(row(label,[str(r["n"]),num(r["immediate"]),num(r["four"])]))
    text+=["", "En este piloto, omitir algunas transacciones ayudó a conservar el rendimiento inmediato. Los ensayos eran sobre transacciones completas con sus rutas y posibles retiradas asociadas. La combinación de este diagnóstico y del gemelo de anatomía fijada en confirmación sitúa al controlador entre las prioridades para la liga. [Contrafactuales por operación](artifacts/bloqueos.json)","",
           "## Calibración pública y reproducibilidad","",
           f"El primer puente de dos bits aprendió, pero las políticas cautas fallaron el cruce como rivales de prueba. Se incorporó la variante Ronda, se validaron las cuatro orientaciones y se compararon cuatro configuraciones del actor. En la validación pública independiente, la codificación de brújula a tasa 0,90 ganó {num(valid['validation']['brujula']['gain']['mean'])} puntos y el actor libre de cuatro logits ganó {num(valid['validation']['libre']['gain']['mean'])}. El controlador de desarrollo conservó los parámetros históricos. [Puente inicial](artifacts/puente.json) · [Calificación independiente](artifacts/calificacion.json)","",
           f"El piloto de precisión estimó una probabilidad de {num(100*reg['dual_sign'],1)} % de detectar un efecto positivo real de tres puntos en los dos paneles con {reg['n']} vidas y {reg['pairs']} pares de asientos por sonda. La probabilidad simulada de superar también la magnitud registrada fue {num(100*reg['dual_material_at3'],1)} % a +3 y {num(100*reg['dual_material_at5'],1)} % a +5. Los registros se cerraron antes de ejecutar las vidas confirmatorias. [Registro](artifacts/registro.json) · [Semillas por vida](artifacts/particiones.json)","",
           "| Estudio central, por panel | Principal | Réplica |","|---|---:|---:|"]
    for k,label in (("practice","Partidas de práctica comprobadas"),("probes","Partidas de examen reproducidas"),("checkpoints","Bloques de práctica verificados"),("training_cpu","CPU de práctica sumada (s)"),("training_wall","Simulación de práctica sumada por trabajador (s)"),("update_wall","Actualización sumada por trabajador (s)"),("probe_wall","Reproducción de sondas sumada por trabajador (s)"),("max_process_rss_mib","Máximo RSS individual observado (MiB)")):
        text.append(row(label,[num(aud["panels"][p][k],0 if k in ("practice","probes","checkpoints") else 1) for p in PANELS]))
    for k,label in (("anatomia","Dinámico menos anatomía fijada a igual CPU, puntos"),("banco","Dinámico menos banco a igual CPU, puntos")):
        text.append(two(label,"igual_cpu/"+k))
    metrics=technical["profile"]["benchmarks"][1]
    xfiles=extra["verified"]
    text+=["",f"En el seguimiento se reprodujeron además {num(sum(x['practice'] for x in xfiles.values()),0)} partidas de práctica y {num(sum(x['probes'] for x in xfiles.values()),0)} de examen, incluido su piloto. El árbitro reconstruyó la recompensa de cada práctica a partir de las acciones guardadas. Cada examen se volvió a jugar desde su checkpoint. El estudio principal verificó también la bifurcación, la inmovilidad del congelado y las rutas del gemelo de anatomía fijada. [Auditoría de la campaña](artifacts/auditoria.json) · [Auditoría y estimaciones del seguimiento](artifacts/anclas/resultado.json)","",
           f"Los dos cabezales usan 32 parámetros de política en una decisión y un máximo físico de 64 incluidos tronco, ramas residentes y archivo. La multiplicación del lector de ocho componentes por dos salidas y de éstas por cuatro logits suma aproximadamente 48 operaciones de coma flotante por decisión, contando multiplicación y suma por separado. Esta cifra cubre los productos del actor. El cálculo del lector, la arena, la normalización y los árboles R13 se incluyen en el cronometraje. El reservorio de 48 transiciones ocupó unas {num(aud['panels']['principal']['median_replay_bytes']['dinamico']/1024,1)} KiB serializadas en mediana en B32. La CPU hizo {num(metrics['cpu']['steps_s'],0)} transiciones/s y la RTX 5090 {num(metrics['cuda']['steps_s'],0)} en el circuito real de 16 pares con lector y política por lotes, incluida la transferencia al árbitro. Se eligió CPU y 16 trabajadores. [Perfil del equipo](artifacts/perfil.json) · [Gradientes, checkpoint y entorno Mamba](artifacts/tecnica.json)","",
           "## Decisión para la liga","",
           "El criterio primario permite abrir 7.2 con un aprendiz de recompensa verificado. La comparación más informativa seguirá siendo entre el organismo dinámico y su gemelo que fija la anatomía pero entrena pesos. El recolector proporciona un nivel competitivo todavía más alto. La superioridad del desarrollo estructural y la especialización por identidad del rival siguen siendo preguntas abiertas. [Plan de Phase 7](../PLAN.md) · [Reproducir el estudio](README.md)"]
    return "\n".join(text)+"\n"


def report():
    dest=OUT/"entrega_sello.json"
    if dest.exists():
        verify(dest)
        return
    size=load_json(OUT/"registro.json")["size"]["chosen"]
    for p in PANELS:
        verify(OUT/(p+"_sello.json"))
    with worker_lock(OUT/"auditoria.lock"):
        a=audit(16)
    e=follow_up(16)
    stats={}
    for p in PANELS:
        path=OUT/(p+"_estimaciones.json")
        calc=panel_stats(p,size["n"],size["pairs"])
        if path.exists():
            saved=load_json(path)
            if any(saved.get(k)!=v for k,v in calc.items()):
                raise ValueError("cambió la estadística emparejada")
        else:
            save_json(path,calc)
        stats[p]=calc
    chart(stats,e)
    atomic_text(ROOT/"RESULTS.md",body(stats,e,a))
    part={p:dict(principal=s["gates"],n=s["n"],anclas=e["panels"][p]["groups"]["anclas"]["n"],
                 retencion_con_ancla=e["panels"][p]["retains"]) for p,s in stats.items()}
    total=sum(g["practice"]+g["probes"] for g in a["panels"].values())+sum(
        g["practice"]+g["probes"] for g in e["verified"].values())
    save_json(OUT/"cierre.json",dict(panels=part,independent_main_lives=2*size["n"],
              independent_followup_lives=2*load_json(EXTRA/"registro.json")["n"],replayed_games=total,
              decision_7_2_allowed=all(s["gates"]["adapts"] for s in stats.values())))
    seal(dest,[ROOT/"RESULTS.md",ROOT/"README.md",ROOT/"report71.py",ROOT/"review71.py",ROOT/"ANCLA.md",
               OUT/"registro_sello.json",OUT/"auditoria_sello.json",EXTRA/"resultado_sello.json",
               OUT/"curvas.png",OUT/"retencion.png",OUT/"cierre.json",*(OUT/(p+"_estimaciones.json") for p in PANELS)])


def audit_delivery():
    verify(OUT/"entrega_sello.json")
    verify(OUT/"registro_sello.json")
    verify(OUT/"auditoria_sello.json")
    verify(EXTRA/"registro_sello.json")
    verify(EXTRA/"diseno_piloto.json")
    verify(EXTRA/"resultado_sello.json")
    original=load_json(OUT/"registro.json")
    follow=load_json(EXTRA/"registro.json")
    assert original["panel_outputs_at_registration"]==0 and follow["heldout_at_registration"]==0
    for panel in ("piloto",*PANELS):
        verify(OUT/(panel+"_sello.json"))
        for folder in ((OUT/"vidas"/panel),(EXTRA/("ancla_"+panel))):
            for local in sorted(folder.glob("*/sello.json")):
                verify(local)
        if panel=="piloto":
            continue
        n,pairs=original["size"]["chosen"]["n"],original["size"]["chosen"]["pairs"]
        raw=OUT/"vidas"/panel
        results=load_json(OUT/(panel+"_estimaciones.json"))
        diffs=[]
        # Independent trapezoid integration from raw game margins, fixed 0/4/16/32 grid.
        for i in range(n):
            row=load_json(raw/f"{i:03d}"/"juicio.json")
            values=[]
            for arm in ("dinamico","congelado"):
                scores=[]
                for t in CUTS:
                    margins=np.asarray(row["arms"][arm]["B"][str(t)]["B"])
                    assert margins.shape==(2*pairs,)
                    scores.append(((margins>0).sum()+.5*(margins==0).sum())*100/len(margins))
                values.append(np.dot(scores,[2,8,14,8])/32-scores[0])
            diffs.append(values[0]-values[1])
        assert np.isclose(np.mean(diffs),results["estimates"]["primario"]["mean"],rtol=0,atol=1e-11)
        er=load_json(EXTRA/"resultado.json")["panels"][panel]
        changes=[]
        def points(v):
            x=np.asarray(v)
            return ((x>0).mean()+.5*(x==0).mean())*100
        for i in range(follow["n"]):
            row=load_json(EXTRA/("ancla_"+panel)/f"{i:03d}"/"juicio.json")
            prior=points(row["screen0"])
            current=points(row["scores"][str(follow["length"])])
            if current>=50 and current-prior>=15:
                changes.append(points(row["branches"]["dinamico"]["after"]["A"])-points(row["before"]["A"]))
        assert len(changes)==er["groups"]["anclas"]["n"]
        expected=er["groups"]["anclas"]["estimates"]["dinamico"]["retention"]["mean"]
        assert np.isclose(np.mean(changes),expected,rtol=0,atol=1e-11)
