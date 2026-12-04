"""Render the verified phase results and comparisons used in the thesis."""
import numpy as np
from base63 import ROOT,OUT,PANELS,PILOT
from campaign_r8 import seal,tree
from common53 import check
from neurodev_galaxy2.durability import load_json
from diagnostic63 import R,diagnose

def number(x,digits=2,sign=False):
    if round(x,digits)==0:x=0.
    return format(x,("+" if sign else "")+f".{digits}f").replace("-", "−").replace(".",",")

def pp(v):
    return number(100*v["mean"],sign=True)

def interval(v):
    return f'{pp(v)} [{number(100*v["ci"][0],sign=True)} a {number(100*v["ci"][1],sign=True)}]'

def percent(v):
    return number(v["mean"]*100)

def count(v):
    return f'{v:,}'.replace(",",".")

def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]+["---:"]*(len(headers)-1))+"|",
                       *["| "+" | ".join(map(str,row))+" |" for row in rows]])

def figure(panels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.20),gridspec_kw={"width_ratios":[1,1.05]})
    fig.subplots_adjust(left=.177,bottom=.245,right=.976,top=.84,wspace=.74)
    labels=["Principal","Réplica"];colors=["#176b61","#9b4a19"];marks=["o","s"]
    pairs=("gradual-constante","gradual-repartido","gradual-autonomo","constante-autonomo")
    transfer=(("cercana",0),("cercana",3),("distante",0),("distante",3))
    for g,p in enumerate(PANELS):
        v=panels[p]
        series=([v["contrastes"][key]["A"][-1] for key in pairs],
                [v["D"][rule]["contrastes"]["gradual-desde_cero"][t] for rule,t in transfer])
        for ax,data in zip(axes,series,strict=True):
            for j,s in enumerate(data):
                avg=100*s["mean"];lo,hi=np.asarray(s["ci"])*100
                ax.errorbar(avg,3-j+(.11 if g==0 else -.11),xerr=[[avg-lo],[hi-avg]],capsize=3,
                            marker=marks[g],color=colors[g],lw=1.4,ms=5.5,linestyle="none")
    axes[0].set_yticks([3,2,1,0],["Gradual − constante","Gradual − repartido","Gradual − autónomo","Constante − autónomo"])
    axes[1].set_yticks([3,2,1,0],["Cercana · al llegar","Cercana · 32 ejemplos","Distante · al llegar","Distante · 32 ejemplos"])
    axes[0].set(title="Retención después de cuatro visitas",xlabel="Diferencia de exactitud en A (pp)",xlim=(-2.30,2.14),xticks=[-2,-1,0,1,2])
    axes[1].set(title="Transferencia a una regla nueva",xlabel="Ventaja sobre un alumno nuevo (pp)")
    axes[0].axvline(-2,linestyle="--",lw=1.1,color="#727d87")
    for ax in axes:
        ax.set_ylim(-.47,3.47);ax.set_title(ax.get_title(),fontsize=13,fontweight="bold",pad=14)
        ax.axvline(0,lw=.85,color="#697177");ax.grid(axis="x",lw=.5,color="#d4dbdf");ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0,pad=6,labelsize=9)
    handles=[Line2D([],[],marker=marks[i],color=colors[i],linestyle="none",label=s) for i,s in enumerate(labels)]
    handles.append(Line2D([],[],ls="--",color="#727d87",label="Margen de no inferioridad en A"))
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.02),ncol=3,frameon=False,fontsize=9)
    fig.savefig(OUT/"retirada_y_transferencia.png",dpi=170,facecolor="white")
    plt.close(fig)

def write_report(data,diagnostic,audit):
    a,b=(data["panels"][p] for p in PANELS)
    dp,dr=(diagnostic["panels"][p] for p in PANELS)
    alloc=load_json(OUT/"allocation.json")
    primary=[d["contrastes"]["gradual-constante"] for d in (a,b)]
    rows=[]
    for text,key in (("Gradual frente a constante","gradual-constante"),("Gradual frente a reparto de igual dosis","gradual-repartido"),
                     ("Gradual frente al alumno autónomo activo","gradual-autonomo"),("Constante frente al alumno autónomo activo","constante-autonomo"),
                     ("Intermitente frente a reparto de igual dosis","intermitente-repartido"),("Tardío frente a gradual","tardio-gradual")):
        rows.append([text,*[interval(d["contrastes"][key]["A"][-1]) for d in (a,b)]])
    main_table=table(["Contraste después de la interferencia","Principal, pp [IC 95 %]","Réplica, pp [IC 95 %]"],rows)
    absolutes=[]
    for label,k in (("Constante","constante"),("Gradual","gradual"),("Repartido","repartido"),("Intermitente","intermitente"),
                    ("Tardío","tardio"),("Autónomo activo","autonomo"),("Aleatorio","aleatorio")):
        absvals=[d["absoluto"][k]["A"] for d in (a,b)]
        absolutes.append([label,str(a["consultas"][k]["por_caso_con_mentor"][0]),*[
            f'{percent(v[0])} / {percent(v[-1])}' for v in absvals]])
    abs_table=table(["Calendario","Consultas con mentor disponible","Principal, inmediato / diferido (%)","Réplica, inmediato / diferido (%)"],absolutes)
    transfers=[]
    for lab,rule in (("Cercana","cercana"),("Distante","distante")):
        for when,t in (("al llegar",0),("tras 32 ejemplos",3),("tras 192 ejemplos",5)):
            transfers.append([lab+", "+when,*[interval(d["D"][rule]["contrastes"]["gradual-desde_cero"][t]) for d in (a,b)]])
    d_table=table(["Alumno experimentado gradual frente a uno nuevo","Principal, pp [IC 95 %]","Réplica, pp [IC 95 %]"],transfers)
    diag_rows=[]
    for label,rule in (("Cercana","cercana"),("Distante","distante")):
        for what,key in (("D a 32 ejemplos",("D",1)),("D a 192 ejemplos",("D",2)),("A al terminar D",("A",None)),
                         ("otras tres tareas al terminar D",("otras",None))):
            effects=[]
            for d in (dp,dr):
                term=d[rule]["vaciar_replay_con_pesos"][key[0]]
                effects.append(interval(term[key[1]] if key[1] is not None else term))
            diag_rows.append([label+", "+what,*effects])
    diag_table=table(["Vaciar el replay conservando los pesos","Principal, pp [IC 95 %]","Réplica, pp [IC 95 %]"],diag_rows)
    domains=[]
    for name,title in (("text20","20 Newsgroups"),("har","Actividad humana"),("k49lt","Caracteres K49"),("cifar100","CIFAR-100")):
        subs=[d["subgrupos"][name] for d in (a,b)]
        domains.append([title,*[f'{s["mentor"]}/{s["cases"]} · {interval(s["primary"])}' for s in subs]])
    dom_table=table(["Dominio","Principal, con mentor / casos y diferencia en pp","Réplica, con mentor / casos y diferencia en pp"],domains)
    anatomy_rows=[]
    for title,k,mode in (("Ramas creadas en los tres encuentros de A","lesson_grow",False),
                         ("Ramas reutilizadas en A","lesson_reuse",False),("Reactivaciones desde el archivo en A","lesson_wake",False),
                         ("Ramas creadas en las cuatro interferencias","interference_grow",False),
                         ("Reutilizaciones durante la interferencia","interference_reuse",False),
                         ("Reactivaciones durante la interferencia","interference_wake",False),
                         ("Podas durante la interferencia","interference_prune",False),
                         ("Rutas previas que cambian tras cuatro visitas","changed_prior_routes",False),
                         ("Rama de A todavía asignada a A (%)","retained_A",True),
                         ("Parámetros corporales activos al cuarto encuentro","active_delayed",False)):
        cells=[]
        for d in (a,b):
            v=d["anatomia"][k]
            cells.append(" / ".join(number(v[arm]["mean"]*(100 if mode else 1)) for arm in ("gradual","constante")))
        anatomy_rows.append([title,*cells])
    tissue=table(["Medida media por situación","Principal, gradual / constante","Réplica, gradual / constante"],anatomy_rows)
    c1,c2=[d["cobertura"] for d in (a,b)]
    counts=audit["counts"]; totale=lambda key:sum(d[key] for d in counts.values())
    fmt_groups=lambda d:f'{d["lesionados"]}/{d["intentos_lesion"]}'
    cpu=sum(d["coste"]["autonomy_cpu_s"]+d["coste"]["teaching_cpu_s"] for d in (a,b))
    read_cost=load_json(OUT/"sensors/confirm_public_cost.json")
    summary=f'''# Phase 6.3 · Qué cambia cuando se retira el mentor

**Con 72 consultas por alumno se conservó el rendimiento del profesor constante dentro del margen fijado de 2 puntos porcentuales.** Tras cuatro encuentros sin ayuda, la diferencia del gradual frente al calendario constante de 144 consultas fue {pp(primary[0]["A"][-1])} y {pp(primary[1]["A"][-1])} pp. Los intervalos excluyeron cero y el margen de −2 pp en ambos paneles. H6, que predecía superioridad de la retirada, quedó sin respaldo. El resultado favorable corresponde al ahorro de consultas con una pequeña pérdida de precisión. [Decisiones y datos confirmatorios](artifacts/results.json)

## Cuánto puede hacer el alumno solo

Los gemelos partieron del mismo checkpoint y practicaron la tarea A durante seis lotes de 16 ejemplos, más ocho ejemplos de soporte para R13 al principio de cada uno de tres encuentros. Cuando tuvo turno, el mentor eligió ejemplos etiquetados que resolvía mejor que el alumno. En los turnos sin ayuda el alumno activo priorizó sus propias dificultades. Después sólo se entregó el checkpoint nativo del alumno, incluido su replay de etiquetas verdaderas. El examen inmediato, los cuatro encuentros de interferencia y las dos reglas nuevas se ejecutaron sin acceso al profesor. [Protocolo y secuencias de consulta](PROTOCOL.md) · [Ejecución autónoma](autonomy63.py)

{main_table}

El contraste gradual frente a repartido compara **72 consultas reales con 72**. Sus intervalos excluyen una ventaja de +2 pp del gradual en ambos paneles. Los dos calendarios eligieron lotes diferentes en {number(100*c1["pasos_distintos_gradual_repartido"]/c1["pasos_con_profesor"],1)} % y {number(100*c2["pasos_distintos_gradual_repartido"]/c2["pasos_con_profesor"],1)} % de los pasos con mentor disponible. En el promedio de las otras tres tareas el cambio gradual frente a constante fue {interval(primary[0]["others"][-1])} y {interval(primary[1]["others"][-1])} pp. En la peor de esas tareas fue {interval(primary[0]["worst"][-1])} y {interval(primary[1]["worst"][-1])} pp. [Contrastes pareados por vida](artifacts/results.json)

{abs_table}

Los promedios incluyen situaciones sin profesor competente. En ellas se aplicó práctica autónoma activa a todos los calendarios docentes. La diferencia diferida gradual frente a constante entre alumnos nuevos fue {pp(a["subgrupos"]["nuevo"]["primary"])} y {pp(b["subgrupos"]["nuevo"]["primary"])} pp. Entre los lesionados fue {pp(a["subgrupos"]["lesionado"]["primary"])} y {pp(b["subgrupos"]["lesionado"]["primary"])} pp. La hipótesis se decidió sobre el agregado previamente definido. [Resultados por tipo de alumno](artifacts/results.json)

![Diferencias pareadas entre calendarios en A y transferencia del alumno con experiencia a dos reglas nuevas.](artifacts/retirada_y_transferencia.png)

Las barras muestran IC del 95 % por vida. El desarrollo corporal, los profesores y las capacidades de una vida se remuestrean juntos. El panel de transferencia compara organismos con el mismo lector y capacidad. [Figura de la campaña](artifacts/retirada_y_transferencia.png)

## Al comenzar otra tarea

La regla cercana intercambia dos etiquetas nativas de grupos distintos. La distante cambia más la agrupación. Ambas conservan la modalidad, la cantidad de salidas y la señal sensorial de contexto. El alumno llega sin conocer la nueva correspondencia. Tras la primera lectura recibe ocho ejemplos de soporte de decisión y los lotes de práctica indicados. Cada regla arranca desde el mismo checkpoint posterior a la interferencia.

{d_table}

Con 32 ejemplos, el historial previo del organismo aceleró la adquisición de la regla cercana y frenó la de la distante. La comparación específica del calendario gradual frente al constante en ese mismo momento fue {pp(a["D"]["cercana"]["contrastes"]["gradual-constante"][3])} y {pp(b["D"]["cercana"]["contrastes"]["gradual-constante"][3])} pp en la cercana, y {pp(a["D"]["distante"]["contrastes"]["gradual-constante"][3])} y {pp(b["D"]["distante"]["contrastes"]["gradual-constante"][3])} pp en la distante. La magnitud de la transferencia corresponde sobre todo a la experiencia acumulada del organismo. [Transferencia, adquisición y retención de A tras D](artifacts/results.json)

## Qué aportaron los pesos y el replay

El contraste de reglas motivó una intervención exploratoria posterior sobre los mismos linajes y jueces. Desde cada alumno gradual tras cuatro visitas se cruzaron pesos corporales intactos o puestos a cero con replay intacto o vacío. La topología, lector, controlador, reloj e IDs de D se mantuvieron emparejados. Con el replay vacío, el algoritmo nativo dedica sus ocho plazas auxiliares a repetir ejemplos del lote actual. La tabla mide el efecto de ese cambio conservando los pesos. [Diseño del diagnóstico](DIAGNOSTICO_D.md)

{diag_table}

Con replay intacto, al borrar los pesos la exactitud en D a 32 ejemplos cambió en {pp(dp["distante"]["borrar_pesos_con_replay"]["D"][1])} y {pp(dr["distante"]["borrar_pesos_con_replay"]["D"][1])} pp en la regla distante. Incluso allí había información aprovechable en los pesos. Dedicar las plazas de replay a la regla actual permitió aprovecharla más rápido, con un coste posterior sobre las capacidades antiguas. El gemelo intacto reprodujo el checkpoint final del estudio principal en cada bifurcación. La interpretación se limita a esta intervención y a organismos de esta anatomía. [Resultados factoriales y control con reloj igualado](artifacts/diagnostico_D/results.json)

## Desarrollo del cuerpo y cobertura

{tissue}

Una reactivación recupera una rama archivada. El porcentaje de conservación sigue la identidad física de la rama que servía a A al retirar el mentor. La estructura puede conservar parte de la función mediante otras rutas o el tronco. Los parámetros activos de la tabla corresponden al cuerpo y se contabilizan aparte del lector congelado. Todos los organismos heredaron el controlador R13. Los cambios de rutas y ramas son desarrollo durante la vida. [Acciones y rutas persistentes](artifacts/results.json)

{dom_table}

Se verificaron físicamente {fmt_groups(c1)} y {fmt_groups(c2)} lesiones intentadas. Hubo {c1["mentor"]}/{c1["casos"]} y {c2["mentor"]}/{c2["casos"]} situaciones con mentor competente. Los intervalos por dominio son descriptivos. La disponibilidad menor en CIFAR-100 limita lo que se puede atribuir a tutoría en imágenes. [Criterios de inclusión](PROTOCOL.md) · [Cobertura por dominio](artifacts/results.json)

## Presupuesto, auditoría y decisión

- **Población.** Ocho vidas piloto y dos paneles nuevos de {alloc["n"]} vidas. Hubo {count(c1["casos"]+c2["casos"])} situaciones confirmatorias y siete calendarios por situación. La simulación fijada antes del piloto estimó {number(100*alloc["powers"][str(alloc["n"])],1)} % de potencia para detectar +2 pp con una DE conservadora de {number(100*alloc["sd_simulation"],1)} pp. Se exigió el resultado en ambos paneles. Se comparten corpus y ejemplos de ajuste sensorial. Cada panel tiene alumnos, donantes, lectores e IDs de examen propios. Los IC condicionan en esos conjuntos de ejemplos. [Calibración](artifacts/allocation.json) · [Particiones](SENSORES.md)
- **Coste.** Se ajustaron {count(audit["reader_models"])} lectores de cuatro dominios con el entorno Mamba `ml-repro-pytorch` y la RTX 5090. Preparar y codificar los lectores públicos confirmatorios tomó {number(read_cost["wall_s"],1)} s de reloj. Los trabajadores de docencia y autonomía consumieron juntos {number(cpu,1)} segundos de CPU en la confirmación. Cada política inspeccionó el mismo banco de 144 etiquetas para la comparación y entregó 96 ejemplos actuales más 24 de soporte. Los cuatro candidatos a mentor por tarea y vida se prepararon antes del sorteo. En confirmación eso supuso {count(sum(d["coste"]["teacher_training_examples"] for d in (a,b)))} presentaciones actuales de los donantes. El 50 % de ahorro se refiere a consultas de selección durante la lección. [Coste sensorial](artifacts/sensors/confirm_public_cost.json) · [Coste docente y consultas efectivas](artifacts/results.json)
- **Integridad.** El ejecutor autónomo tenía permitido leer exactamente diez archivos del ensayo por vida, los dos de entrega y los ocho bancos públicos del alumno. En un proceso separado, la auditoría reprodujo {count(totale("native_lesson_updates"))} actualizaciones y verificó {count(totale("exact_detached_checkpoints"))} checkpoints de retirada y {count(totale("native_exam_scores"))} puntuaciones con la predicción nativa, incluyendo el piloto. En una muestra predefinida por vida reejecutó {count(totale("interference_encounters_replayed"))} encuentros de interferencia y {count(totale("novel_encounters_replayed"))} encuentros en reglas nuevas. También recalculó independientemente el contraste primario y sus intervalos. [Auditoría](artifacts/audit.json)

**Decisión.** Phase 6.3 queda cerrada. El profesor constante es la referencia de mayor rendimiento medio en A de estos dos paneles. El gradual permite ahorrar consultas dentro del margen de 2 pp. La evidencia de transferencia apunta a que seleccionar qué recordar puede ser tan importante como seleccionar cuándo pedir ayuda. En 6.4 corresponde cruzar la huella de 6.1 con el mentor manteniendo comparables los presupuestos, y medir conjuntamente la nueva capacidad y la conservación de las anteriores. [Plan de Phase 6](../PLAN.md)

Desde la raíz de TT1, `bash phase6/phase6_3/run.sh all` reproduce o reanuda la campaña. `bash phase6/phase6_3/run.sh test` ejecuta las pruebas de comportamiento y `bash phase6/phase6_3/run.sh verify` verifica los sellos.
'''
    (ROOT/"RESULTS.md").write_text(summary)

def deliver():
    end=OUT/"delivery.json"
    if end.exists():check(end);return
    for f in ("results_seal.json","audit_seal.json"):check(OUT/f)
    diagnose()
    data=load_json(OUT/"results.json")
    figure(data["panels"])
    write_report(data,load_json(R/"results.json"),load_json(OUT/"audit.json"))
    seal(end,[OUT/"results_seal.json",OUT/"audit_seal.json",R/"results_seal.json",ROOT/"report63.py",ROOT/"RESULTS.md",
              ROOT/"test63.py",ROOT/"diagnostic63.py",ROOT/"DIAGNOSTICO_D.md",OUT/"retirada_y_transferencia.png",*tree(R)])
    print("Informe, figura y cierre verificados.",flush=True)

if __name__=="__main__":deliver()
