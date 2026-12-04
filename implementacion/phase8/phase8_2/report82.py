"""Informe público y cierre del piloto de coevolución 8.2."""
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

from base72 import atomic_text,load_json,sha
from birth80 import decode
from design82 import EXTERIOR,FIELDS,HERE,METHODS,N,NODES,OUT,PREV,ROUNDS,TypedGenome,genesis,home
from diseno81 import commit
from estadistica_r4 import interval
from informe_arena import ci,k,n,sign
from stats82 import PRIMARY,SECONDARY

NAMES=dict(fijo="Banco fijo",reciente="Reciente",liga="Liga con archivo",diversa="Liga diversa",
           donante="Donante",por_tasa="Selección por tasa",tasa_fija="Tasa fija 0,45",sin_reactivar="Sin reactivar")
OPPONENTS=("Ronda norte","Seguidor","Neural 0","Cauta sur","Alternante","Neural 1")
SHORT=("Rec. G0","Rec. G1","Rec. G2","Liga G1","Liga G2","Diversa","Fijo","Donante","Por tasa","Tasa fija","Sin react.")
def yes(flag):
    return "Sí" if flag else "No"


def charts(data):
    eco=data["eco"]
    effects=eco["effects"]
    fig,ax=plt.subplots(figsize=(9.6,4.5))
    fig.subplots_adjust(left=.28,right=.95,top=.76,bottom=.27)
    fig.suptitle("¿Los hijos aprenden mejor ante rivales nuevos?",x=.05,y=.96,ha="left",fontsize=17,weight="bold",color="#17374c")
    fig.text(.05,.835,"Diferencia en la ganancia de área de aprendizaje entre G0 y G3, en puntos.",fontsize=10)
    ax.axvspan(-2,2,color="#eaf0f3",zorder=0)
    ax.axvline(0,color="#425567",linewidth=1)
    for row,(a,b) in enumerate(PRIMARY):
        obj=effects[a+"-"+b]["area"]
        m=obj["mean"]
        lo,hi=obj["ci"]
        ax.errorbar(m,row,xerr=[[m-lo],[hi-m]],color="#116e70",fmt="o",markersize=7,capsize=5,linewidth=2)
    endpoints=[effects[a+"-"+b]["area"]["ci"] for a,b in PRIMARY]
    ax.set_xlim(min(-2,min(lo for lo,hi in endpoints))-.35,max(2,max(hi for lo,hi in endpoints))+.35)
    ax.set_yticks(np.arange(len(PRIMARY)),[NAMES[a]+" − "+NAMES[b] for a,b in PRIMARY])
    ax.set_ylim(len(PRIMARY)-.5,-.6)
    ax.set_xlabel("Ventaja de la primera condición (puntos)",labelpad=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda z,p:n(z,0) if z%1==0 else n(z,1)))
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",alpha=.15)
    fig.text(.05,.07,"16 réplicas emparejadas · intervalos simultáneos del 95 % · franja de −2 a +2 puntos",fontsize=9,color="#405666")
    fig.savefig(OUT/"efectos.png",dpi=165,metadata={"Software":"TT1 8.2"})
    plt.close(fig)
    phases=data["cross"]["phases"]
    mats=[np.asarray(phases[tag]["mean"]) for tag in ("before","after")]
    lim=max(10.,5*np.ceil(max(np.abs(m-50).max() for m in mats)/5))
    fig,axes=plt.subplots(1,2,figsize=(12.6,6.8))
    fig.subplots_adjust(left=.09,right=.925,top=.78,bottom=.22,wspace=.35)
    fig.suptitle("Juego cruzado entre adultos de ligas independientes",x=.045,y=.97,ha="left",fontsize=17,weight="bold",color="#17374c")
    fig.text(.045,.90,"Cada casilla puntúa a la fila frente a la columna. El equilibrio de los dos sentidos se sitúa en 50.",fontsize=10)
    for ax,m,stage,title in zip(axes,mats,("before","after"),("Antes de practicar","Tras 16 partidas por adulto"),strict=True):
        im=ax.imshow(m,cmap="RdBu",norm=TwoSlopeNorm(50,vmin=50-lim,vmax=50+lim))
        ax.set_title(title,loc="left",fontsize=12,weight="bold",pad=10)
        ax.set_xticks(range(len(NODES)),SHORT,rotation=52,ha="right",fontsize=8)
        ax.set_yticks(range(len(NODES)),SHORT,fontsize=8)
        ax.tick_params(length=0)
        for i,j in np.argwhere(phases[stage]["edges"]):
            ax.plot(j,i,marker="o",markersize=3.1,color="white",markeredgecolor="#162c38",markeredgewidth=.45)
    bar=fig.colorbar(im,cax=fig.add_axes([.948,.285,.012,.41]))
    bar.ax.tick_params(labelsize=8)
    fig.text(.045,.066,"El punto marca una ventaja media superior a 55 y signo favorable en al menos 6 de las 8 parejas de ligas.",fontsize=9,color="#405666")
    fig.text(.045,.032,"Las condiciones sin sufijo de generación corresponden a G2. Los mismos mapas y asientos se usan en ambos momentos.",fontsize=9,color="#405666")
    fig.savefig(OUT/"juego_cruzado.png",dpi=150,metadata={"Software":"TT1 8.2"})
    plt.close(fig)


def genetics():
    summary={}
    for method in METHODS:
        generations=[]
        for g in (0,ROUNDS):
            alleles=[]
            for pod,side in product(range(N),(0,1)):
                genes=(genesis(pod,side,method) if g==0 else [TypedGenome.from_dict(v) for v in
                      load_json(home(pod,method,g-1)/"seleccion.json")["sides"][side]["offspring"]])
                alleles.extend((decode(ch).rate,decode(ch).margin) for ch in genes)
            generations.append(np.asarray(alleles).mean(0))
        summary[method]=generations
    return summary


def population(eco):
    cohort=np.asarray(eco["units"]).mean(0)
    genes=genetics()
    lines=["## Aprendizaje de las cohortes", "",
           "Cada área se expresa en puntos de 0 a 100 y da el mismo peso a cada uno de los seis rivales. Una victoria vale 100 y un empate 50. La media incluye los ocho individuos de ambos lados de cada réplica. Los dos controles con genotipo o acceso alterados tienen su propia cohorte G0.", "",
           "| Rivales y regla | Área G0 | Área G3 | Cambio | Área temprana G3 | Natal G3 | Terminal G3 | Retención G3 | Partidas hasta criterio | Alcanzan criterio |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m,(start,end) in zip(METHODS,cohort,strict=True):
        a=dict(zip(FIELDS,end,strict=True))
        lines.append(f"| {NAMES[m]} | {n(start[0])} | {n(end[0])} | {sign(end[0]-start[0])} | {n(a['temprana'])} | {n(a['natal'])} | {n(a['terminal'])} | {n(a['retencion'])} | {n(a['tiempo'])} | {n(a['alcanza'],1)} % |")
    lines.extend(["", "El área temprana cubre las primeras 24 partidas de cada visita. La retención evalúa los dos rivales diferentes del último. El tiempo corresponde a las tres primeras adquisiciones y exige dos cortes consecutivos con al menos 60 puntos. Cada caso que agota el horizonte cuenta como 96 partidas.", ""])
    av=np.asarray(eco["anchors"]).mean(0)
    lines.extend([f"En los mismos mundos, el fundador de tasa 0,90 obtuvo {n(av[0,0])} de área, su gemelo congelado {n(av[2,0])} y la referencia de tasa 0,45 con margen 1 obtuvo {n(av[1,0])}. La diferencia plástico menos congelado fue {sign(eco['controls'][0])} y {sign(eco['controls'][1])} en los dos paneles. La copia del fundador reprodujo el original partida a partida en los registros comprobados.", "",
                  "| Condición | Tasa expresada media G0 | Tasa G3 | Margen expresado medio G0 | Margen G3 |",
                  "|---|---:|---:|---:|---:|"])
    for m,(a,b) in genes.items():
        lines.append(f"| {NAMES[m]} | {n(a[0])} | {n(b[0])} | {n(a[1])} | {n(b[1])} |")
    lines.extend(["", "Son medias descriptivas de los 256 genomas por cohorte y condición. Elegir padres por tasa también cambia qué oponentes recibe la población contraria en la ronda siguiente. Para atribuir una puntuación al alelo de tasa hay que intervenir sobre ese alelo manteniendo fijo todo el calendario."])
    return lines


def evidence(eco):
    effects=eco["effects"]
    lines=["## Qué cambió al responder al rival", "",
           "Se compara el cambio G3−G0 entre condiciones emparejadas. Un valor positivo favorece a la primera condición. El criterio registrado pide una ventaja media de al menos 2 puntos, un límite inferior positivo, una media positiva en ambos paneles y sensibilidad del control plástico. El contraste con donante exige además que su dificultad esté calibrada.", "",
           "| Comparación | Diferencia de cambio | IC simultáneo del 95 % | Panel A | Panel B | Réplicas positivas | Cumple |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for a,b in PRIMARY:
        row=effects[a+"-"+b]
        lines.append(f"| {NAMES[a]} frente a {NAMES[b]} | {sign(row['area']['mean'])} | {ci(row['area'])} | {sign(row['panels'][0]['mean'])} | {sign(row['panels'][1]['mean'])} | {row['positive']}/{N} | {yes(row['passed'])} |")
    match=eco["calibration"]
    errors=np.array(match["strength"])
    lines+=["",f"Las sondas independientes de comprobación encontraron una distancia media de {n(match['mean'])} puntos en la fuerza media del rival donante. De los {errors.size} relevos, {int((errors<=10).sum())} quedaron dentro de 10 puntos ({n(100*match['coverage'],1)} %). La distancia media al comparar el perfil sonda por sonda fue {n(match['mean_profile'])}. La calibración exigía ≤5 puntos de error medio y al menos 75 % de relevos dentro de 10. Su alcance se limita a estas tres sondas.",
            "", "| Comparación diagnóstica | Diferencia de cambio | IC nominal del 95 % |", "|---|---:|---:|"]
    for a,b in SECONDARY:
        row=effects[a+"-"+b]["area"]
        lines.append(f"| {NAMES[a]} frente a {NAMES[b]} | {sign(row['mean'])} | {ci(row)} |")
    units=np.asarray(eco["units"])
    recent,low,fixed=map(METHODS.index,("reciente","por_tasa","tasa_fija"))
    absolute=interval(units[:,recent,1,0]-units[:,fixed,1,0])
    rate_effect=interval(units[:,low,1,0]-units[:,recent,1,0])
    lines+=["",f"El control de tasa fija comenzó y terminó con {n(units[:,fixed,1,0].mean())} puntos. Los hijos de reciente ganaron {sign(effects['reciente-tasa_fija']['area']['mean'])} puntos más durante las generaciones y su puntuación absoluta en G3 quedó a {sign(absolute['mean'])} puntos de ese control (IC nominal del 95 % {ci(absolute)}). Elegir directamente las tasas más bajas obtuvo {n(units[:,low,1,0].mean())} en G3, una diferencia de {sign(rate_effect['mean'])} sobre reciente (IC nominal {ci(rate_effect)})."]
    sizes=", ".join((NAMES[a]+" frente a "+NAMES[b]+" ("+str(effects[a+"-"+b]["size_for_two"] or ">512")+")") for a,b in PRIMARY)
    lines+=["",f"Con la dispersión emparejada de este piloto, la estimación de réplicas totales para detectar 2 puntos con potencia del 80 % y la misma corrección múltiple fue {sizes}. El cálculo usa una t no central y un mínimo de cuatro. La heterogeneidad entre juegos nuevos y el requisito de replicar el signo en dos paneles requieren un dimensionamiento propio."]
    return lines


def opponent_section(eco):
    rivals=np.array(eco["rivals"])[:,:,1,:].mean(0)
    gaps=np.asarray(eco["gap_scores"])
    lines=["## Transferencia por oponente y especialización","",
           "Cada columna puntúa el área durante la vida de los hijos G3. Las dos políticas neuronales proceden de ligas públicas anteriores. El resto sigue comportamientos programados.", "",
           "| Condición | "+" | ".join(OPPONENTS)+" |", "|---|"+"---:|"*6]
    for m,arr in zip(METHODS,rivals,strict=True):
        lines.append("| "+NAMES[m]+" | "+" | ".join(n(x) for x in arr)+" |")
    lines+=["","Tras las 480 partidas del juez común, cada organismo se congela y juega en mapas nuevos contra sus tres rivales habituales y los seis externos. Durante esa vida ya había practicado frente a tres de estos últimos. Una brecha negativa indica que el organismo puntúa más frente a los externos. La medida combina esa exposición reciente con la dificultad de los calendarios habituales. La cola inferior es la media de los mínimos por réplica.", "",
            "| Condición | Habituales | Externos | Peor externo | Brecha habitual menos externo |", "|---|---:|---:|---:|---:|"]
    for i,m in enumerate(METHODS):
        lines.append(f"| {NAMES[m]} | {n(gaps[:,i,:3].mean())} | {n(gaps[:,i,3:].mean())} | {n(gaps[:,i,3:].min(1).mean())} | {sign(eco['gaps'][m]['mean'])} |")
    h=eco["specialization"]
    lines+=["",f"La reducción de brecha al añadir archivo fue {sign(h['reduction']['mean'])} puntos, IC del 95 % {ci(h['reduction'])}. El límite inferior unilateral del 95 % fue {sign(h['ni_area']['ci'][0])} para el área externa y {sign(h['ni_worst']['ci'][0])} para el peor rival. El margen permitido en ambas era −2. La hipótesis H8 de menor especialización {'cumplió' if h['passed'] else 'quedó sin cumplir'} el criterio conjunto."]
    return lines


def duels(result):
    before,after=(result["phases"][p] for p in ("before","after"))
    lines=["## Juego cruzado entre adultos", "",
           "Ocho parejas disjuntas de ligas aportan las matrices. Se cruzaron sus 11 tipos de campeón, primero congelados y después de que cada adulto practicara 16 partidas contra la instantánea inicial del contrario. Se intercambian las orientaciones y se mantiene el banco de mapas de examen. Estos adultos tenían 480 y 496 partidas de experiencia, respectivamente.", "",
           "![Puntuación de cada campeón contra los demás, antes y después de practicar](artifacts/juego_cruzado.png)","",
           "| Momento | Ventajas superiores a 55 con apoyo en seis parejas | Ciclos de tres ventajas | Mayor puntuación directa simetrizada |",
           "|---|---:|---:|---|"]
    for stage,title in ((before,"Congelados"),(after,"Después de practicar")):
        means=np.asarray(stage["mean"])
        a,b=np.unravel_index(means.argmax(),means.shape)
        lines.append(f"| {title} | {int(np.sum(stage['edges']))} | {len(stage['cycles'])} | {SHORT[a]} frente a {SHORT[b]}, {n(means[a,b])} |")
    initial,final=map(lambda s:np.asarray(s["edges"]),[before,after])
    lines+=["",f"Persistieron {int((initial&final).sum())} aristas en la misma dirección. Se añadieron {int((~initial&final).sum())} y desaparecieron {int((initial&~final).sum())}. La regla de 55 puntos y seis parejas es descriptiva. La comparación entre matrices mide cuánto cambia un emparejamiento cuando practican ambos lados. La transmisión se evalúa con los recién nacidos del juez exterior.", "",
            "Los índices de los ciclos y las ocho matrices por momento están disponibles para reproducir cada comparación. [Matrices y ciclos](artifacts/resultados.json)"]
    return lines


def resources(audit):
    counts=audit["counts"]
    labels={"evolucion":"Ocho condiciones locales","fuente":"Dieciséis ligas donantes privadas","juez":"Juez común, anclas y brechas"}
    lines=["## Presupuesto y comprobaciones", "",
           "| Etapa | Vidas de 480 partidas | Práctica o exposición | Examen | Partidas frente a sondas | Observaciones de 8 pasos |",
           "|---|---:|---:|---:|---:|---:|"]
    for key,label in labels.items():
        v=counts[key]
        lines.append(f"| {label} | {k(v['lives'])} | {k(v['practice'])} | {k(v['exam'])} | {k(v.get('probes',0))} | {k(v['scouts'])} |")
    cross=counts["cruces"]
    lines+= [f"| Calibración del banco inicial | — | — | — | {k(audit['initial_probes'])} | — |",
             f"| Juego cruzado de adultos | — | {k(cross['duel_practice'])} | {k(cross['arbitrated'])} | — | {k(cross['scouts'])} |"]
    complete=sum(v.get("lives",0) for v in counts.values())
    births=sum(v.get("births",0) for v in counts.values())
    states=sum(v.get("states",0) for v in counts.values())
    hardware=max(v["peak_mib"] for v in counts.values())
    cpu=sum(v["cpu_sec"] for v in counts.values())
    wall=sum(audit["wall_seconds"].values())
    proc=audit["links"]
    lines+=["", f"Se completaron {k(complete)} vidas físicas y {k(births)} nacimientos con pedigrí, incluidos los donantes. En G0 se reutilizó el resultado exterior cuando eran idénticos los dos alelos, el mundo y las reglas de aprendizaje. La práctica del control congelado se cuenta como exposición. Los métodos científicos recibieron presupuestos iguales de práctica por individuo. La construcción y calibración de la fuente donante se contabiliza aparte.",
            "",f"La auditoría comprobó {k(states)} estados, {k(sum(audit['partitions'].values()))} semillas numéricas distintas dentro del piloto, {k(sum(counts[x]['arbitrated'] for x in labels))} partidas testigo de las vidas y las {k(cross['arbitrated'])} cintas enteras de los duelos cruzados. Reejecutó desde el estado inicial dos tramos de vida y un lado completo de juego cruzado con su adaptación. Verificó los {proc['donor_slots']} relevos donantes, los {proc['historical_slots']} usos del archivo de rivales en las dos ligas y los {proc['reciprocal_slots']} relevos recíprocos del régimen reciente.",
            "",f"Los tramos de generación, juez y cruces emplearon {n(wall/60,1)} minutos de pared, con 16 procesos configurados en CPU y hasta ocho en el cruce final. Los bloques físicos con recibo registraron {n(cpu/3600)} horas de CPU acumulada. El mayor pico de memoria residente registrado por proceso fue {n(hardware,0)} MiB. Las sondas de calibración y el análisis posterior quedan fuera del contador de CPU de los bloques. El simulador utilizó el entorno Mamba del proyecto y consumió cero horas de GPU.",
            "",f"En cada decisión, las dos cabezas del actor usan 32 coeficientes entre parte común y rama activa. En los checkpoints se observaron hasta {max(v.get('peak_stored_head_weights',0) for v in counts.values())} coeficientes de cabeza contando ramas residentes y archivadas. El lector, el router, las huellas de memoria y los datos del optimizador quedan en el estado completo. De los 64 loci, dos podían variar en la campaña.",
            "", "La tabla cuenta oportunidades y decisiones durante selección y juez. Los valores agregan múltiples ocasiones en una misma vida. En G0 la información del juez se comparte para los métodos con idénticas reglas, por lo que se listan acciones por cada cien oportunidades registradas.", "",
            "| Condición | Reactivaciones / 100 ocasiones legales | Checkpoints con una rama archivada |", "|---|---:|---:|"]
    for method in ("reciente","liga","diversa","sin_reactivar"):
        m=audit["per_method"][method]
        lines.append(f"| {NAMES[method]} | {n(100*m.get('wakes',0)/m['legal'])} | {n(100*m['states_with_archive']/m['states'],1)} % |")
    lines+=["","[Auditoría numérica](artifacts/auditoria.json) · [Compromiso antes de seleccionar](artifacts/registro.json) · [Instrucciones de reproducción](README.md)"]
    return lines


def decisions(eco):
    effects=eco["effects"]
    primary=[effects[a+"-"+b] for a,b in PRIMARY]
    supported=[NAMES[a]+" frente a "+NAMES[b] for (a,b),v in zip(PRIMARY,primary,strict=True) if v["passed"]]
    summary=("El criterio primario se alcanzó para "+", ".join(supported)+"." if supported else
             "Ninguna de las tres comparaciones alcanzó la ventaja práctica registrada de 2 puntos con los demás requisitos.")
    inside=[NAMES[a].lower()+" frente a "+NAMES[b].lower() for (a,b),v in zip(PRIMARY,primary,strict=True)
            if -2<v["area"]["ci"][0] and v["area"]["ci"][1]<2]
    if len(inside)==len(PRIMARY):
        bounded=" Los tres intervalos simultáneos del 95 % quedaron enteros entre −2 y +2 puntos."
    else:
        bounded=(" Los intervalos completos quedaron entre −2 y +2 puntos en "+", ".join(inside)+"." if inside else "")
    r=effects["reciente-fijo"]["area"]
    d=effects["reciente-donante"]["area"]
    l=effects["liga-reciente"]["area"]
    para=f"En 16 réplicas, cambiar del banco fijo al rival reciente dio {sign(r['mean'])} puntos de área a los descendientes. Frente a rivales de una liga donante comparable, la diferencia fue {sign(d['mean'])}. Añadir un rival histórico al reciente dio {sign(l['mean'])}. {summary}{bounded}"
    recommendation=("Conservaría en la siguiente réplica las condiciones que superaron el criterio, junto con el banco fijo y el donante calibrado." if supported else
                    "Pasaría al primer ensayo de herencia de 8.3 con el banco fijo y la selección directa por tasa como referencias. En gemelos recién nacidos del mismo genoma y ante idénticos rivales, restauraría la tasa, el margen y ambos al valor fundador. La intervención recíproca implantaría cada alelo tardío en el fundador. Así se puede medir qué parte de la diferencia pasa por cada regla heredada.")
    scope="Este piloto mide tres rondas en una arena pública, dos loci y seis oponentes externos a la selección. El juez reutiliza las reglas del mismo juego. Una conclusión sobre aprender una familia de juegos nueva requiere el ensayo reservado previsto en 8.4. Las diferencias de un adulto después de 16 partidas describen adaptación durante su propia vida."
    return para,[recommendation,"",scope]


def manifest():
    game=[p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py",".md",".sh")]
    game.extend(p for p in OUT.rglob("*") if p.is_file() and p.name!="cierre.json" and p.suffix in (".json",".gz",".png"))
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(game)}


def report():
    result=load_json(OUT/"resultados.json")
    audit=load_json(OUT/"auditoria.json")
    if not audit["verified"] or audit["result"]!=sha(OUT/"resultados.json"):
        raise ValueError("la auditoría no corresponde a los datos finales")
    eco=result["eco"]
    intro,decision=decisions(eco)
    charts(result)
    lines=["# 8.2 · ¿Mejora el descendiente cuando su rival también evoluciona?", "",intro,"",
           "Dos poblaciones por réplica seleccionaron progenitores durante tres rondas. Antes del examen se sellaron todos los genomas. Cada hijo comenzó con el cuerpo y la memoria reiniciados. La ventaja genética se midió por la curva de aprendizaje de toda la cohorte frente a cuatro rivales programados y dos neuronales ajenos a la selección.",
           "","![Tres contrastes emparejados con intervalos simultáneos](artifacts/efectos.png)",""]
    for section in (evidence(eco),population(eco),opponent_section(eco),duels(result["cross"]),resources(audit)):
        lines+=section+[""]
    lines+=["## Decisión","",*decision,""]
    atomic_text(HERE/"RESULTS.md","\n".join(lines))
    commit(OUT/"cierre.json",dict(previous=sha(PREV/"artifacts/cierre.json"),files=manifest()))


def verify():
    from informe_r4 import verify as previous
    previous()
    value=load_json(OUT/"cierre.json")
    if value["previous"]!=sha(PREV/"artifacts/cierre.json") or value["files"]!=manifest():
        raise ValueError("los archivos difieren del cierre de 8.2")
    print("Cierre 8.2 ·",len(value["files"]),"archivos verificados",flush=True)
