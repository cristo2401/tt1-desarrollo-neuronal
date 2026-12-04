"""Informe de la regla de activación y de los controles somáticos."""
from itertools import product
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from base72 import atomic_text,load_json,sha
from design_r2 import read_group
from diseno81 import commit
from estadistica_r4 import interval
from informe_arena import n,k,sign,ci
from diseno import ARMS,CUTS,DELAY,HERE,METHODS,N,OUT,PHYSICAL,PREV,TASKS
from estadistica import CONTRASTS
from prefijos import analyse_prefixes

TASK_NAMES=("Arena familiar","Flechas rotadas","Arena con rival alternante","Flechas directas")
NAMES=dict(encendida="Encendida desde el inicio",apagada="Apagada al inicio",soporte="Decisión con soporte",
           media="Mitad desde el inicio",fija0="Soporte y peso 0",fija05="Soporte y peso 0,5",fija1="Soporte y peso 1",
           intercambio="Decisión del otro escenario",soma="Soma original",adulto="Adulto con pesos igualados",
           sin_reservorio="Adulto con reservorio vacío",sin_basal="Adulto con retorno basal a cero")
COMPARISONS=("Arena, soporte − encendida","Arena, soporte − apagada","Flechas rotadas, soporte − encendida",
             "Flechas rotadas, soporte − apagada","Adulto igualado − joven encendido","Adulto igualado − reservorio vacío",
             "Adulto igualado − retorno basal a cero")


def curves():
    acc=np.zeros((2,4,8))
    count=0
    for p,m,s,rep in product(range(N),METHODS,(0,1),(0,1)):
        loc=OUT/"vidas"/f"l{p:02d}"/m
        prefix=f"s{s}m{rep}"
        select=read_group(loc/(prefix+"_soporte.json.gz"))
        for j,task in enumerate(TASKS[:2]):
            raw=read_group(loc/(prefix+"_"+task+".json.gz"))
            y=np.asarray([[r["score"] for r in cut] for cut in raw["records"]]).T
            alpha=select[j]["alpha"]
            delayed=y[PHYSICAL.index(DELAY[(0.,.5,1.).index(alpha)])]
            mixture=y[[PHYSICAL.index(a) for a in ("fija0","fija1")]].mean(0)
            for i,name in enumerate(("encendida","apagada","media","soporte")):
                if name=="soporte":
                    arr=np.r_[mixture[:3],delayed[2:]]
                else:
                    row=y[PHYSICAL.index(name)]
                    arr=np.r_[row[:3],row[2:]]
                acc[j,i]+=arr
        count+=1
    return acc/count


def chart():
    arr=curves()
    fig,axs=plt.subplots(1,2,figsize=(11.4,5.1),sharey=True)
    fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.26,wspace=.14)
    fig.suptitle("Qué cuesta decidir si conviene usar una rama heredada",x=.035,y=.96,ha="left",fontsize=16,weight="bold")
    fig.text(.035,.853,"Puntuación en mapas nuevos, con el mismo presupuesto total de 96 encuentros.",fontsize=10)
    for j,ax in enumerate(axs):
        ax.axvspan(0,16,color="#eaf0f3")
        for i,(label,color,style) in enumerate(zip(("Encendida","Apagada","Mitad fija","Con soporte"),("#a54b30","#315264","#8877a2","#007668"),("--","-.",":","-"),strict=True)):
            ax.plot([0,8,16,16,24,40,64,96],arr[j,i],label=label,color=color,ls=style,
                    lw=2.5 if i==3 else 1.6,marker="o" if i==3 else None,ms=4)
        ax.set_title(TASK_NAMES[j],loc="left",weight="bold",fontsize=12)
        ax.set_ylim(-2,102)
        ax.set_xticks([0,16,40,64,96])
        ax.set_xlabel("Encuentros consumidos")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.13)
    axs[0].set_ylabel("Puntuación (0–100)")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.075),ncol=4,frameon=False)
    fig.text(.035,.025,"En la franja sombreada el selector prueba ambos extremos. El salto en 16 corresponde a aplicar su decisión.",fontsize=9,color="#415664")
    fig.savefig(OUT/"activacion.png",dpi=155,metadata={"Software":"TT1 8.3-R1"})
    plt.close(fig)


def contrasts(effects,start,stop):
    rows=["| Comparación | Diferencia de área | IC simultáneo del 95 % | Panel A | Panel B | Criterio | Dictamen |",
          "|---|---:|---:|---:|---:|---|---|"]
    for i in range(start,stop):
        obj=effects[CONTRASTS[i][0]]
        criterion=("Conservar, margen −5" if obj["kind"]=="ni" else "Mejorar al menos "+sign(obj["margin"]))
        rows.append(f"| {COMPARISONS[i]} | {sign(obj['mean'])} | {ci(obj)} | {sign(obj['panels'][0])} | {sign(obj['panels'][1])} | {criterion} | {'Cumple' if obj['passed'] else 'Pendiente'} |")
    return rows


def report():
    data=load_json(OUT/"resultados.json")
    audit=load_json(OUT/"auditoria.json")
    assert audit["result"]==sha(OUT/"resultados.json") and audit["verified"]
    x=np.asarray(data["units"])
    means=x.mean((0,1))
    choices=np.asarray(data["alphas"])
    eff=data["effects"]
    cost=audit["costs"]
    extra=analyse_prefixes()
    chart()
    on,off,gate=map(ARMS.index,("encendida","apagada","soporte"))
    lines=["# 8.3-R1 · Cuándo activar una rama heredada","",
           f"Con los mismos 128 bytes y usando sólo recompensas de soporte, la regla activó la rama en {int((choices[:,:,:,0]==1).sum())} de 192 encuentros con el recolector y la dejó apagada en {int((choices[:,:,:,1]==0).sum())} de 192 con flechas rotadas. Al cobrar las 16 partidas que costó decidir, el área quedó a {sign(eff['conservar_arena']['mean'])} puntos de activarla desde el nacimiento en el entorno familiar y a {sign(eff['conservar_flechas']['mean'])} puntos de empezar apagado en flechas. El objetivo conjunto quedó {'cumplido' if data['passed'] else 'pendiente'}.",
           "","Los 96 donantes proceden de las 16 genealogías de 8.2 y sus ramas se eligieron en 8.3. Se usaron semillas y mundos nuevos. Cada donante contribuye con dos mundos por escenario. La unidad estadística es la genealogía. Los entrenamientos se emparejan por genoma, paquete, nacimiento, mapa, asiento y azar de las acciones.","",
           "![Curvas de activación contabilizando el soporte](artifacts/activacion.png)","",
           "## Rendimiento con presupuesto completo","",*contrasts(eff,0,4),"",
           "La conservación exige un límite inferior mayor que −5 y ambos paneles por encima de −5. La mejora exige al menos 5 puntos de media, límite inferior positivo y media positiva en ambos paneles. Se corrigen conjuntamente los cuatro intervalos. Cada área puntúa de 0 a 100 y resume toda la curva, incluidas las partidas gastadas en soporte. En la arena el límite inferior fue −5,08, muy cerca del margen registrado de −5. En flechas rotadas el intervalo completo situó la pérdida por encima de 5 puntos en magnitud.",
           "", "| Condición | Arena al llegar | Arena tras 16 | Área arena | Arena a 96 | Flechas al llegar | Flechas tras 16 | Área flechas | Flechas a 96 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("encendida","apagada","media","soporte"):
        j=ARMS.index(a)
        vals=[means[t,j,k] for t in (0,1) for k in (0,1,2,4)]
        lines.append("| "+NAMES[a]+" | "+" | ".join(n(v) for v in vals)+" |")
    lines+=["","La primera política utilizada por el selector es la encendida. En los primeros 16 encuentros alterna esta política y la apagada, con ocho partidas cada una. La figura y el área computan la mezcla durante ese tramo. La columna «tras 16» mide la política que queda instalada justo después de decidir. Los pesos que el hijo aprende a partir de ese punto pueden seguir cambiando.",
            "", "## Calidad de la decisión con el mismo soporte","",
            "| Inicialización tras las 16 partidas | Área posterior en arena | Área posterior en flechas rotadas | Área posterior con alternante | Área posterior en flechas directas |",
            "|---|---:|---:|---:|---:|"]
    for a in ("soporte","fija0","fija05","fija1","intercambio"):
        lines.append("| "+NAMES[a]+" | "+" | ".join(n(v) for v in means[:,ARMS.index(a),3])+" |")
    lines+=["", "| Escenario | Peso 0 | Peso 0,5 | Peso 1 | Área total con soporte | Área total con mitad fija desde el inicio |",
            "|---|---:|---:|---:|---:|---:|"]
    for i,t in enumerate(TASK_NAMES):
        counts=[int((choices[:,:,:,i]==a).sum()) for a in (0,.5,1)]
        lines.append(f"| {t} | {counts[0]} | {counts[1]} | {counts[2]} | {n(means[i,gate,2])} | {n(means[i,ARMS.index('media'),2])} |")
    lines+=["", "En estas tareas la regla sólo utilizó los extremos. Con igual coste de soporte, la decisión reprodujo exactamente el control encendido en arena y el control apagado en flechas rotadas. Intercambiar esas decisiones perjudicó a ambos. Las flechas directas y rotadas tienen la misma interfaz y produjeron elecciones opuestas. Los umbrales son fijos y el controlador sólo observa los retornos de dos políticas. Esta prueba mide la utilidad de ese procedimiento en cuatro escenarios públicos.",
            "","## Por qué difieren el adulto y el recién nacido","",*contrasts(eff,4,7),"",
            "| Cuerpo en flechas rotadas | Al llegar | Área total | A las 96 partidas |","|---|---:|---:|---:|"]
    for a in ("encendida","soma","adulto","sin_reservorio","sin_basal"):
        j=ARMS.index(a)
        lines.append("| "+NAMES[a]+" | "+" | ".join(n(v) for v in means[1,j,[0,2,4]])+" |")
    lines+=["", f"Todas las rutas del adulto igualado, incluidas las archivadas, producen los mismos logits iniciales que la rama del joven. Sus acciones de examen al nacer coincidieron exactamente. Tras practicar, el adulto igualado obtuvo {sign(eff['adulto_joven']['mean'])} puntos de área sobre el joven. Los controles que vaciaron el reservorio episódico o pusieron a cero el retorno basal por separado dejaron fuera de sus intervalos una mejora positiva de 2 puntos por conservar ese componente. El reservorio vacío puede volver a llenarse durante la práctica. La intervención mide el aporte de los recuerdos que llegaron del donante. El contraste adulto–joven todavía combina anatomía, enrutamiento, estado del controlador y etapa de desarrollo.",
            "", "## Cuánta evidencia bastaba para tomar la misma decisión","",
            "Diagnóstico posterior a los resultados principales. Se releen uno, dos, tres o cuatro mapas de soporte con la regla proporcional equivalente. Cuatro encuentros alcanzan para probar los dos extremos en ambos asientos de un mapa. Para evaluar la elección temprana se usa la curva de la política elegida en el otro mundo del mismo donante, con 80 partidas de práctica. En flechas rotadas, el otro mundo cambia además el sentido de giro.",
            "", "| Escenario | Misma decisión con 4 encuentros | Con 8 | Con 12 | Diferencia de área posterior en el otro mundo, 4 frente a 16 (IC nominal) |",
            "|---|---:|---:|---:|---:|"]
    for i,t in enumerate(TASK_NAMES):
        table=extra["table"][i]
        v=table[0]["delta"]
        lines.append(f"| {t} | {table[0]['agree']}/192 | {table[1]['agree']}/192 | {table[2]['agree']}/192 | {sign(v['mean'])} {ci(v)} |")
    lines+=["", "El acuerdo de prefijos comparte observaciones con la decisión completa. La puntuación del otro mundo usa mapas diferentes y conserva 80 partidas de práctica. Queda por medir qué ocurre al gastar de verdad el presupuesto liberado en practicar.",
            "", "## Decisión","",
            "Probaría en 8.3-R2 un soporte de cuatro encuentros frente al de dieciséis, con 96 encuentros totales en ambos. El nuevo brazo tendría 92 partidas de práctica. Incluiría situaciones de compatibilidad intermedia para comprobar si atenuar parcialmente puede ser útil. Para explicar la recuperación del adulto aislaría después el calendario de actualizaciones estructurales y las rutas disponibles, usando cuerpos con idéntica política de partida.",
            "", "## Reproducción y coste","",
            f"La campaña física simuló {k(cost['contexts'])} encuentros donante–mundo–escenario y {k(cost['physical'])} vidas para representar {k(cost['logical'])} trayectorias de política, compartiendo los controles determinísticamente equivalentes. Se cobraron {k(cost['support'])} partidas de soporte, {k(cost['practice'])} partidas de aprendizaje, {k(cost['exam_episodes'])} episodios individuales de examen y {k(cost['scouts'])} observaciones auxiliares de ocho pasos en arena. En flechas cada episodio de examen se puntúa frente a cinco niveles de rival.",
            "", f"En el entorno Mamba del proyecto se usaron 16 procesos en CPU. La simulación tardó {n(load_json(OUT/'tiempo.json')['wall_s'],1)} segundos de pared. Los tramos con recibo acumularon {n(cost['cpu_s']/60,1)} minutos de CPU y el pico registrado por proceso fue {n(cost['peak_mib'],0)} MiB. La auditoría verificó los retornos paso a paso del soporte, las decisiones, los marcadores, el área y la separación de {k(sum(audit['seeds'].values()))} semillas dentro de esta revisión. Reejecutó cuatro ensayos completos y su soporte desde el origen. La suite contiene seis pruebas, incluida la reanudación de un checkpoint huérfano.",
            "", "[Protocolo registrado](PROTOCOLO.md) · [Resultados por genealogía](artifacts/resultados.json) · [Prefijos exploratorios](artifacts/prefijos_exploratorios.json) · [Auditoría](artifacts/auditoria.json) · [Instrucciones](README.md)", ""]
    atomic_text(HERE/"RESULTS.md","\n".join(lines))
    commit(OUT/"cierre.json",dict(previous=sha(PREV/"artifacts/cierre.json"),files=manifest()))


def manifest():
    files=[p for p in HERE.iterdir() if p.is_file() and p.suffix in (".md",".py",".sh")]
    files.extend(p for p in OUT.rglob("*") if p.is_file() and p.suffix in (".json",".gz",".png") and p.name!="cierre.json")
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(files)}


def verify():
    from report83 import verify as previous
    previous()
    r=load_json(OUT/"cierre.json")
    if r["previous"]!=sha(PREV/"artifacts/cierre.json") or r["files"]!=manifest():
        raise ValueError("la revisión difiere de su cierre")
    print("Cierre 8.3-R1 ·",len(r["files"]),"archivos verificados",flush=True)
