"""Informe público y figuras reproducibles de la evaluación de poblaciones."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analisis81 import analysis
from base72 import atomic_text, digest, load_json, sha
from diseno81 import ARMS, BANKS, GENERATIONS, HERE, OUT, commit
from evolucion81 import generation_file

NAMES={"curva":"Curva de aprendizaje","terminal":"Victoria final","deriva":"Deriva",
       "solo_tasa":"Sólo tasa","aleatoria":"Búsqueda aleatoria"}
PALETTE={"curva":"#006b70","terminal":"#ba5425","deriva":"#657581","solo_tasa":"#75519a","aleatoria":"#a8821a"}
BANK_NAMES={"flechas":"Flechas","morpho":"MorphoArena","ambos":"Ambos bancos"}


def f(v,d=2):
    return f"{v:.{d}f}".replace(".",",")


def ci(summary):
    return "["+f(summary["ci"][0])+" a "+f(summary["ci"][1])+"]"


def seq(values,places=2):
    return " · ".join(f(v,places) for v in values)


def get(a,arm,g,role,bank,metric):
    return [r[arm][g][role][bank][metric] for r in a["runs"]]


def charts(a):
    fig,axes=plt.subplots(1,2,figsize=(12.6,5.35),gridspec_kw={"width_ratios":[1.05,1.]})
    ax=axes[0]
    for arm in ARMS:
        start=np.mean(get(a,arm,0,"poblacion","ambos","auc"))
        end=np.mean(get(a,arm,3,"poblacion","ambos","auc"))
        ax.plot([0,1],[start,end],color=PALETTE[arm],linewidth=2,marker="o",ms=5,label=NAMES[arm])
    ax.set_xticks([0,1],["G0","G3"])
    ax.set_xlim(-.13,1.14)
    ax.set_ylabel("Área de aprendizaje media sobre 100")
    ax.set_title("Población completa en mundos nuevos",fontsize=12,pad=12)
    ax.legend(loc="upper left",fontsize=8,frameon=False)
    ax.grid(axis="y",alpha=.25)
    ax=axes[1]
    for j,arm in enumerate(ARMS[1:]):
        s=a["contrasts"]["ambos"][arm]
        offsets=np.linspace(-.15,.15,6)
        ax.scatter(s["runs"],j+offsets,color="#56828a",s=21,zorder=3)
        ax.plot(s["ci"],[j,j],color="#162f38",linewidth=2,zorder=2)
        ax.scatter([s["mean"]],[j],marker="D",s=48,color="#142e37",zorder=4)
    ax.axvline(0,color="#666",ls="--",lw=1)
    ax.set_yticks(range(4),[NAMES[a] for a in ARMS[1:]],fontsize=10)
    ax.set_ylim(3.5,-.5)
    ax.set_xlabel("Cambio con curva menos cambio con el control (puntos)")
    ax.set_title("Ventaja de seleccionar por curva",fontsize=12,pad=12)
    ax.grid(axis="x",alpha=.25)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Selección de descendientes durante cuatro generaciones",fontsize=16,fontweight="bold",y=.98)
    fig.text(.5,.033,"A la derecha, cada punto representa una corrida emparejada. Los rombos son medias y los segmentos son intervalos t exploratorios del 95 %.",
             ha="center",fontsize=9,color="#424f53")
    fig.subplots_adjust(left=.07,right=.98,top=.82,bottom=.22,wspace=.39)
    fig.savefig(OUT/"seleccion.png",dpi=155)
    plt.close(fig)
    cuts=(0,4,8,16,24,32,48,64,96)
    fig,axes=plt.subplots(1,2,figsize=(10.6,4.5),sharey=True)
    for ax,bank in zip(axes,BANKS,strict=True):
        root=np.array([r[bank]["curves"] for r in a["fixed"]])[:,:3,:].mean((0,1))
        ax.plot(cuts,root,ls="--",color="#60686f",lw=1.8,label="Fundador fijo")
        for arm in ("curva","terminal"):
            curves=np.array(get(a,arm,3,"poblacion",bank,"curves"))[:,:3,:].mean((0,1))
            ax.plot(cuts,curves,color=PALETTE[arm],lw=2,marker="o",ms=3.4,label=NAMES[arm]+" · G3")
        ax.set_title(BANK_NAMES[bank])
        ax.set_xlabel("Partidas practicadas en el bloque")
        ax.set_xticks((0,8,24,48,64,96))
        ax.set_ylim(-3,103)
        ax.grid(axis="y",alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Puntuación exterior sobre 100")
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,.02))
    fig.suptitle("Aprendizaje en la primera visita a cada habilidad",fontsize=15,fontweight="bold",y=.98)
    fig.subplots_adjust(left=.08,right=.98,top=.81,bottom=.24,wspace=.12)
    fig.savefig(OUT/"curvas.png",dpi=150)
    plt.close(fig)


def report():
    audited=load_json(OUT/"auditoria.json")
    if not audited["verified"] or audited["external"]!=sha(OUT/"exterior_sellado.json"):
        raise ValueError("se requiere la auditoría del panel exterior")
    a=analysis()
    commit(OUT/"resultados.json",a)
    charts(a)
    write_results(a,audited)
    close()


def verify():
    from exterior81 import verify_frozen
    from report80 import verify_closure
    verify_closure()
    verify_frozen()
    close(check=True)


def write_results(a,audit):
    cal=load_json(OUT/"calibracion.json")
    principal=a["contrasts"]["ambos"]["terminal"]
    change=a["changes"]["ambos"]["curva"]
    def mean(values):
        return float(np.mean(list(values)))
    def m(arm,g,metric,role="poblacion",bank="ambos"):
        return mean(get(a,arm,g,role,bank,metric))
    def named(bank,variant):
        return [cal["rows"][f"{r}/{bank}/{variant}"]["entries"] for r in range(6)]
    rows=[
        "# 8.1 · Selección por aprendizaje frente a victoria final", "",
        "**La selección por curva no alcanzó la mejora prevista en descendientes nuevos.** Las cinco condiciones partieron de la misma población, con un área de "+f(m("curva",0,"auc"))+
        "/100 en el examen exterior. En G3, seleccionar por curva dio "+f(m("curva",3,"auc"))+" y seleccionar por victoria final dio "+f(m("terminal",3,"auc"))+
        ". La diferencia emparejada de las mejoras fue **"+f(principal["mean"])+" puntos**, con intervalo exploratorio del 95 % "+ci(principal)+
        ". Ambos paneles favorecieron en promedio al criterio terminal. El intervalo admite una pequeña ventaja en cualquiera de las dos direcciones.", "",
        "## Qué se comparó", "",
        "Seis corridas independientes emparejaron cinco métodos durante cuatro generaciones observadas, G0 a G3. Cada candidato nació en flechas y en MorphoArena con pesos y memoria reiniciados. Practicó 480 partidas por vida. Los rivales permanecieron fijos. Los padres se eligieron después de dos vidas por candidato. A cada generación le correspondieron mapas nuevos. Las poblaciones G0 y G3 completas se examinaron después de sellar todas las genealogías, con dos vidas por banco que empezaban en órdenes opuestos. Estos mundos exteriores se mantuvieron comunes entre generaciones dentro de cada corrida. [Protocolo previo](PROTOCOLO.md) · [Registro de evolución](artifacts/registro_evolucion.json) · [Cierre de los linajes](artifacts/linajes_sellados.json)", "",
        "El área mide la puntuación durante la práctica, integrada sobre 96 partidas en cada bloque. En flechas usamos cinco precisiones del rival y en MorphoArena se puntúan las victorias con 100, los empates con 50 y las derrotas con 0. El criterio terminal usa el último cuerpo congelado y evalúa las tres habilidades. Los métodos dirigidos comparten las reglas de retención, presupuesto y desempate. La deriva elige los dos padres por sorteo.", "",
        "| Regla de selección | Área G3 | Cambio G3−G0 | Puntuación terminal G3 | Retención G3 | Área del representante G3 |",
        "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        rows.append("| "+NAMES[arm]+" | "+" | ".join(f(v) for v in (m(arm,3,"auc"),a["changes"]["ambos"][arm]["mean"],
                         m(arm,3,"terminal"),m(arm,3,"retention"),m(arm,3,"auc","campeon")))+" |")
    rows+=["","La primera columna numérica incluye los ocho genomas por población con igual peso. La última describe al candidato que ocupó el primer puesto en la selección. En deriva identifica al primero del sorteo. Los cambios de los campeones pueden diferir de los cambios en la población que produce la siguiente generación.", "",
           "![Poblaciones y contrastes emparejados](artifacts/seleccion.png)", "",
           "| Curva frente a cada control, en cambio de área | Flechas | MorphoArena | Ambos bancos | IC exploratorio del 95 % | Panel 1 · panel 2 |",
           "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS[1:]:
        s=a["contrasts"]["ambos"][arm]
        rows.append("| "+NAMES[arm]+" | "+" | ".join(f(a["contrasts"][b][arm]["mean"]) for b in BANKS)+
                    " | "+f(s["mean"])+" | "+ci(s)+" | "+seq(s["panels"])+" |")
    rows+=["","En el contraste principal, los seis efectos individuales fueron "+seq(principal["runs"])+" puntos. Seleccionar por curva aventajó al criterio terminal en "+
           str(principal["positives"])+" de seis corridas. El protocolo fijó una ventaja práctica de dos puntos, concordancia entre paneles y un límite inferior positivo. Las diferencias observadas no satisfacen esos criterios. La comparación entre poblaciones usa seis réplicas, aunque cada una haya jugado muchas partidas. Los intervalos t emparejados expresan la incertidumbre con ese número de genealogías.", "",
           "## Qué aprendieron los hijos", "",
           "| Prueba exterior | Fundador fijo | Población por curva G0 | Población por curva G3 | Gemelo natal congelado |",
           "|---|---:|---:|---:|---:|"]
    for bank in BANKS:
        for label, metric in (("Área de aprendizaje","auc"),("Retención final de las dos habilidades anteriores","retention")):
            vals=[mean([q[bank][metric] for q in a["fixed"]]),m("curva",0,metric,bank=bank),m("curva",3,metric,bank=bank),
                  m("curva",3,metric,"congelado",bank)]
            rows.append("| "+BANK_NAMES[bank]+" · "+label+" | "+" | ".join(f(v) for v in vals)+" |")
    rows+=["","En las tres primeras visitas, el tiempo medio restringido hasta confirmar 60 puntos fue "+
           f(m("curva",0,"restricted_time"))+" partidas en G0 y "+f(m("curva",3,"restricted_time"))+" en G3 bajo selección por curva. Las fracciones que alcanzaron el umbral fueron "+
           f(100*m("curva",0,"reached"),1)+" % y "+f(100*m("curva",3,"reached"),1)+
           " %. Los casos censurados aportan 96 partidas. En G3, los dos asientos dieron "+
           seq(np.mean(get(a,"curva",3,"poblacion","ambos","seats"),axis=0))+
           " puntos de área. La curva del cuerpo que practica se separa del gemelo congelado. La comparación entre generaciones mide si la reproducción añade una ventaja a ese aprendizaje individual.", "",
           "![Curvas exteriores de las primeras visitas](artifacts/curvas.png)", "",
           "## Qué papel desempeñó el margen", ""]
    original=named("flechas","original")
    partial=named("flechas","parcial")
    n1=sum(r[0]["events"].get("sensible_rango",0) for r in original)
    legal0=sum(r[0]["events"].get("legal",0) for r in original)
    legal1=sum(r[0]["events"].get("legal",0) for r in partial)
    rows+=["El fundador encontró "+str(n1)+" decisiones sensibles al margen entre "+str(legal0)+" oportunidades legales en las flechas originales. Al reducir parcialmente la visibilidad de la consigna en los retornos aparecieron "+
           str(sum(cal["sensitive"]))+" entre "+str(legal1)+" oportunidades. Sus frecuencias por mundo fueron "+seq(cal["sensitive"],0)+
           ". El fundador superó al congelado en "+f(cal["gain"])+" puntos de área en esta calibración. El banco superó el criterio registrado antes de comparar métodos. El precio observado fue una tarea de retorno más difícil. Los mínimos de retención resultantes fueron "+
           f(cal["floors"]["flechas"],0)+" puntos en flechas y "+f(cal["floors"]["morpho"],0)+
           " en MorphoArena. El umbral de flechas es permisivo y limita cuánto se puede concluir sobre la protección frente al olvido. [Calibración y resultados por mundo](artifacts/calibracion.json)", "",
           "En G3, los genes de los seis campeones de curva expresaron tasas de "+seq(r["curva"][3]["selection"]["rate_champion"] for r in a["runs"])+
           " y márgenes de "+seq(r["curva"][3]["selection"]["margin_champion"] for r in a["runs"])+
           ". Se repitió su nacimiento devolviendo solamente el margen a 1, con idéntica tasa, mapas y sorteos. Conservar el margen heredado cambió el área en "+
           "**"+f(a["ablation"]["ambos"]["mean"])+" puntos**, IC "+ci(a["ablation"]["ambos"])+
           ". En flechas el efecto fue "+f(a["ablation"]["flechas"]["mean"])+" y en MorphoArena "+f(a["ablation"]["morpho"]["mean"])+
           ". La comparación de la población contra el ajuste de tasa y esta intervención en el mismo campeón dejan pendiente una ventaja adaptativa atribuible a la regla de acceso.", "",
           "## Por qué revisaría la selección antes de la coevolución", ""]
    # Medidas de acceso efectivas de los descendientes y evolución de la muestra longitudinal.
    pos=rows.index("## Por qué revisaría la selección antes de la coevolución")
    detail=["| Acceso en G3, media por vida de la población seleccionada por curva | Ocasiones legales | Decisión distinta al margen fundador sobre el mismo menú | Reactivaciones ejecutadas |",
            "|---|---:|---:|---:|"]
    for bank in BANKS:
        observed=get(a,"curva",3,"poblacion",bank,"events")
        detail.append("| "+BANK_NAMES[bank]+" | "+" | ".join(f(mean(x.get(k,0) for x in observed)) for k in ("legal","sensible_neutral","reactivar"))+" |")
    detail.extend(["","Para la muestra de dos posiciones sorteadas por generación, las áreas exteriores bajo selección por curva fueron "+
                   seq(m("curva",g,"auc","muestra") for g in range(GENERATIONS))+
                   " en G0–G3. La muestra intermedia describe el recorrido con mayor ruido que el censo completo de los dos extremos.",""])
    rows[pos:pos]=detail
    ds=[r["curva"][3]["rank_diagnostic"] for r in a["runs"]]
    rows+=["En un diagnóstico posterior al cierre comparamos, dentro de cada población G3, la ordenación de sus ocho genomas por área durante la selección y durante el examen exterior. Las seis correlaciones de Spearman fueron "+
           seq(d["selection_vs_exterior"] for d in ds)+", con media "+f(mean(d["selection_vs_exterior"] for d in ds))+
           ". Los campeones que eligió la curva quedaron por debajo de su propia población en "+str(sum(d["selected_minus_population"]<0 for d in ds))+
           " de seis corridas. Al comparar los dos órdenes exteriores entre sí, la correlación media fue "+f(mean(d["exterior_A_vs_B"] for d in ds))+
           ". Cada comparación exterior cambia también los mapas y las semillas. Estos datos identifican baja reproducibilidad del orden de los candidatos y dejan abierta la contribución individual de cada fuente de variación.", "",
           "En **8.1-R1** probaría primero la fiabilidad del ranking. Daría a cada genoma ambos órdenes en cada banco y repetiría la clasificación en mapas nuevos. Compararía cuánta concordancia se gana por partida adicional frente al protocolo de dos vidas, manteniendo el mismo presupuesto entre métodos. Si el ranking se vuelve reproducible, repetiría la competición de selección con un nuevo conjunto exterior. Introducir adversarios que también evolucionan añade otra fuente de variación a una señal que en 8.1 ya era débil.", "",
           "## Coste y verificación", "",
           "| Etapa | Vidas ejecutadas | Vidas con aprendizaje | Partidas de práctica o exposición | Partidas de examen | Horas de CPU en bloques |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,label in (("calibracion","Calibración"),("seleccion","Selección"),("exterior","Examen exterior")):
        cnt=audit["counts"][k]
        rows.append("| "+label+" | "+" | ".join(str(cnt[p]) for p in ("lives","plastic","practice","matches"))+" | "+f(cnt["cpu"]/3600,3)+" |")
    nstates=sum(v["checkpoints"] for v in audit["counts"].values())
    charged=(2*8+2*3)*2*2*2*6
    rows+=["",f"Cada método gastó 384 vidas de selección. El diseño exterior imputa {charged} vidas por método al contar los roles previstos, incluidos los gemelos congelados y las coincidencias del campeón con una posición sorteada. Se añaden 48 vidas de controles del fundador y 24 de intervención del margen. En total son {5*charged+72} asignaciones exteriores. La reutilización exacta de vector genético, estado de actualización y mundo redujo el cómputo a "+
           str(audit["counts"]["exterior"]["lives"])+" vidas. En las "+str(a["unique_frozen_lives"])+" vidas exteriores congeladas se comprobó la igualdad de trayectoria y marcador con el control congelado del fundador. El código guarda por separado los ocho pasos auxiliares de cada encuentro de arena y las cuatro puntuaciones adicionales obtenidas de los mismos movimientos en flechas.", "",
           "Los 12 trabajadores de CPU tardaron "+f(load_json(OUT/"coste_seleccion.json")["wall_s"]/60,2)+" minutos en la selección y "+
           f(load_json(OUT/"coste_exterior.json")["wall_s"]/60,2)+" minutos en el examen exterior. El máximo medido de RAM residente por trabajador fue "+
           f(max(v["rss_max"] for v in audit["counts"].values()),1)+" MiB. La simulación empleó el backend de CPU vectorizado y el entorno Mamba de TT1. El tiempo de auditoría y elaboración del informe queda fuera de esos dos tiempos.", "",
           "Se verificaron las cadenas de "+str(sum(v["groups"] for v in audit["counts"].values()))+" grupos y "+str(nstates)+
           " estados de individuos al cierre de un bloque. La auditoría reconstruyó las puntuaciones desde los aciertos o los márgenes de cada partida, los padres elegidos desde sus criterios y la ascendencia desde los genomas. Restaurar los ocho hijos de un bloque de selección de G3 reprodujo por completo el bloque siguiente en cada banco. La evaluación usó familias públicas. La hipótesis sobre adaptación a la reserva M8 sigue pendiente para 8.4. [Datos por corrida, banco y generación](artifacts/resultados.json) · [Auditoría](artifacts/auditoria.json) · [Reproducción](README.md)",""]
    atomic_text(HERE/"RESULTS.md","\n".join(rows))


def close(check=False):
    products=[HERE/name for name in ("README.md","PROTOCOLO.md","RESULTS.md","run.sh","campaña81.py",
              "diseno81.py","vida81.py","calibrar81.py","evolucion81.py","exterior81.py","analisis81.py",
              "auditar81.py","informe81.py","test81.py")]
    files=sorted(p for p in OUT.rglob("*") if p.is_file() and p.name!="cierre.json" and p.suffix in (".json",".gz",".png"))
    proof=OUT/"cierre.json"
    record=dict(files={str(p.relative_to(HERE)):sha(p) for p in products+files})
    if check and not proof.exists():
        raise ValueError("falta el cierre de 8.1")
    commit(proof,record)
    print(f"Cierre de 8.1 · {len(record['files'])} archivos verificados",flush=True)
