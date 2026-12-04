"""Reproducible Spanish report, figure, and closure of the two separately registered studies."""
import numpy as np
from design_r1 import ROOT,OUT,CUTS,GAMES,LEAGUE_ARMS,load_json,atomic_text,seal,verify
from analysis_r1 import analyze
from diagnostic_r1 import run as diagnostic
from audit_r1 import audit_all

PP=("principal","replica")
DP=("diagnostico_1","diagnostico_2")
NAMES={"reusar":"Reusar y entrenar","r13":"R13 original","gradual":"Crecer gradualmente","aprendido":"Disparador aprendido",
       "brusca":"Residual en cero","copia":"Copiar la rama","solo_ruta":"Sólo ruta","reconectar":"Reconectar la copia",
       "uniforme":"Inicio uniforme en B"}
WORLD={"morpho":"MorphoArena","consigna":"Consigna"}
def fmt(x,n=2,plus=False):
    return (f"{x:+.{n}f}" if plus else f"{x:.{n}f}").replace("-", "−").replace(".",",")
def ci(v):
    return f"{fmt(v[0],plus=True)} [{fmt(v[1],plus=True)}, {fmt(v[2],plus=True)}]"
def pair(values,n=2):
    return " / ".join(fmt(x,n) for x in values)
def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]+["---:"]*(len(headers)-1))+"|",
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])
def grouped(x):
    return f"{x:,}".replace(","," ")

def figure(r,d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(2,2,figsize=(12,8.4),layout="constrained")
    colors={"r13":"#A64229","gradual":"#7058A3","aprendido":"#16705C","reusar":"#3A556E",
            "copia":"#9E4A48","uniforme":"#136C8A"}
    for i,g in enumerate(GAMES):
        ax=axes[0,i]
        for a in ("r13","gradual","aprendido"):
            for p,style in zip(PP,("-","--"),strict=True):
                v=np.asarray(r["panels"][p][g]["ligas"]["arms"][a]["dif"])[:,3,:]
                ax.plot(CUTS,v[:,0],color=colors[a],ls=style,marker="o",ms=3,lw=1.6)
                if p==PP[0] and a=="aprendido":
                    ax.fill_between(CUTS,v[:,1],v[:,2],color=colors[a],alpha=.12)
        ax.axhline(0,color="#5c6268",lw=.9)
        ax.set_title(WORLD[g]+" · liga autónoma",loc="left",weight="bold")
        ax.set_ylabel("Balance A/B menos reuso (puntos)")
    for i,cap in enumerate((1,2)):
        ax=axes[1,i]
        for k,p in enumerate(DP):
            for j,col in enumerate(("#16705C","#136C8A")):
                v=np.array(d["panels"][p][str(cap)]["arms"]["uniforme"]["curve"])[:,j,:]
                ax.plot(CUTS,v[:,0],color=col,ls=("-","--")[k],marker=("o","s")[j],ms=3)
                if k==0:
                    ax.fill_between(CUTS,v[:,1],v[:,2],alpha=.12,color=col)
        ax.axhline(25,color="#666",lw=1,ls=":")
        ax.set_ylim(0,101)
        ax.set_ylabel("Aciertos (%)")
        txt="1 plaza · se desaloja A" if cap==1 else "2 plazas · A conserva su ruta"
        ax.set_title(txt,loc="left",weight="bold")
    for ax in axes.flat:
        ax.set_xticks(CUTS); ax.set_xlabel("Partidas de práctica desde la intervención")
        ax.grid(axis="y",alpha=.18); ax.spines[["right","top"]].set_visible(False)
    axes[0,0].legend(handles=[Line2D([0],[0],color=colors[a],label=l) for a,l in
                             (("r13","R13"),("gradual","Gradual"),("aprendido","Aprendido"))],frameon=False,fontsize=8)
    axes[1,0].legend(handles=[Line2D([0],[0],color=c,label=l) for c,l in
                             (("#16705C","A · seguir"),("#136C8A","B · invertir"))],frameon=False,fontsize=8)
    fig.suptitle("Decisiones en liga y aprendizaje de una consigna nueva",fontsize=16,weight="bold")
    fig.savefig(OUT/"curvas.png",dpi=160)
    plt.close(fig)

def write_results(r,d,aud):
    panels=r["panels"]
    ctl=load_json(OUT/"controlador.json")
    def arm(p,g,a,kind="ligas"):
        return panels[p][g][kind]["arms"][a]
    parts=["# Phase 7.2-R1 · Cuándo compensa crecer en una liga 1v1",
           "**El disparador aprendido evitó gran parte del coste del R13 original. La mejora más grande apareció cuando una rama pudo explorar la tarea nueva conservando una ruta física para la habilidad previa.** Son dos hallazgos con pruebas distintas. El primero se midió en ligas que aprendían autónomamente. El segundo se replicó al asignar la construcción desde checkpoints iguales en dos paneles adicionales.",
           "## Qué consiguió el controlador en ligas nuevas",
           "Cada cifra compara los mismos nacimientos, mapas, asientos y presupuestos. Cada panel aporta 48 ligas independientes por mundo, con dos jugadores por liga. Durante 64 partidas se consultó cuatro veces la oportunidad de cambiar de rama. El rival se actualizó cada ocho partidas. En MorphoArena A y B son puntos frente a dos tipos de rival. En consigna son los porcentajes de acierto al seguir e invertir una flecha. El balance da el mismo peso a A y B. [Protocolo previo](PROTOCOL.md)"]
    rows=[]
    for g in GAMES:
        for a in LEAGUE_ARMS:
            def means(col):
                return pair([arm(p,g,a)["curve"][-1][col][0] for p in PP])
            rows.append([WORLD[g],NAMES[a],means(0),means(1),means(3),means(2)])
    parts+=[table(["Mundo","Política","A a 64 P / R","B a 64 P / R","Balance P / R","Puntos oficiales P / R"],rows),
            "P y R corresponden al panel principal y a la réplica. En la consigna, ganar una partida depende de los aciertos a lo largo de 40 decisiones y de lo que haga el rival. Por eso los puntos oficiales pueden diferir del porcentaje de aciertos."]
    rows=[]
    for g in GAMES:
        for b in ("reusar","r13","gradual"):
            vv=[(arm(p,g,"aprendido")["dif"] if b=="reusar" else panels[p][g]["ligas"]["contrasts"]["aprendido-"+b])[-1][3] for p in PP]
            rows.append([WORLD[g],NAMES[b],ci(vv[0]),ci(vv[1])])
    parts+=[table(["Mundo","Aprendido menos referencia en balance","Principal [IC95 %]","Réplica [IC95 %]"],rows),
            "El despliegue cumplió el margen de conservación de A en ambos mundos y el margen de −3 para balance en MorphoArena. En consigna, la ventaja sobre reusar quedó por debajo de los tres puntos registrados en ambos paneles. El reuso con pesos entrenables sigue siendo la referencia para la liga. [Criterios por mundo e intervalos por liga](artifacts/resultados.json)",
            "## Qué aprendió a decidir",
            f"El disparador ajustó dos ventajas futuras con {ctl['training_members']} jugadores y eligió la configuración con otros {ctl['selection_members']}. La regresión ridge quedó congelada con umbral de {fmt(ctl['threshold'],1)} puntos. Sólo recibió información disponible al terminar la partida anterior. Las etiquetas de desarrollo usaron los resultados de gemelos emparejados a 16, 32 y 64 partidas. [Controlador, variables y doce configuraciones evaluadas](artifacts/controlador.json)"]
    rows=[]
    for g in GAMES:
        for p in PP:
            aa=arm(p,g,"aprendido")
            ch=aa["choices"]; preds=panels[p][g]["gemelos"]["predictions"]
            rows.append([WORLD[g],p,ch.get("reusar",0),ch.get("r13",0),ch.get("gradual",0),aa["grow"],
                         pair(preds["correlations"]),ci(preds["chosen_gain"])])
    parts+=[table(["Mundo","Panel","Reusar","Consultar/seguir R13¹","Gradual","Construcciones físicas","ρ pronosticada R13 / gradual²","Ventaja aislada elegida [IC95 %]²"],rows),
           "¹ Todos los brazos tuvieron acceso al mismo cálculo de propuesta. La columna cuenta las veces que el controlador decidió ejecutarla. R13 puede reutilizar o reactivar una rama. ² Las correlaciones de rango y la ventaja corresponden a los gemelos independientes de una sola intervención. En consigna la elección previa en esos gemelos fue reusar en los 192 casos. El valor estimado para crecimiento gradual tuvo poca capacidad para ordenar las oportunidades. Buena parte del desempeño autónomo procede de abstenerse de intervenir.",
           "## Qué cuesta una sola construcción y cuándo se recupera",
           "Cada miembro originó siete alternativas desde un mismo estado y la misma actualización. Los gemelos entrenaron frente al mismo rival congelado. Las filas dan el efecto sobre el balance frente a entrenar la rama existente. Cada celda muestra principal / réplica en puntos."]
    rows=[]
    for g in GAMES:
        for a in ("r13","brusca","copia","gradual","solo_ruta","reconectar"):
            rows.append([WORLD[g],NAMES[a],*[pair([arm(p,g,a,"gemelos")["dif"][i][3][0] for p in PP]) for i in range(5)]])
    parts+=[table(["Mundo","Intervención","0","4","16","32","64"],rows),
           "Abrir el residual en cero hizo caer el balance de MorphoArena en unos 25–26 puntos inmediatamente. Copiar los coeficientes conservó con exactitud las probabilidades de acción en el lugar de inserción. La mejora de la inicialización ya era visible desde el primer examen. Ni el crecimiento gradual ni la decisión R13 recuperaron el coste acumulado frente a reusar antes del corte 64 en ninguno de los cuatro paneles de mundo. La copia inmediata cruzó el área media en 32 únicamente en la réplica de MorphoArena y su intervalo incluyó cero. El horizonte posterior a 64 sigue abierto."]
    rows=[]
    for g in GAMES:
        for p in PP:
            s=panels[p][g]["gemelos"];v=s["arms"]["gradual"];rest=s["arms"]["reconectar"]
            rows.append([WORLD[g],p,s["subgroups"]["hay_plaza"]["members"],v["displaced"],v["park"],v["prune"],
                         v["cold_lost"],v["cut_routes"],rest["reconnected"]])
    parts+=[table(["Mundo","Panel","Plaza libre","Desalojo","Al archivo","Poda","Copia fría perdida","Rutas que perdieron acceso","Rutas restauradas en control"],rows),
            "Cada fila resume 96 oportunidades de crecimiento asignado. El control que reconectó las etiquetas de la víctima redujo las rutas perdidas, aunque reprodujo las mismas puntuaciones medias que gradual en estos exámenes. Las pocas plazas libres limitan la comparación entre estados ocupados y vacíos. Por eso el diagnóstico posterior manipuló explícitamente la disponibilidad de la plaza y los pesos de la rama. [Registros de gemelos por panel](artifacts/gemelos/principal) · [Contrastes completos por estado y horizonte](artifacts/resultados.json)",
            "## Aprendizaje y retención de A",
            "Un examen independiente clasificó a los miembros que ya dominaban A. Las columnas de cambio miden A al final menos A inmediatamente después de la educación. Cada liga cuenta una vez en el subgrupo si aportó al menos un jugador con dominio."]
    rows=[]
    for g in GAMES:
        for p in PP:
            s=panels[p][g]["ligas"]; anc=s["anchor"]; a=s["arms"]["aprendido"]
            rows.append([WORLD[g],p,fmt(anc["birth"][0]),fmt(anc["educated"][0]),f"{anc['qualified']} / 96",
                         ci(a["retention"]),ci(a["mastered_retention"])])
    parts+=[table(["Mundo","Panel","A al nacer","A tras educación","Dominaban A","Cambio A, todos","Cambio A, con dominio"],rows),
            "En MorphoArena sólo una minoría dominaba A al cambiar. La amplitud del intervalo del primer subgrupo es importante para interpretar su retención. En consigna había una habilidad A bien adquirida y la exactitud en B del controlador quedó incluso por debajo del 25 % de elegir al azar. El control tabular entrenado con recompensa obtuvo 100 % al ver la consigna, 49,85 % al ocultarla y 0 % al invertirla. En cada encuentro de examen, las dos consignas aparecieron con la misma frecuencia. [Calibración](artifacts/calibracion.json)",
            "## Por qué importan la exploración inicial y la plaza disponible",
            "A partir del resultado principal se registró un diagnóstico con semillas nuevas. Cada panel aportó otras 64 ligas. Se formó una única rama entrenada en A y se compararon cuatro inicializaciones bajo el mismo rival, calendario y gradiente. El inicio uniforme compensa los pesos compartidos sólo en la rama que recibe la nueva consigna. Al crearla, cada dirección tiene probabilidad 25 %. La inicialización usa los pesos del propio organismo y la consigna que observó. [Registro independiente](DIAGNOSTICO.md)"]
    def d_arm(p,cap,a):
        return d["panels"][p][str(cap)]["arms"][a]
    rows=[]
    for cap in (1,2):
        for a in ("reusar","copia","brusca","uniforme"):
            def val(col):
                return pair([d_arm(p,cap,a)["curve"][-1][col][0] for p in DP])
            rows.append([cap,NAMES[a],pair([100*d_arm(p,cap,a)["initial_probability"][1] for p in DP]),val(0),val(1),val(2)])
    parts+=[table(["Plazas","Intervención","Prob. inicial de la acción B correcta, %","A a 64, %","B a 64, %","Balance a 64"],rows),
           "Con dos plazas, copiar la rama de A dejó la probabilidad inicial de ejecutar la acción correcta de B cerca de 2,5 %. Abrir sólo el residual en cero todavía conserva la preferencia adquirida en los pesos compartidos. La compensación llevó esa probabilidad a 25 % y mantuvo disponible la rama que resolvía A. Con una sola plaza, las dos consignas pasaron por la nueva rama y la habilidad previa sufrió una caída pronunciada."]
    rows=[]
    for label,comp,col in (("B uniforme menos copia","vs_copy",1),("B uniforme menos residual en cero","vs_zero",1),
                           ("Balance uniforme menos reusar","vs_reuse",2),("A uniforme menos reusar","vs_reuse",0)):
        rows.append([label,*[ci(d_arm(p,2,"uniforme")[comp][-1][col]) for p in DP]])
    parts+=[table(["Dos plazas a 64 partidas","Panel adicional 1 [IC95 %]","Panel adicional 2 [IC95 %]"],rows),
           "La intervención con dos plazas cumplió todos los criterios del diagnóstico en ambos paneles. En B pasó de aproximadamente 25 % al insertar a 39 % después de 16 partidas, 54 % después de 32 y 69–70 % después de 64. Así se distingue el beneficio inmediato de explorar del aprendizaje posterior por recompensa. Esta evidencia cubre una consigna observable, una plaza libre y un adversario común. La elección autónoma de esta nueva inicialización queda por probar en una liga con rivales que también aprendan. [Resultados e intervalos del diagnóstico](artifacts/diagnostico_resultado.json)",
           "![Curvas emparejadas del controlador y de las habilidades tras un inicio uniforme](artifacts/curvas.png)",
           "La línea continua corresponde al primer panel y la discontinua a la réplica. Las bandas indican IC95 % del primer panel para la serie sombreada. Las dos gráficas inferiores muestran los paneles adicionales.",
           "## Coste y reproducibilidad"]
    rows=[]
    for a in LEAGUE_ARMS:
        rows.append([NAMES[a],*[pair([arm(p,g,a)["body_average"] for p in PP],1) for g in GAMES],
                     *[pair([arm(p,g,a)["ref_average"] for p in PP],1) for g in GAMES]])
    parts+=[table(["Política","Cuerpo Morpho P / R","Cuerpo consigna P / R","Referencia activa Morpho P / R","Referencia activa consigna P / R"],rows),
           "La tabla cuenta coeficientes medios durante las 64 partidas. Cada decisión de juego activa 32 coeficientes del cuerpo y la proyección 8 × 2 requiere 16 productos-acumulaciones. El máximo físico del cuerpo es 64. Los cuatro brazos reservan además 16 posiciones transitorias que gradual utiliza durante su rampa. En el diagnóstico de dos plazas el reuso empleó 32 coeficientes físicos y el crecimiento 48. La copia y el inicio uniforme tienen idéntico tamaño. El disparador ridge evalúa dos productos internos de 19 variables en las cuatro oportunidades por miembro. Los presupuestos de experiencia y llamadas al menú coinciden.",
           f"El ensayo principal ejecutó {grouped(r['total_games'])} partidas entre desarrollo, selección, gemelos y despliegue. Incluyó {grouped(r['volume']['exams'])} partidas de examen. El diagnóstico posterior añadió {grouped(d['total_games'])}. Las partidas emparentadas comparten aleatoriedad. La unidad estadística es la liga independiente. Se verificaron {grouped(aud['refrozen_primary_endpoints'])} políticas finales principales y {grouped(aud['refrozen_diagnostic_endpoints'])} adicionales. Ocho grupos de confirmación se reprodujeron desde el nacimiento con su trayectoria íntegra. [Auditoría](artifacts/auditoria.json) · [Registro y presupuesto](artifacts/registro.json)",
           f"La primera auditoría detectó que algunos checkpoints previos compartían la lista de memoria con la vida activa. Se corrigió la captura y se repitieron los ensayos desde el nacimiento. En {grouped(aud['revision']['capturas_previas'])} estados comparados sólo cambió el reservorio previo donde correspondía. Las decisiones, puntuaciones en todos los cortes, pesos finales y el disparador elegido se reprodujeron exactamente en las dos ejecuciones. [Corrección y cotejo](REPARACION.md)",
           "**La próxima hipótesis es enseñar al disparador a elegir entre copiar y comenzar con exploración uniforme cuando existe una ruta que conservar.** La prueba decisiva será elegir bien esa intervención a partir de observaciones públicas, frente a rivales que evolucionan, y sostener una ventaja sobre reusar en ligas independientes. El control de copia debe acompañar esa prueba para separar el efecto de tener más coeficientes del efecto de cómo se inicializan."]
    atomic_text(ROOT/"RESULTS.md","\n\n".join(parts)+"\n")

def report():
    if (OUT/"cierre.json").exists():
        verify(OUT/"cierre.json")
        return
    r=analyze()
    d=diagnostic()
    aud=audit_all()
    figure(r,d)
    write_results(r,d,aud)
    seal(OUT/"cierre.json",[OUT/"evaluacion_sello.json",OUT/"diagnostico_sello.json",OUT/"resultados.json",
         OUT/"auditoria.json",OUT/"cotejo_revision.json",OUT/"curvas.png",ROOT/"RESULTS.md",ROOT/"analysis_r1.py",ROOT/"report_r1.py",
         ROOT/"audit_r1.py",ROOT/"README.md"])

def audit():
    verify(OUT/"cierre.json")
    obj=audit_all()
    print(f"Cierre y auditoría reproducidos. {obj['unique_births']} nacimientos distintos.",flush=True)
