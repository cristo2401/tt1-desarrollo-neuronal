"""Scientific report and figure, generated from paired held-panel measurements."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from design_r3 import OUT,ROOT,PANELS,TASKS,CUTS,load_json,atomic_text

def n(x,d=2):
    return f"{x:.{d}f}".replace(".",",")

def ci(x):
    return f"{n(x[0])} [{n(x[1])} a {n(x[2])}]"

def median_str(v):
    return ">96" if v is None else str(v)

def figure(results):
    fig,axes=plt.subplots(2,2,figsize=(13.1,8.9),height_ratios=(1.05,1),layout="constrained")
    colors=["#f6f4ee","#d4e5df","#78b9b3","#287c83","#15464e"]
    cm=LinearSegmentedColormap.from_list("aciertos",colors)
    cm.set_bad("#edf0f2")
    for ax,p,title in zip(axes[0],PANELS,("Panel principal","Réplica"),strict=True):
        cells=results[p]["arms"]["2_integrado"]["matrices"]["ABCAB"]["blocks"]
        matrix=np.array([[c[t]["empirical"] if t in c else np.nan for c in cells] for t in TASKS])
        ax.imshow(matrix,cmap=cm,vmin=0,vmax=100,aspect="auto")
        for (i,j),v in np.ndenumerate(matrix):
            ax.text(j,i,"—" if np.isnan(v) else n(v,1),ha="center",va="center",
                    color="white" if v>=65 else "#162c36",fontsize=12,fontweight="bold")
        ax.set_xticks(range(5),["1 · A","2 · B","3 · C","4 · A","5 · B"])
        ax.set_yticks(range(3),["A · seguir","B · invertir","C · girar"])
        ax.set_title(f"{title} · Acierto en mapas nuevos (%)",loc="left",weight="bold",fontsize=12)
        ax.set_xlabel("Bloque que acaba de entrenar")
        ax.tick_params(length=0,pad=6)
    ax=axes[1,0]
    for p,ls,label in zip(PANELS,("-","--"),("principal","réplica"),strict=True):
        c=results[p]["arms"]["2_integrado"]["recovery"]["below_at_arrival"]
        for key,color,group in (("counts_by_game","#087977","Con experiencia"),("new_counts_by_game","#b65926","Nuevo")):
            ax.step(range(97),100*np.array(c[key])/c["n"],where="post",color=color,linestyle=ls,
                    label=f"{group} · {label}",linewidth=2)
    ax.set_title("Volvieron bajo su nivel anterior",loc="left",weight="bold",fontsize=12)
    ax.set_xlabel("Partidas practicadas desde el retorno")
    ax.set_ylabel("Alcanzó su umbral individual (%)")
    ax.set(xlim=(0,96),ylim=(0,102),xticks=(0,16,32,48,64,80,96))
    ax.grid(axis="y",alpha=.18)
    ax.legend(loc="upper left",fontsize=9,frameon=False)
    ax=axes[1,1]
    states=results["principal"]["arms"]["2_integrado"]["anatomy_at_return"]["states"]
    xx=np.arange(3)
    labs=("exclusiva","archivo","eliminada")
    natural=[states[s]["q"][0] for s in labs]
    forced=[states[s]["forced"][0] for s in labs[:2]]
    a=ax.bar(xx-.19,natural,.35,color="#087977",label="Ruta elegida")
    b=ax.bar(xx[:2]+.19,forced,.35,color="#b65926",label="Forzando la original")
    ax.bar_label(a,labels=[n(v,1) for v in natural],padding=2,fontsize=9)
    ax.bar_label(b,labels=[n(v,1) for v in forced],padding=2,fontsize=9)
    ax.text(2+.19,6,"Sin pesos",ha="center",fontsize=8)
    ax.set_xticks(xx,[f"{label}\n(n = {states[s]['n']})" for s,label in zip(labs,("Exclusiva","Archivada","Eliminada"),strict=True)])
    ax.set_ylabel("Acierto esperado al retorno (%)")
    ax.set_ylim(0,110)
    ax.set_xlim(-.55,2.54)
    ax.legend(loc="upper right",frameon=False,fontsize=9)
    ax.set_title("Qué ocurrió con la rama · Panel principal",loc="left",weight="bold",fontsize=12)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("7.2-R3 · Retención y recuperación con dos ramas residentes",weight="bold",fontsize=17)
    fig.savefig(OUT/"retencion_y_recuperacion.png",dpi=170,metadata={"Software":"TT1 Phase 7.2-R3"})
    plt.close(fig)


def publish():
    results=load_json(OUT/"resultados.json")
    figure(results)
    outcomes=[results[p]["arms"]["2_integrado"] for p in PANELS]
    static=[results[p]["arms"]["2_reusar"] for p in PANELS]
    contrasts=[results[p]["paired"]["2"] for p in PANELS]
    rec=[o["recovery"] for o in outcomes]
    R=[r["acquired"] for r in rec];L=[r["below_at_arrival"] for r in rec]
    words=["# 7.2-R3 · Aprendió una tercera regla y perdió acceso a habilidades previas",
           "El integrado aprendió casi todas las primeras presentaciones de A y B y luego resolvió C con alrededor de 96 % de acierto. Aprender C provocó la mayor caída de las dos primeras. En los retornos, forzar exclusivamente en el examinador la rama original archivada recuperó cerca de 90 % de acierto. La política que realmente jugaba obtenía cerca de 1,5 % en esos mismos casos.",
           "Cada panel reúne 128 ligas independientes, dos jugadores por liga y cuatro recorridos equilibrados. Cada jugador conserva sus pesos y memoria durante los cinco bloques de 96 partidas. El contraste principal usa dos plazas residentes más un archivo. Salvo indicación, las cifras son porcentajes esperados de acierto por movimiento. Los intervalos del 95 % remuestrean ligas emparejadas.",
           "![Matriz de aciertos en ambos paneles, recuperación y acceso a ramas](artifacts/retencion_y_recuperacion.png)",
           "## Qué conservó y en qué cambio apareció el olvido",
           "Las celdas de esta matriz son aciertos observados con los pesos congelados en tableros nuevos. Corresponden al recorrido solicitado A → B → C → A → B, con 32 ligas por panel. Cada par de cifras indica principal / réplica. Los cuatro recorridos completos están en los resultados numéricos.",
           "| Bloque que acaba de practicar | A · seguir | B · invertir | C · girar |\n|---|---:|---:|---:|"]
    m=[o["matrices"]["ABCAB"]["blocks"] for o in outcomes]
    for i,t in enumerate("ABCAB"):
        cells=[f"{n(m[0][i][s]['empirical'])} / {n(m[1][i][s]['empirical'])}" if s in m[0][i] else "—" for s in TASKS]
        words[-1]+=f"\n| {i+1} · {t} | "+" | ".join(cells)+" |"
    words+=["Al combinar los cuatro órdenes y nombrar las reglas según cuándo se aprendieron, la primera conservaba 92,98 % y 92,93 % tras aprender la segunda. Al cerrar C había caído a 46,43 % en ambos paneles y la segunda quedaba en 48,44 % y 48,25 %. Son medias entre jugadores. Con una ruta exclusiva la habilidad previa todavía alcanzaba alrededor de 93 %, y con la rama en el archivo la respuesta natural rondaba 1,6 %.",
            "| Contraste con el control de reuso, dos plazas | Principal, diferencia [IC 95 %] | Réplica, diferencia [IC 95 %] |\n|---|---:|---:|"]
    for key,label in (("after_c_C","Acierto de C al cerrar su bloque"),("return_all","Acierto de A/B al volver, todos los retornos"),
                      ("final_mean","Media de A, B y C al cierre"),("final_empirical","Media de A, B y C en los tableros de examen al cierre"),
                      ("final_match","Puntuación de partida al cierre frente a la referencia")):
        words[-1]+="\n| "+label+" | "+" | ".join(ci(k[key]) for k in contrasts)+" |"
    words+=["La puntuación de partida asigna un punto por victoria y medio por empate. El integrado terminó con una media de 51,15 % y 51,32 % de acierto en las tres reglas. El reuso llegó a 41,95 % y 42,39 %. C, que sólo se presenta una vez, cayó a 9,43 % y 9,41 % al final. Con una sola plaza, ambos métodos eligieron siempre reusar y sus trayectorias coincidieron. En la condición principal ambos activan 32 parámetros por decisión. Al cierre el integrado almacenaba 64 contando el archivo y el control almacenaba 32.",
            "## Cuánto recordó antes de practicar y cuánto tardó en recuperar",
            "Cada panel tiene 512 retornos de A o B con dos plazas por método. Una habilidad cuenta como adquirida al terminar su primera presentación con al menos 75 %. El criterio individual al volver es quedar a 3 puntos de su propio acierto original o por encima. Después de empezar a jugar se requieren tres mediciones consecutivas al nivel del umbral. La partida indicada es la que confirma la tercera. Si el retorno ya cumplía el umbral al llegar se registra cero.",
            "| Integrado, habilidades adquiridas | Principal | Réplica |\n|---|---:|---:|"]
    def table(label,values):
        words[-1]+="\n| "+label+" | "+" | ".join(map(str,values))+" |"
    table("Adquiridas / retornos posibles",[f"{r['n_mastered']} / {r['total']}" for r in rec])
    table("Acierto en primera adquisición",[ci(r["initial"]) for r in R])
    table("Acierto en la entrada del retorno",[ci(r["arrival"]) for r in R])
    table("Cambio individual al entrar, puntos",[ci(r["change"]) for r in R])
    for k in CUTS:
        table(f"Recuperó hasta la partida {k}, %",[ci(r["cdf"][str(k)]) for r in R])
    table("Sin recuperar dentro de 96 partidas",[r["censored"] for r in R])
    table("Mediana de partidas, incluye el recuerdo inmediato",[median_str(r["median"]) for r in R])
    table("Nuevas recuperaciones entre la llegada y la partida 4",
          [r["strata"]["A"]["by_four"]+r["strata"]["B"]["by_four"]-a["immediate"] for r,a in zip(rec,R,strict=True)])
    words+=["| Habilidad adquirida | Panel | Retornos | Recuerdo inmediato | Recuperó hasta 96 | Mediana de partidas |\n|---|---|---:|---:|---:|---:|"]
    for ident,r in zip(("Principal","Réplica"),rec,strict=True):
        for t in ("A","B","adquisicion_1","adquisicion_2"):
            g=r["strata"][t]
            label={"adquisicion_1":"Primera habilidad inicial","adquisicion_2":"Segunda habilidad inicial"}.get(t,t)
            words[-1]+=f"\n| {label} | {ident} | {g['n']} | {g['immediate']} | {g['reached']} | {median_str(g['median'])} |"
    words+=["Las dos últimas filas de cada panel reagrupan los mismos retornos según la posición de adquisición. El orden de adquisición marcó la recuperación. De las primeras habilidades adquiridas sólo 12 de 254 y 11 de 255 volvieron al umbral en 96 partidas. Entre las segundas, lo lograron 248 de 252 y 244 de 250. A y B intercambiaron su posición entre ligas. El control dominó la primera regla en 254 y 255 de 256 vidas y la segunda en cero. Comparar sólo los dominados por cada método seleccionaría habilidades distintas. Dentro del subconjunto que ambos dominaron, el cambio de acierto absoluto al volver del integrado frente al reuso fue "+ci(contrasts[0]["common_return"])+" y "+ci(contrasts[1]["common_return"])+" puntos. En ese subconjunto el reuso recuperó su propio nivel de adquisición en alrededor de 68 partidas menos de tiempo restringido que el integrado.",
            "Para quienes llegaron bajo el umbral, el organismo nuevo jugó contra las mismas instantáneas del rival, con los mismos tableros, posiciones y números aleatorios. El nuevo siguió el protocolo común de primera educación, con registro de su primera ruta en la cuarta partida y entrenamiento de pesos. Esta comparación mide la estrategia completa del veterano frente a empezar desde cero. Cada tiempo se trunca a 96 e incluye a quienes siguieron bajo el umbral al finalizar.",
            "| Llegaron bajo su umbral | Principal | Réplica |\n|---|---:|---:|"]
    table("Retornos elegibles",[r["n"] for r in L])
    table("Partidas del integrado, tiempo restringido medio",[ci(r["rm_time"]) for r in L])
    table("Partidas del nuevo hasta el mismo umbral",[ci(r["rm_new"]) for r in L])
    table("Partidas ahorradas por el integrado frente al nuevo",[ci(r["rm_saving"]) for r in L])
    words+=["El tiempo restringido del integrado fue mayor en ambos paneles. El criterio registrado de ahorro al reaprender quedó incumplido. El criterio de conservación al regreso también quedó incumplido. Los retornos censurados todavía podrían alcanzar su antiguo nivel después de la partida 96.",
            "## Qué pasó con la rama que resolvía la habilidad",
            "Identificamos la rama física al terminar la primera adquisición y la seguimos hasta el retorno. La columna de acceso forzado usa los pesos locales que seguían realmente disponibles junto con los pesos compartidos actuales. Esa intervención es externa al jugador.",
            "| Estado de la rama original al volver | Casos principal / réplica | Acierto natural principal / réplica | Forzando la original principal / réplica |\n|---|---:|---:|---:|"]
    st=("exclusiva","compartida","residente_sin_servir","archivo","eliminada")
    for s,title in zip(st,("Atiende en exclusiva","Atiende más de una habilidad","Residente que dejó de atender esta habilidad","En el archivo","Eliminada"),strict=True):
        gs=[o["anatomy_at_return"]["states"][s] for o in outcomes]
        def pair(key):
            return " / ".join(n(g[key][0]) if g[key] is not None else "—" for g in gs)
        table(title,[f"{gs[0]['n']} / {gs[1]['n']}",pair("q"),pair("forced")])
    archived=[o["anatomy_at_return"]["states"]["archivo"] for o in outcomes]
    example=results["principal"]["example"]
    trail=example["trail"]
    ex=trail[2]["branches"]["B"]
    words+=[f"Al volver con la rama original archivada, la ruta que respondió compartía su rama con otra habilidad en {archived[0]['n_current_shared']} de {archived[0]['n']} casos del principal y {archived[1]['n_current_shared']} de {archived[1]['n']} de la réplica.",
            f"Un caso permite seguir los pesos. En la liga {example['league']} del panel principal, miembro 0, la rama {ex['origin']} atendía B con {n(trail[1]['end']['B'])} % al terminar el segundo bloque. Tras aprender C, el jugador enviaba B a la rama {ex['source']}, que también respondía a C. B acertaba {n(ex['natural'])} %. Al leer la rama {ex['origin']} desde el archivo en el mismo checkpoint, B todavía acertaba {n(ex['original_available'])} %. Al finalizar el cuarto bloque sus pesos originales ya se habían eliminado físicamente.",
            "Mientras se aprendía C, A/B cayeron una media de 47,11 y 46,99 puntos respecto al inicio del bloque. Las transacciones estructurales produjeron saltos inmediatos acumulados de −33,50 y −33,28 puntos, medidos después del mismo gradiente. Los cambios entre transacciones sumaron −13,61 y −13,71 puntos en esas vidas. La descomposición describe la trayectoria que se ejecutó. Una decisión diferente también habría cambiado el entrenamiento y los rivales posteriores.",
            "En el integrado de dos plazas hubo 1 765 y 1 770 elecciones de exploración y el resto fueron reuso. En estos recorridos el controlador eligió cero copias. Un archivo puede perder su contenido cuando se estaciona otra rama. El registro de cada decisión conserva qué identificador se desplazó y cuál se sobrescribió.",
            "## Lectura para TT1",
            "El resultado respalda que abrir ramas permite aprender más reglas y mejora la media final frente al reuso. El tope de dos rutas, la única plaza de archivo y el menú del controlador limitan lo que se puede recuperar al alternar tres reglas. Forzar una rama archivada produjo una mejora local sobre el mismo organismo congelado. El beneficio que produciría una reactivación elegida por el propio controlador a lo largo de una vida todavía requiere una prueba.",
            "La siguiente hipótesis es ofrecer reactivar una rama archivada y compararla con explorar y reusar, manteniendo iguales las dos plazas, el archivo y la cantidad de práctica. Los cuatro recorridos permiten medir tanto lo que se recupera como la habilidad que pierde la plaza. El alcance de R3 es individual y se limita a tres reglas de flechas con señales públicas. La liga deja una referencia reproducible para las pruebas posteriores de evolución entre generaciones.",
            "[Protocolo registrado](PROTOCOL.md) · [Estimaciones, denominadores e intervalos completos](artifacts/resultados.json) · [Auditoría](artifacts/auditoria.json) · [Reproducción](README.md)"]
    atomic_text(ROOT/"RESULTS.md","\n\n".join(words)+"\n")
    print("Informe y figura publicados",flush=True)
