"""Render the full calibration, the ordinary seat diagnostics and the reflected episode."""
import os
import tempfile
import numpy as np
from neurodev_galaxy2.durability import atomic_text
from matches70 import PAIRS
from policies70 import NAMES, LABELS
from replay70 import write_replay
from storage70 import ROOT, OUT, blocks, check, load_json, save_json, seal, sim_version

PANELS=("principal","replica")
HUMAN=dict(zip(NAMES,LABELS,strict=True))


def num(x, digits=2, signed=False):
    return format(x, ("+" if signed else "")+"."+str(digits)+"f").replace("-", "−").replace(".",",")


def integer(n):
    return f"{n:,}".replace(",","\u202f")


def uncertainty(item, signed=False):
    return (num(100*item["mean"],signed=signed)+" ["+
            " a ".join(num(100*v,signed=signed) for v in item["ci"])+"]")


def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","|---|"+"---:|"*(len(head)-1),
                      *["| "+" | ".join(map(str,row))+" |" for row in rows]])


def as_matrix(panel):
    cells={}
    for a,row_name in enumerate(NAMES):
        row={}
        for b,col_name in enumerate(NAMES):
            i,j=sorted((a,b))
            pair=NAMES[i]+"|"+NAMES[j]
            data=panel["cells"][pair].copy()
            point=panel["estimates"]["score:"+pair]
            if a<=b:
                data.update(point)
            else:
                data["wins"],data["losses"]=data["losses"],data["wins"]
                data.update(mean=1-point["mean"],ci=[1-t for t in reversed(point["ci"])],maps=point["maps"])
            assert np.isclose(data["mean"],(data["wins"]+.5*data["ties"])/data["perspectives"])
            row[col_name]=data
        cells[row_name]=row
    return cells


def draw_matrix(all_cells,path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("arena70", ["#703346","#bc7982","#f4f3ea","#75b4ae","#145a60"])
    fig,axes=plt.subplots(1,2,figsize=(12,6.4),layout="constrained")
    for ax,p,label in zip(axes,PANELS,("Principal","Réplica"),strict=True):
        values=np.array([[all_cells[p][a][b]["mean"]*100 for b in NAMES] for a in NAMES])
        im=ax.imshow(values,cmap=cmap,vmin=0,vmax=100)
        ax.set(xticks=np.arange(len(NAMES)),yticks=np.arange(len(NAMES)),xticklabels=LABELS,yticklabels=LABELS,
               xlabel="Rival",ylabel="Jugador")
        ax.tick_params(length=0,labelsize=9)
        plt.setp(ax.get_xticklabels(),rotation=32,ha="right",rotation_mode="anchor")
        ax.set_title(label+"   ·   2 048 escenarios",loc="left",size=13,weight="bold",pad=10)
        for (i,j),v in np.ndenumerate(values):
            ax.text(j,i,num(v,1),ha="center",va="center",size=9,color="#fff" if v<16 or v>85 else "#142f34")
        ax.set_xticks(np.arange(-.5,len(NAMES),1),minor=True);ax.set_yticks(np.arange(-.5,len(NAMES),1),minor=True)
        ax.grid(which="minor",color="white",linewidth=.8);ax.tick_params(which="minor",bottom=False,left=False)
        ax.spines[:].set_visible(False)
    fig.suptitle("Puntuación por enfrentamiento",fontsize=19,weight="bold")
    bar=fig.colorbar(im,ax=axes,location="bottom",fraction=.045,pad=.04,aspect=50,shrink=.65)
    bar.set_label("Puntos sobre 100 · ambos asientos · empate = media victoria")
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".png",delete=False) as f:
        tmp=f.name
    try:
        fig.savefig(tmp,dpi=160)
        os.replace(tmp,path)
    finally:
        plt.close(fig)
        if os.path.exists(tmp):os.unlink(tmp)


def deliver():
    dest=OUT/"entrega_sello.json"
    if dest.exists():
        check(dest)
        print(ROOT/"RESULTS.md",flush=True);return
    check(OUT/"auditoria_sello.json")
    version=sim_version()
    summaries={p:load_json(blocks(p,version)[0].parent/"resultados.json") for p in ("desarrollo",*PANELS)}
    context=load_json(OUT/"contexto.json");choice=load_json(OUT/"contexto_previo.json")
    tech=load_json(OUT/"tecnica.json");audit=load_json(OUT/"auditoria.json")
    cells={p:as_matrix(summaries[p]) for p in PANELS}
    img=OUT/"matriz.png";draw_matrix(cells,img)
    rep,html=write_replay(version)
    count=audit["total"]
    allowed=all(all(summaries[p]["decisions"].values()) for p in PANELS)
    shared_warnings=sorted(set(summaries["principal"]["inspected_seat_exceptions"]) &
                           set(summaries["replica"]["inspected_seat_exceptions"]))
    report_json=OUT/"calibracion.json"
    save_json(report_json,dict(decision="ABRIR_PUENTE_RL_7_1" if allowed else "REVISAR_7_0",
                  population="siete políticas programadas y la distribución registrada de escenarios",
                  thresholds=dict(seat_equivalence=.02,collector_advantage=.10,replicated_positive_crossover=True),
                  decisions={p:summaries[p]["decisions"] for p in PANELS}, matrices=cells,
                  seat_cell_flags={p:summaries[p]["inspected_seat_exceptions"] for p in PANELS},
                  replicated_seat_flags=shared_warnings, audit=count,
                  reports={p:str((blocks(p,version)[0].parent/"resultados.json").relative_to(ROOT)) for p in summaries},
                  contextual_choice={"fixed_cautious":choice["fixed_cautious"],"fixed_open":choice["fixed_open"]},
                  contextual_effects={p:context[p]["estimates"] for p in PANELS}))
    def panel_table(entries,source):
        return table(["Medida","Principal [IC 95 %]","Réplica [IC 95 %]"],
                     [(label,*[uncertainty(source[p][code],signed) for p in PANELS]) for label,code,signed in entries])
    e={p:summaries[p]["estimates"] for p in PANELS}
    c={p:context[p]["estimates"] for p in PANELS}
    paired=lambda source,k: " y ".join(num(source[p][k]["mean"]*100) for p in PANELS)
    registry=load_json(OUT/"registro.json")
    pilot=summaries["desarrollo"]
    lines=["# Phase 7.0 · Calibración de MorphoArena 1v1",
        ("**La arena cumple los criterios registrados para abrir el piloto del puente RL de 7.1.**" if allowed else
         "**La calibración requiere revisar los criterios que quedaron pendientes.**")+
        " Ante Patrulla N, Cauta S superó a Cauta N por "+paired(e,"response_vs_N")+
        " puntos en los paneles principal y réplica. Al cambiar a Patrulla S, la ventaja de preferir el norte fue de "+
        paired(e,"response_vs_S")+" puntos. Cada puntuación promedia ambos asientos del mismo escenario.",
        "El cruce demuestra que el rival puede cambiar cuál de dos respuestas es preferible. El recolector, una estrategia generalista congelada, obtuvo "+
        paired(c,"generalist")+" puntos de media contra ambas patrullas. El selector informado que siempre elige la zona opuesta obtuvo "+
        paired(c,"oracle")+". El recolector es por tanto un control especialmente informativo para 7.1. [Diagnóstico de repertorio](artifacts/contexto.json)",
        "## Paneles y evidencia",
        f"El piloto público aportó {pilot['maps']} realizaciones. Se fijaron reglas, jugadores, contraste y semillas antes de abrir las dos calibraciones de 2 048 escenarios cada una. Se jugaron 28 emparejamientos por escenario, dos vueltas ordinarias y 40 transiciones por partida. La auditoría reconstruyó las {integer(count['episodes'])} partidas de las tres etapas, con {integer(count['transitions'])} transiciones. Un punto es una centésima en la escala de victoria, empate y derrota. Los intervalos remuestrean 10 000 veces escenarios completos.",
        panel_table([("Efecto de empezar en el oeste (puntos)","seat",True),
                     ("Recolector menos Azar en su encuentro directo (puntos)","collector_advantage",True),
                     ("Cauta S menos Cauta N ante Patrulla N (puntos)","response_vs_N",True),
                     ("Cauta N menos Cauta S ante Patrulla S (puntos)","response_vs_S",True),
                     ("Cauta S menos Azar ante Patrulla N (puntos)","room_vs_N",True),
                     ("Cauta N menos Azar ante Patrulla S (puntos)","room_vs_S",True),
                     ("Pasos con recompensa diferencial ante Patrulla N (%)","reward_vs_N",False),
                     ("Pasos con recompensa diferencial ante Patrulla S (%)","reward_vs_S",False),
                     ("Partidas con un recurso visible a ambos ante Patrulla N (%)","shared_vs_N",False),
                     ("Partidas con un recurso visible a ambos ante Patrulla S (%)","shared_vs_S",False)],e),
        "El margen de equivalencia para el efecto medio del asiento se fijó en ±2 puntos. La diferencia Recolector menos Azar compara las puntuaciones recíprocas en ese partido. El gasto de experiencia y los empates están incluidos en todos los brazos. Los jugadores toman decisiones independientes en las dos vueltas ordinarias. El espejo forzado sirve como prueba mecánica separada. [Reglas y criterios](PROTOCOL.md) · [Particiones](artifacts/particiones.json)",
        "## Matriz entre estrategias",
        "La fila juega contra la columna. La puntuación concede media victoria por empate. Cada celda corresponde a 4 096 partidas por panel. En la diagonal se cuentan las dos perspectivas de la misma política y su media vale 50 por construcción. La matriz numérica contiene además intervalos, victorias, empates, derrotas y partidas sin recogidas para cada celda. [Matriz y recuentos](artifacts/calibracion.json)",
        "![Puntuación de las siete políticas en ambos paneles](artifacts/matriz.png)",
        "## Cuánto aporta identificar al rival",
        f"Antes de abrir los paneles se eligieron en desarrollo {HUMAN[choice['fixed_cautious']]} como referencia fija del par cauto y {HUMAN[choice['fixed_open']]} como referencia fija de las siete políticas. La comparación asigna la misma probabilidad a cada patrulla. El selector informado conoce la identidad del adversario y aplica una regla escrita a mano. En 7.1 el organismo tendrá que inferir qué ocurre a partir de su experiencia pública.",
        panel_table([("Elegir la zona opuesta con identidad conocida (puntuación)","oracle",False),
                     ("Mantener la misma respuesta cauta (puntuación)","cautious",False),
                     ("Mantener el generalista elegido en desarrollo (puntuación)","generalist",False),
                     ("Informado menos respuesta cauta fija (puntos)","vs_cautious",True),
                     ("Informado menos generalista fijo (puntos)","vs_generalist",True)],c),
        "La oferta de recursos también cambia la magnitud de la ventaja. El desglose usa el calendario de aparición previo a las decisiones. En cada estrato se mantiene la comparación sobre los mismos mapas. [Diseño secundario](CONTEXTO.md) · [Elección pública congelada](artifacts/contexto_previo.json)",
        table(["Oferta programada","Escenarios P / R","Ventaja de ir al sur contra N, P / R (puntos)",
               "Ventaja de ir al norte contra S, P / R (puntos)"],
              [(label," / ".join(str(context[p]["strata"][v]["n"]) for p in PANELS),
                *[" / ".join(num(context[p]["strata"][v]["estimates"][s]["mean"]*100) for p in PANELS) for s in ("N","S")])
               for v,label in (("norte","Mayor al norte"),("igual","Igual"),("sur","Mayor al sur"))]),
        "## Comportamiento en el tablero",
        "Se muestran promedios por jugador y partida. La cobertura cuenta celdas distintas incluyendo la posición inicial. Los pasos en zona cuentan posiciones al terminar cada transición. También se registra la fracción de pasos con recurso visible a ambos en que el jugador se acerca al recurso compartido más próximo. El denominador usa sólo oportunidades de ese jugador.",
        table(["Jugador","Recogidas P / R","Celdas distintas P / R","Pasos al norte P / R","Pasos al sur P / R","Se acerca si ambos ven comida, P / R (%)"],
              [(HUMAN[name],*[" / ".join(num(summaries[p]["players"][name][v]*(100 if v=="approach_rate_given_shared" else 1),1)
                                      for p in PANELS) for v in ("collected","unique_cells","north_steps","south_steps","approach_rate_given_shared")])
               for name in NAMES]),
        table(["Por partida","Principal","Réplica"],
              [(label,*[num(summaries[p]["game_means"][v],2) for p in PANELS]) for label,v in
               (("Intentos simultáneos de ocupar la misma celda","collisions"),("Intentos sobre la misma comida","contested_food"),
                ("Intentos de intercambiar posiciones","swaps"),("Pasos con comida visible a ambos","both_see_food"))]+
              [(label,*[num(summaries[p][v]*100,3)+" %" for p in PANELS]) for label,v in
               (("Partidas empatadas","draws"),("Partidas sin recogidas","zero_food"))]),
        "Los siete guiones eligen vecinos transitables. Por la geometría simétrica de salida, las dos posiciones tienen la misma paridad de tablero. Dos movimientos cardinales simultáneos o una colisión que detiene a ambos preservan esa relación. Esto explica los cero intentos de intercambiar posiciones en la matriz. La disputa observada ocurre al competir por celdas y recursos. El minijuego sí ejercita intercambios cuando un jugador intenta avanzar contra un borde.",
        "## Equidad e integridad",
        "Cada emparejamiento se inspeccionó también por separado. La siguiente tabla reúne las celdas señaladas por una diferencia de más de 2 puntos en magnitud con IC95 % que excluye cero en al menos un panel. Se trata de 28 comprobaciones descriptivas por panel, con intervalos individuales.",
    ]
    flags=sorted({name for p in PANELS for name in summaries[p]["inspected_seat_exceptions"]})
    if flags:
        lines.append(table(["Primer jugador frente al segundo","Oeste menos este en principal","Oeste menos este en réplica"],
                           [(" frente a ".join(HUMAN[v] for v in s.split("|")), *[uncertainty(e[p]["seat:"+s],True) for p in PANELS])
                            for s in flags]))
    lines.append("Las alertas corresponden a emparejamientos distintos en los dos paneles." if flags and not shared_warnings else
                 "Las celdas y los intervalos de ambos paneles quedan disponibles en sus informes numéricos.")
    mini=tech["miniature"]
    lines += [f"El árbitro independiente reconstruyó recogidas, terminación, resultado, zonas, cobertura y disputas de cada cinta de acciones. Además se pidieron de nuevo las decisiones públicas de los dos actores en {integer(count['resimulated'])} partidas. Las {integer(audit['unique_map_schedules'])} realizaciones se verificaron como combinaciones únicas de terreno, posiciones y calendario entre los tres paneles.",
              f"El minijuego de 3 × 3 comprobó todas las {integer(mini['action_sequences'])} secuencias conjuntas de tres pasos, incluidas {mini['events']['swap']} transiciones de intercambio entre las secuencias enumeradas. Con idénticas decisiones posteriores y el segundo jugador fijo, cambiar la primera acción del primero cambió el marcador de 2–1 a 0–2. La prueba mecánica comparó {integer(tech['mirrored_transitions'])} transiciones reflejadas, incluyendo un tablero asimétrico transformado.",
              f"Se modificaron recursos, un rival, un muro y un pulso futuro fuera del campo visible. A igual historia pública se conservaron las vistas byte a byte y {tech['partial_observation']['identical_actor_decisions']} decisiones en esas contrapruebas. La partida se reprodujo en proceso nuevo y en lotes reordenados. Un checkpoint en el paso 19 reprodujo los 21 pasos restantes. Hubo controles positivos para cambios visibles. Las pruebas de infraestructura cubrieron interrumpir una escritura, excluir dos workers sobre el mismo bloque, reanudarlo y detectar un archivo alterado. [Auditoría técnica](artifacts/tecnica.json) · [Reconstrucción completa](artifacts/auditoria.json)",
              "## Replay y presupuesto",
              "La primera realización de desarrollo enfrenta a Patrulla N y Reactivo. Se muestra el juego original junto a su reflejo exacto. Se puede avanzar paso a paso y alternar entre el tablero del árbitro y la vista local de cada jugador. [Abrir partida y espejo](artifacts/replay.html) · [Datos de los 41 instantes](artifacts/replay.json)",
              table(["Etapa","Escenarios","Partidas","Transiciones","CPU sumada (s)","Reloj de simulación (s)","Workers"],
                    [(p.capitalize(),integer(summaries[p]["maps"]),integer(summaries[p]["episodes"]),integer(summaries[p]["steps"]),
                      num(summaries[p]["cpu"]["cpu_s"]),num(summaries[p]["cpu"]["wall_s"]),summaries[p]["cpu"]["workers"])
                     for p in ("desarrollo",*PANELS)]),
              f"Motor y jugadores se ejecutaron en CPU con NumPy {registry['numpy']} y Python {registry['runtime']} en el entorno Mamba del proyecto. Los tiempos de simulación excluyen registro, estadística, auditoría y figuras. Esta fase calibró rivales programados. La primera prueba de aprendizaje será un actor entrenable con la misma vista pública y recompensas, seguido de los controles congelado, de anatomía fijada y de banco fijo previstos en 7.1. [Plan de Phase 7](../PLAN.md) · [Cómo reproducir la campaña](README.md)"]
    report=ROOT/"RESULTS.md"
    atomic_text(report,"\n\n".join(lines)+"\n")
    seal(dest,[report,report_json,rep,html,img,ROOT/"report70.py",ROOT/"replay70.py",ROOT/"replay.template.html",
               ROOT/"README.md",OUT/"auditoria_sello.json",OUT/"contexto_sello.json",OUT/"registro_sello.json"])
    print(report,flush=True)
