"""Curvas de transmisión, efectos causales e informe verificable."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from base72 import atomic_text,load_json,sha
from canales83 import CHANNELS,TASKS
from design82 import CUTS
from design_r2 import read_group
from design83 import HERE,METHODS,N,OUT,PREV
from diseno81 import commit
from diagnostico83 import diagnose
from estadistica_r4 import interval
from informe_arena import n,k,sign,ci
from stats83 import contribution,PRIMARY

NAMES=("Rivales recientes","Selección por tasa","Banco fijo")
CHANNEL_NAMES=("Sólo genoma","Soma completo","Rama selectiva","Rama aleatoria")
LABEL=("Por tasa menos reciente, G3","Aporte diferencial de tasa","Aporte diferencial de margen",
       "Viabilidad de mutantes","Ganancia positiva por mutante","Diversidad de acciones",
       "Selectiva menos aleatoria, arena","Selectiva menos aleatoria, flechas","Soma menos limpio, flechas")
UNIT=("puntos de área","puntos de área","puntos de área","pp de variantes viables","puntos de área","puntos de distancia TV",
      "puntos de área","puntos de área","puntos de área")


def fmt(x):
    return f"{sign(x['mean'])} {ci(x)}"


def curve_bank():
    data=[]
    for p in range(N):
        rows=[]
        for m in METHODS:
            for side in (0,1):
                tasks=[]
                for task in TASKS:
                    raw=read_group(OUT/"canales"/f"l{p:02d}"/m/f"s{side}_{task}.json.gz")
                    tasks.append(np.array([[r["score"] for r in row] for row in raw["records"]]).T)
                rows.append(tasks)
        data.append(np.mean(rows,0))
    return np.asarray(data)


def figures(curves,primary):
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.9),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,top=.77,bottom=.25,wspace=.12)
    fig.suptitle("Qué recibe el hijo y cómo cambia con la práctica",x=.04,y=.96,ha="left",fontsize=17,weight="bold")
    colors=("#375366","#a7481e","#0b807d","#8058a0")
    styles=("-","-","--",":")
    for j,ax in enumerate(axes):
        for i,name in enumerate(CHANNEL_NAMES):
            y=curves[:,j,i].mean(0)
            ax.plot(CUTS,y,marker=["o","s","^","D"][i],ms=4.7,ls=styles[i],c=colors[i],lw=1.7,label=name)
        ax.set_title(("Arena familiar · recolector","Otra regla · flechas rotadas")[j],loc="left",fontsize=12)
        ax.set_xticks(CUTS)
        ax.set_xlabel("Partidas practicadas por el hijo")
        ax.set_ylim(-3,103)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Puntuación (0–100)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.5,.045))
    fig.savefig(OUT/"transmision.png",dpi=155,metadata={"Software":"TT1 8.3"})
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.5,4.6))
    fig.subplots_adjust(left=.33,right=.94,bottom=.23,top=.76)
    fig.suptitle("¿Qué parte de la diferencia entre linajes pasa por cada alelo?",x=.035,y=.96,ha="left",fontsize=15,weight="bold")
    fig.text(.035,.82,"Diferencias emparejadas entre selección por tasa y selección por curva con rivales recientes.",fontsize=10)
    ax.axvline(0,color="#5a626b")
    ax.axvline(1,color="#708294",linestyle=":",linewidth=1)
    for i,name in enumerate(PRIMARY[:3]):
        v=primary[name]
        low,high=v["ci"]
        ax.errorbar(v["mean"],i,xerr=[[v["mean"]-low],[high-v["mean"]]],fmt="o",color="#137975",capsize=5,ms=7)
    ax.set_yticks(range(3),LABEL[:3])
    ax.set_ylim(2.6,-.6)
    ax.set_xlabel("Cambio en el área de aprendizaje (puntos)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:n(v,2).rstrip("0").rstrip(",")))
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.grid(axis="x",alpha=.14)
    fig.text(.035,.045,"16 genealogías emparejadas · intervalos simultáneos del 95 % · línea punteada en el umbral de +1 punto",fontsize=9)
    fig.savefig(OUT/"alelos.png",dpi=155,metadata={"Software":"TT1 8.3"})
    plt.close(fig)


def effects_table(primary,first,last):
    rows=["| Contraste | Efecto medio | IC simultáneo del 95 % | Panel A | Panel B | Positivas / 16 | Criterio |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for i in range(first,last):
        v=primary[PRIMARY[i]]
        rows.append(f"| {LABEL[i]} ({UNIT[i]}) | {sign(v['mean'])} | {ci(v)} | {sign(v['panels'][0])} | {sign(v['panels'][1])} | {v['positive']} | {'Cumple' if v['passed'] else 'Pendiente'} |")
    return rows


def build(data,audit,extra):
    pr=data["primary"]
    f,e,c=(np.asarray(data[k]) for k in ("genetic","evolvability","channels"))
    g,mem=audit["genes"],audit["canales"]
    a,b,h=[pr[x] for x in PRIMARY[:3]]
    passing=[LABEL[i] for i,name in enumerate(PRIMARY) if pr[name]["passed"]]
    diagnostic=["## Diagnóstico adicional de transferencia","",
                "Tras observar el cambio de signo entre juegos, se comparó cada paquete parcial con el nacimiento limpio en ambos juegos. Se conservan las 16 diferencias por réplica y se corrigen juntos los cuatro intervalos. Estos contrastes son exploratorios.","",
                "| Paquete frente al hijo limpio | Regla | Diferencia de área | IC simultáneo del 95 % |",
                "|---|---|---:|---:|"]
    for j,row in enumerate(extra["contrasts"]):
        diagnostic.append(f"| {CHANNEL_NAMES[2+j%2]} | {('Arena familiar','Flechas rotadas')[j//2]} | {sign(row['mean'])} | {ci(row)} |")
    diagnostic+=["","Se leyeron los cuerpos congelados al llegar y al terminar, presentándoles las cuatro orientaciones de flecha con igual peso. La probabilidad de escoger la acción correcta es la que asigna la política a la respuesta del juego. La entropía mide cuán repartidas están las cuatro acciones, desde 0 hasta 2 bits.","",
                 "| Canal | Probabilidad correcta al llegar | Entropía al llegar | Probabilidad correcta a 96 | Entropía a 96 |",
                 "|---|---:|---:|---:|---:|"]
    glyph=np.asarray(extra["probes"]).mean(0)
    for j,name in enumerate(CHANNEL_NAMES):
        diagnostic.append(f"| {name} | {n(glyph[0,j,0])} % | {n(glyph[0,j,1])} | {n(glyph[1,j,0])} % | {n(glyph[1,j,1])} |")
    diagnostic+=["",f"La rama seleccionada empezó asignando {n(glyph[0,2,0])} % de probabilidad a la acción correcta, frente al 25 % del hijo limpio. A las 96 partidas concentraba en promedio {n(glyph[1,2,2])} % en su acción preferida, mientras asignaba {n(glyph[1,2,0])} % a la correcta. El cuerpo completo también empezó con preferencias fuertes y alcanzó {n(glyph[1,1,0])} % de probabilidad correcta. La confianza inicial por sí sola deja sin explicar esa diferencia de adaptación. [Datos adicionales y sondas](artifacts/diagnostico_adicional.json)",""]
    text=["# 8.3 · Qué hereda un aprendiz y qué producen sus mutaciones","",
          f"La misma rama parental de 128 bytes dio al hijo una ventaja inmediata en la arena familiar y dificultó el aprendizaje de las flechas rotadas. Tras 96 partidas de flechas, el hijo con la rama elegida puntuó {n(c[:,:,1,2,2].mean())}, el de nacimiento limpio {n(c[:,:,1,0,2].mean())} y el que heredó el cuerpo completo {n(c[:,:,1,1,2].mean())}. La comparación registrada entre elegir la rama y sortear una del mismo tamaño quedó inconclusa.","",
          f"En mundos nuevos, los descendientes elegidos por tasa obtuvieron {sign(a['mean'])} puntos de área frente a los de selección por curva con rivales recientes. La intervención sobre gemelos del mismo genoma asignó {sign(b['mean'])} puntos de esa diferencia a la tasa y {sign(h['mean'])} al margen de reactivación. Se evaluaron los 768 miembros G3 de los tres regímenes incluidos, de ambos lados de las 16 réplicas de 8.2.",
          "", "Los intervalos primarios tienen cobertura simultánea del 95 % dentro de cada familia de tres contrastes. Los paneles reúnen ocho réplicas cada uno. Los demás intervalos son nominales del 95 %. Cada réplica conserva juntos hermanos, mundos y regímenes.",
          "", "## Tasa, margen y aprendizaje desde cero","",*effects_table(pr,0,3),"",
          "![Aporte de ambos alelos al área de aprendizaje](artifacts/alelos.png)","",
          "| Genomas G3 | Fundador común | Sólo tasa tardía | Sólo margen tardío | Ambos tardíos | Interacción | Retención con ambos |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for j,name in enumerate(NAMES):
        df=f[:,j,: ,0]
        text.append("| "+name+" | "+" | ".join(n(v) for v in df.mean(0))+" | "+fmt(interval(contribution(df)[:,3]))+" | "+n(f[:,j,3,5].mean())+" |")
    text+=["","| Genoma G3 completo | Al nacer | Área de las primeras 24 partidas | Peor de los seis rivales | Partidas hasta criterio | Adquisiciones que llegan |",
           "|---|---:|---:|---:|---:|---:|"]
    low=np.asarray(audit["area_by_opponent"])[:,:,3].min(-1).mean(0)
    for j,name in enumerate(NAMES):
        metrics=f[:,j,3].mean(0)
        text.append(f"| {name} | {n(metrics[2])} | {n(metrics[3])} | {n(low[j])} | {n(metrics[6])} | {n(metrics[7])} % |")
    text+=["","El fundador común expresa tasa 0,90 y margen 1. La intervención recíproca implanta en ese fundador uno o ambos alelos tardíos. Con los otros 62 loci constantes, las dos direcciones producen el mismo vector y comparten trayectoria al igualar el nacimiento. La interacción cuantifica cuánto cambia el aporte de un alelo al modificar el otro. La atribución promedia los dos órdenes de sustitución, por lo que sus dos términos suman exactamente la diferencia total.","",
           "## Evolvabilidad de los genomas que dejaron descendencia","",*effects_table(pr,3,6),"",
           "| Selección y época | Variantes viables | Ganancia positiva | Ganancia validada en otros mundos | Diversidad de acciones | Diferencia de uso de segunda rama | Área del progenitor |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for j,label in enumerate(NAMES):
        for t,epoch in enumerate(("G0","G3")):
            vals=e[:,j,t].mean(0)
            text.append(f"| {label}, {epoch} | {n(vals[0])} % | {n(vals[1])} | {sign(vals[4])} | {n(vals[2])} | {n(vals[3])} pp | {n(vals[5])} |")
    text+=["",f"Se reconstruyeron {k(g['paired_ancestors'])} parejas G0–G3 por pedigrí. Cada par recibió seis perturbaciones idénticas en ambos extremos ({k(g['mutations'])} variantes, contando cada aplicación). La viabilidad exige área ≥55 y retención ≥50. La ganancia positiva asigna cero a una variante que empeora. Seleccionar el signo y medir la ganancia en la misma simulación puede elevar esta media. La columna validada intercambia los dos pares de mundos para seleccionar y medir por separado.",
           "","La diversidad de acciones es la distancia de variación total media entre pares de mutantes, en una escala de 0 a 100. Se puntúan sus políticas residentes sobre las mismas observaciones públicas, con sus propias rutas. La diversidad de rutas compara la ocupación de la segunda rama más usada. La prueba conjunta de mejor evolvabilidad en reciente "+("cumplió los tres criterios." if data["evolvability_pass"] else "quedó abierta con estos linajes, escala de perturbación y umbrales."),
           "", "## Transmisión del estado aprendido","",*effects_table(pr,6,9),"",
           "![Curvas de aprendizaje tras los cuatro canales de transmisión](artifacts/transmision.png)","",
           "| Experiencia del hijo | Paquete | Al llegar | Área hasta 96 partidas | A las 96 partidas |", "|---|---|---:|---:|---:|"]
    for t,task in enumerate(("Arena familiar","Flechas rotadas")):
        for i,name in enumerate(CHANNEL_NAMES):
            vals=c[:,:,t,i].mean((0,1))
            text.append("| "+task+" | "+name+" | "+" | ".join(n(v) for v in vals)+" |")
    text+=["",f"Los {mem['donors']} padres habían jugado 480 partidas. Cada hijo recibió el mismo genoma que su padre. El canal limpio transmitió cero bytes somáticos. Ambas ramas parciales transmitieron 128 bytes. La copia completa transmitió una media de {k(round(mem['full_bytes']/mem['donors']))} bytes de estado serializado en JSON e incluyó el reloj de desarrollo. Los paquetes de rama usan el formato binario de 16 pesos. Cada actor utilizó 32 coeficientes de cabeza por decisión.",
           "",f"Elegir por puntuación de desarrollo y sortear una rama dieron la misma fuente en {mem['same_choice']} de {mem['donors']} padres. Había una sola opción en {mem['only_one']}, y {mem['different_payloads']} ofrecían al menos dos cargas distintas. Todos los padres permanecieron en el análisis. El selector sólo recibió partidas contra el recolector. Las flechas se midieron con el banco público de cinco niveles de rival, puntuando los mismos episodios a cada nivel. Una puntuación alta al llegar mide la conducta transferida inmediatamente. El área incluye el coste o beneficio de adaptar después esa conducta.",
           "", "## Alcance y decisión","",
           ("Cumplieron su criterio registrado "+", ".join(passing)+"." if passing else "Ninguno de los nueve contrastes primarios cumplió su criterio registrado."),
           "", "La prueba genética reutiliza genealogías de 8.2 y cambia mundos y sorteos del juez. Permite atribución causal a estos dos alelos bajo este controlador. La evolución de mejores variantes se evalúa por separado, en el vecindario local de los antepasados supervivientes. En el canal somático, memoria, edad y estado del aprendizaje viajan juntos. El efecto del paquete completo por sí solo deja abierta la contribución de cada componente.",
           "", "## Coste y reproducibilidad","",
           f"Se simularon {k(g['lives'])} vidas físicas de 480 partidas para {k(g['logical_lives'])} trayectorias lógicas de los dos diseños genéticos. Se ejecutaron {k(g['practice_games'])} partidas de práctica, {k(g['exam_games'])} exámenes y {k(g['scouts'])} observaciones auxiliares de ocho pasos. Los descriptores usaron otras {k(g['probe_games'])} partidas de referencia y el mismo número de observaciones auxiliares.",
           "",f"Los canales sumaron {k(mem['lives'])} vidas de 96 partidas, {k(mem['practice_games'])} partidas de práctica, {k(mem['exam_episodes'])} exposiciones de examen y {k(mem['calibration_games'])} partidas de selección de ramas. Las vidas de arena de este ensayo añaden {k(mem['donors']*(96+5*16))} observaciones auxiliares de ocho pasos compartidas por los cuatro brazos. Cada partida de flechas produce cinco puntuaciones de examen con las mismas acciones.",
           "",f"La auditoría reconstruyó {k(g['states'])} estados de fin de bloque, sus enlaces y las puntuaciones a partir de los resultados por partida. Registró {k(g['legal'])} oportunidades de reactivar y {k(g['wakes'])} reactivaciones en las vidas genéticas. Volvió a arbitrar una partida de práctica de cada individuo por bloque y reprodujo un bloque genético y dos vidas cuádruples de transmisión desde sus estados iniciales. Se ejecutaron siete pruebas automatizadas. El entorno Mamba usó el simulador vectorizado en 16 procesos de CPU.",
           "", "[Protocolo registrado](PROTOCOLO.md) · [Resultados de las 16 réplicas](artifacts/resultados.json) · [Auditoría](artifacts/auditoria.json) · [Reproducción](README.md)",""]
    pos=text.index("## Alcance y decisión")
    text[pos:pos]=diagnostic
    pos=text.index("## Coste y reproducibilidad")
    text[pos:pos]=["Haría una 8.3-R1 pública para probar cuándo expresar una rama heredada. Compararía tres gemelos con los mismos 128 bytes y la misma edad inicial. Uno activaría la rama de inmediato, otro podría atenuarla usando sólo ejemplos de soporte y el tercero partiría con la rama desactivada. Se medirían por separado la ventaja inmediata en la arena y el aprendizaje en flechas. Un segundo contraste entre pesos desplegados y cuerpo completo ayudaría a identificar qué componentes permiten recuperarse del sesgo inicial. La confirmación reservada de 8.4 requiere un protocolo independiente.",""]
    wall=sum(load_json(OUT/(name+"_tiempo.json"))["wall_s"] for name in ("genes","canales"))
    text[-2:-2]=[f"Ambas campañas emplearon {n(wall/60,1)} minutos de pared. Los bloques con recibo acumularon {n((g['cpu_s']+mem['cpu_s'])/3600)} horas de CPU. Ese contador cubre la simulación con recibo. El pico registrado por proceso fue de {n(max(g['peak_mib'],mem['peak_mib']),0)} MiB.",""]
    return text


def manifest():
    paths=[p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py",".md",".sh")]
    paths.extend(p for p in OUT.rglob("*") if p.is_file() and p.suffix in (".gz",".json",".png") and p.name!="cierre.json")
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(paths)}


def report():
    result=load_json(OUT/"resultados.json")
    audit=load_json(OUT/"auditoria.json")
    assert audit["source"]==sha(OUT/"resultados.json") and audit["verified"]
    curves=curve_bank()
    figures(curves,result["primary"])
    atomic_text(HERE/"RESULTS.md","\n".join(build(result,audit,diagnose())))
    commit(OUT/"cierre.json",dict(previous=sha(PREV/"artifacts/cierre.json"),files=manifest()))


def verify():
    from report82 import verify as prev
    prev()
    closure=load_json(OUT/"cierre.json")
    if closure["previous"]!=sha(PREV/"artifacts/cierre.json") or closure["files"]!=manifest():
        raise ValueError("los artefactos difieren del cierre de 8.3")
    print("Cierre 8.3 ·",len(closure["files"]),"archivos verificados",flush=True)
