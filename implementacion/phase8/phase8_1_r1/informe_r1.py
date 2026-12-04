"""Informe reproducible de la medición pública de fiabilidad."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from base72 import atomic_text, load_json, sha
from diseno81 import BANKS, RUNS, commit
from diseno_r1 import HERE, OUT, STAGES
from fiabilidad_r1 import RECIPES

NAMES = {"corta2":"Un orden · 2", "fijo4":"Orden fijo · 4", "equilibrado4":"Alternar · 4",
         "cruzado4":"Cruzar · 4", "fijo8":"Orden fijo · 8", "equilibrado8":"Alternar · 8",
         "cruzado16":"Cruzar · 16"}
STAGE_NAMES = {"desarrollo":"Desarrollo","confirmacion":"Confirmación"}
COLOR = {"desarrollo":"#98641d","confirmacion":"#006c76"}


def n(value,decimals=2):
    return f"{value:.{decimals}f}".replace(".",",").replace("-","−")


def integer(value):
    return f"{int(value):,}".replace(","," ")


def signed(value):
    return ("+" if value>0 else "")+n(value)


def interval(metric):
    return "["+n(metric["ci"][0])+" a "+n(metric["ci"][1])+"]"


def draw(stages):
    fig,axes = plt.subplots(1,2,figsize=(13.1,5.35),gridspec_kw={"width_ratios":[1.18,1.]})
    fig.subplots_adjust(left=.115,right=.976,bottom=.215,top=.82,wspace=.43)
    fig.suptitle("¿Vuelven a destacar los mismos genomas en mapas nuevos?",x=.05,y=.97,
                 ha="left",fontweight="bold",fontsize=17,color="#152d38")
    ax = axes[0]
    for j,stage in enumerate(STAGES):
        y = np.arange(len(RECIPES))+(j-.5)*.26
        values = [stages[stage]["3"]["recipes"][r]["rho"] for r in RECIPES]
        means = np.array([v["mean"] for v in values])
        cis = np.array([v["ci"] for v in values])
        ax.errorbar(means,y,xerr=np.array([means-cis[:,0],cis[:,1]-means]),fmt=("s","o")[j],
                    ms=6,capsize=3,elinewidth=1.5,color=COLOR[stage],label=STAGE_NAMES[stage])
    ax.set_yticks(range(len(RECIPES)),labels=list(NAMES.values()))
    ax.invert_yaxis()
    ax.axvline(.5,ls="--",lw=1.3,c="#565d66",label="Umbral 0,50")
    ax.set_xlim(-.68,.9)
    ax.set_title("Concordancia por diseño y presupuesto",loc="left",fontsize=12,pad=13)
    ax.legend(loc="upper left",bbox_to_anchor=(.01,-.17),ncol=3,frameon=False,fontsize=8.5)
    ax = axes[1]
    chosen = stages["confirmacion"]["3"]["recipes"]["cruzado16"]
    names = ("Ambos bancos","Flechas","MorphoArena")
    for y,(metric,c) in enumerate(zip(("rho","rho_flechas","rho_morpho"),("#334450","#17668e","#9a4f31"),strict=True)):
        vs = np.array(chosen[metric]["runs"])
        ax.scatter(vs,y+np.linspace(-.17,.17,len(vs)),color=c,s=28,alpha=.62,linewidths=0)
        ax.scatter(chosen[metric]["mean"],y,color=c,marker="D",s=76,edgecolors="white",linewidths=.9,zorder=3)
    ax.set_yticks(range(3),labels=names)
    ax.set_ylim(2.6,-.65)
    ax.set_xlim(-.85,1.)
    ax.set_xticks([-.8,-.6,-.4,-.2,0,.2,.4,.6,.8,1])
    ax.set_title("16 vidas en la confirmación",loc="left",fontsize=12,pad=13)
    ax.text(.01,-.19,"Punto  ·  genealogía       Rombo  ·  media de seis",transform=ax.transAxes,
            fontsize=9,color="#354955")
    for ax in axes:
        ax.axvline(0,lw=.9,c="#a2a9ac",zorder=0)
        ax.grid(axis="x",color="#dce1e2",alpha=.8,lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b6bdbf")
        ax.tick_params(axis="y",length=0,pad=7)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:n(x,1)))
        ax.set_xlabel("Correlación de Spearman",labelpad=7)
    fig.savefig(OUT/"fiabilidad.png",dpi=170,facecolor="white",metadata={"Software":"TT1 · 8.1-R1"})
    plt.close(fig)


def write_results(stages,choice,verdict,audit):
    recipe = choice["recipe"]
    focal = stages["confirmacion"]["3"]["recipes"]
    before = stages["desarrollo"]["3"]["recipes"]
    selected,short = focal[recipe],focal["corta2"]
    g0 = stages["confirmacion"]["0"]["recipes"][recipe]
    qualified = verdict["repeat_evolution"]
    parents = round(2*len(RUNS)*selected["padres"]["mean"])
    met = sum(verdict["checks"].values())
    lines = ["# 8.1-R1 · Fiabilidad de la selección de padres","",
        f"En los mapas de confirmación, pasar de 2 a {choice['lives']} vidas por genoma elevó la correlación media de "
        f"{n(short['rho']['mean'])} a **{n(selected['rho']['mean'])}** entre las clasificaciones de los ocho candidatos de G3. "
        f"Coincidieron **{parents} de 12** plazas de progenitor. Se cumplieron {met} de 5 criterios registrados. "
        +("Se abrió la competición pública." if qualified else "R1 cierra con este diagnóstico. La nueva competición evolutiva queda pendiente."),"",
        "La pregunta surge de 8.1. Seleccionar por toda la curva había dado −1,10 puntos frente a seleccionar por victoria final en el cambio de la población entre G0 y G3. La ordenación en selección y en el exterior había correlacionado 0,03. Aquí volvimos a hacer nacer los ocho genomas de G3 de cada una de las seis genealogías seleccionadas por curva, y sus ocho fundadores de G0 como referencia. El contraste estima si se puede identificar a los mismos padres al repetir la evaluación. El efecto sobre futuros descendientes requiere una competición entre generaciones. [8.1](../phase8_1/RESULTS.md) · [Protocolo de R1](PROTOCOLO.md)","",
        "## La decisión en mapas independientes","",
        "Cada banco pesó la mitad. En la receta de 16 vidas cada genoma practicó los dos órdenes de las primeras habilidades en los mismos cuatro mapas por banco. Se mantuvieron los retornos, las semillas de nacimiento, las consignas y las llaves del actor y rival dentro de cada par de órdenes. Cada vida empezó desde el genoma con el cuerpo y la memoria reiniciados. Los paneles de desarrollo y confirmación usaron cuatro conjuntos disjuntos de mundos.","",
        "| Criterio registrado en G3 | Umbral | Observado en confirmación | Cumplido |",
        "|---|---:|---:|:---:|"]
    for label,test,val,k in [
        ("Concordancia de los ocho candidatos","≥ 0,50",n(selected["rho"]["mean"],3),"concordancia"),
        ("Límite inferior del IC exploratorio del 95 % de la concordancia","> 0",n(selected["rho"]["ci"][0],3),"intervalo"),
        ("Ganancia de concordancia frente a dos vidas","≥ 0,10",signed(selected["delta"]["mean"]),"mejora"),
        ("Coincidencia de dos padres entre paneles","≥ 6/12",f"{parents}/12","padres"),
        ("Ventaja de los padres en el panel contrario, puntos de área","> 0",signed(selected["ganancia"]["mean"]),"utilidad")]:
        lines.append(f"| {label} | {test} | {val} | {'Sí' if verdict['checks'][k] else 'Pendiente'} |")
    lines += ["",
        f"En desarrollo, alternar los órdenes en 4 u 8 vidas y cruzarlos en 16 quedaron por debajo de los requisitos de elección. Se aplicó la regla prevista de usar el presupuesto máximo. Su correlación de desarrollo fue {n(before[recipe]['rho']['mean'])} y la de dos vidas fue {n(before['corta2']['rho']['mean'])}. En confirmación la diferencia emparejada fue {signed(selected['delta']['mean'])}, IC {interval(selected['delta'])}, favorable en {selected['delta']['positives']} de 6 genealogías. La correlación absoluta tuvo IC {interval(selected['rho'])}. La mejora cambió de signo entre desarrollo y confirmación. [Elección previa](artifacts/eleccion.json) · [Decisión registrada](artifacts/decision.json)","",
        f"Los padres elegidos obtuvieron {signed(selected['ganancia']['mean'])} puntos de área frente a la media de los ocho candidatos de su genealogía al evaluarlos en el panel contrario, IC {interval(selected['ganancia'])}. Se invirtió la dirección de la comparación y se promediaron ambas. "
        f"Dos sorteos uniformes de dos individuos entre ocho compartirían en promedio 3 de 12 plazas en seis genealogías. En confirmación hubo {parents} coincidencias y el mismo campeón en {round(selected['campeon']['mean']*len(RUNS))} de las seis. Todos los candidatos de los dos paneles cumplieron los mínimos de retención con el presupuesto completo. El orden por área distinguió a los candidatos en las seis genealogías.","",
        "![Concordancia entre paneles para los siete diseños y dispersión por banco en las seis genealogías](artifacts/fiabilidad.png)","",
        "Las barras horizontales dan intervalos t exploratorios del 95 % entre seis genealogías. La línea discontinua marca el umbral de correlación de la receta elegida. Cada punto del segundo panel corresponde a la ordenación de ocho genomas.","",
        "## Qué aportó cada presupuesto","",
        "| Vidas y diseño | ρ desarrollo | ρ confirmación | Δρ frente a 2 en confirmación | Coincidencia de padres | Ventaja exterior de padres |",
        "|---|---:|---:|---:|---:|---:|"]
    for name in RECIPES:
        s = focal[name]
        lines.append(f"| {NAMES[name]} | {n(before[name]['rho']['mean'])} | {n(s['rho']['mean'])} | "
                     f"{signed(s['delta']['mean'])} | {n(100*s['padres']['mean'],1)} % | {signed(s['ganancia']['mean'])} |")
    lines += ["",
        "«Alternar» reparte ambos órdenes entre mapas distintos. «Cruzar» juega ambos órdenes en cada mapa. Cada asignación distinta contribuyó una vez al promedio de su genealogía. Las recetas reutilizan las partidas de cada panel. Los intervalos y las decisiones usan seis réplicas independientes.",""]
    equal = stages["confirmacion"]["3"]["equal_cost"]
    for k,label in [("equilibrado4_menos_fijo4","A cuatro vidas, alternar frente a fijar el orden"),
                    ("equilibrado4_menos_cruzado4","A cuatro vidas, alternar mapas frente a cruzar un mismo mapa"),
                    ("equilibrado8_menos_fijo8","A ocho vidas, alternar frente a fijar el orden")]:
        a = equal[k]
        lines.append(f"- {label} dio {signed(a['mean'])} de correlación, IC {interval(a)}.")
    lines += ["",
        f"Pasar de 2 a 16 vidas añadió 6 720 partidas de práctica por genoma y panel. Por cada mil partidas extra la ganancia media de correlación fue {n(before[recipe]['gain_per_1000_practice'],3)} en desarrollo y {n(selected['gain_per_1000_practice'],3)} en confirmación. Los controles de igual coste dejan abierta la contribución exclusiva de alternar el orden.","",
        "## Qué pasó en flechas y en MorphoArena","",
        "| Banco, G3 | ρ entre paneles con 16 vidas en desarrollo | ρ entre paneles con 16 vidas en confirmación | ρ al invertir el orden en el mismo mapa¹ | ρ al cambiar el sorteo con el mismo orden¹ |",
        "|---|---:|---:|---:|---:|"]
    for bank,display in zip(BANKS,("Flechas","MorphoArena"),strict=True):
        order = stages["confirmacion"]["3"]["order"][bank]
        lines.append(f"| {display} | {n(before[recipe]['rho_'+bank]['mean'])} | "
                     f"{n(selected['rho_'+bank]['mean'])} | {n(order['orden']['mean'])} | {n(order['sorteo']['mean'])} |")
    lines += ["",
        "¹ Las dos últimas columnas comparan una vida por candidato en los paneles de confirmación. Cambiar el sorteo cambia conjuntamente el mapa, el azar de las acciones y la semilla natal. La inversión del orden dentro del mismo mapa conserva esas direcciones de azar.","",
        f"En flechas, acumular vidas produjo una concordancia de {n(selected['rho_flechas']['mean'])} en confirmación. En MorphoArena la media quedó en {n(selected['rho_morpho']['mean'])} y las seis correlaciones variaron de {n(min(selected['rho_morpho']['runs']))} a {n(max(selected['rho_morpho']['runs']))}. La evidencia corresponde a la fiabilidad relativa de los genomas dentro de estos dos bancos. Los organismos sí practicaron y actualizaron sus pesos durante cada vida.","",
        f"En G0, donde inicialmente sólo variaba el gen de la tasa de aprendizaje, la correlación de confirmación con la misma receta completa fue {n(g0['rho']['mean'])}, IC {interval(g0['rho'])}. R1 evalúa poblaciones ya observadas en una fase pública y sólo dos loci variables. La generalización a genomas nuevos y a juegos retenidos sigue abierta.","",
        "## Las seis genealogías de confirmación","",
        "| Genealogía | ρ con 2 vidas | ρ con 16 vidas | ρ flechas con 16 | ρ MorphoArena con 16 | Padres repetidos de 2 | Ventaja exterior, puntos |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in RUNS:
        lines.append(f"| {r+1} | {n(short['rho']['runs'][r])} | {n(selected['rho']['runs'][r])} | "
                     f"{n(selected['rho_flechas']['runs'][r])} | {n(selected['rho_morpho']['runs'][r])} | "
                     f"{round(selected['padres']['runs'][r]*2)} | {signed(selected['ganancia']['runs'][r])} |")
    lines += ["","## Coste y comprobación","",
        "| Etapa | Vidas | Partidas de práctica | Partidas de examen | Pasos auxiliares del lector de arena | CPU de los bloques, min |",
        "|---|---:|---:|---:|---:|---:|"]
    for stage in STAGES:
        a = audit["counts"][stage]
        lines.append(f"| {STAGE_NAMES[stage]} | {integer(a['lives'])} | {integer(a['practice'])} | "
                     f"{integer(a['exam_games'])} | {integer(a['scout_steps'])} | {n(a['cpu']/60,1)} |")
    total = lambda k:sum(a[k] for a in audit["counts"].values())
    wall = load_json(OUT/"confirmacion_tiempo.json")
    lines += ["",
        f"Se ejecutaron {integer(total('lives'))} vidas. Las cinco precisiones de rival en flechas comparten una trayectoria por partida. Las {integer(total('extra_payoffs'))} puntuaciones adicionales se contaron aparte. El entorno Mamba de TT1 usó el simulador vectorizado en CPU con {wall['workers']} trabajadores. La confirmación tardó {n(wall['wall_s'],1)} segundos de pared. El máximo residente por trabajador fue {n(max(a['rss_max'] for a in audit['counts'].values()),1)} MiB. La CPU registrada corresponde a los bloques comprometidos. La primera ejecución se interrumpió al detectar una discrepancia entre edad y mapa en los bloques invertidos. Se conservaron los 96 lotes válidos que empezaban por A. En desarrollo sólo quedó registrado el tiempo de pared de la reanudación. [Corrección y trazabilidad](INCIDENCIA.md)","",
        f"La auditoría recalculó los marcadores por asiento y rival, las áreas, los padres y su utilidad a partir de las partidas. Verificó {integer(total('states'))} estados, {integer(sum(audit['rankings'].values()))} comparaciones de clasificaciones y cuatro restauraciones exactas del segundo bloque de una vida que empezó por B. Los cuatro paneles tienen conjuntos disjuntos de llaves exógenas de partida y nacimiento. [Auditoría](artifacts/auditoria.json) · [Datos de desarrollo](artifacts/desarrollo_resultado.json) · [Datos de confirmación](artifacts/confirmacion_resultado.json)","",
        "## Decisión de investigación","",
        "R1 aporta una señal de selección reproducible en flechas en la confirmación y localiza la mayor incertidumbre en MorphoArena. El próximo ensayo que propondría es un diagnóstico público de arena con los mismos genomas. Se mediría la clasificación por separado en patrulla norte, patrulla sur y recolección, y se cruzarían mapas con semillas de nacimiento y de acción independientes. Así se puede distinguir una especialización reproducible por tarea de una inversión de puestos al cambiar el sorteo. Con esa evidencia se podría decidir entre seleccionar por perfiles de habilidades o mejorar la precisión de la evaluación. La coevolución 8.2 y la reserva final M8 siguen pendientes.",""]
    if qualified:
        comp = load_json(OUT/"competicion/resultado.json")
        lines.extend(["El contraste evolutivo exterior curva frente a terminal fue "+signed(comp["contrasts"]["terminal"]["mean"])+
                      " puntos. [Resultado de la competición](artifacts/competicion/resultado.json)",""])
    atomic_text(HERE/"RESULTS.md","\n".join(lines))


def manifest():
    sources = [p for p in HERE.iterdir() if p.is_file() and p.suffix in (".md",".py",".sh")]
    sources.extend((HERE/"registro_tecnico").iterdir())
    results = [p for p in OUT.rglob("*") if p.is_file() and p.name!="cierre.json" and p.suffix in (".gz",".json",".png")]
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(sources+results)}


def report():
    audit = load_json(OUT/"auditoria.json")
    choice = load_json(OUT/"eleccion.json")
    verdict = load_json(OUT/"decision.json")
    if not audit["verified"] or audit["decision"]!=sha(OUT/"decision.json"):
        raise ValueError("la auditoría no corresponde a esta decisión")
    stages = {k:load_json(OUT/(k+"_resultado.json"))["cohorts"] for k in STAGES}
    draw(stages)
    write_results(stages,choice,verdict,audit)
    commit(OUT/"cierre.json",dict(predecessor=sha(HERE.parent/"phase8_1/artifacts/cierre.json"),files=manifest()))


def verify():
    from informe81 import verify as preceding
    preceding()
    closure = load_json(OUT/"cierre.json")
    assert closure["predecessor"]==sha(HERE.parent/"phase8_1/artifacts/cierre.json")
    if closure["files"]!=manifest():
        raise ValueError("el manifiesto no coincide con las fuentes o los resultados")
    print(f"Cierre 8.1-R1 · {len(closure['files'])} archivos verificados",flush=True)
