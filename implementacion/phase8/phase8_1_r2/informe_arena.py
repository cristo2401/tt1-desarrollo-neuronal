"""Informe público y figura de 8.1-R2 a partir de resultados firmados."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from base72 import atomic_text, load_json, sha
from diseno81 import RUNS, commit
from diseno_arena import HERE, OUT, PANEL_REPS, PREV

LABELS={"mapa":"Mapas de práctica","acciones":"Acciones de práctica","nacimiento":"Nacimiento","examen":"Examen congelado"}
METHODS={"global":"Área del currículo","igual":"Tres habilidades con igual peso","perfil":"Pareja por perfil"}
SKILLS={"norte":"Patrulla norte","sur":"Patrulla sur","recoleccion":"Recolección"}


def n(v,d=2):
    return f"{v:.{d}f}".replace(".",",").replace("-","−")


def k(v):
    return f"{int(v):,}".replace(","," ")


def sign(v):
    return ("+" if v>0 else "")+n(v)


def ci(v):
    return "["+n(v["ci"][0])+" a "+n(v["ci"][1])+"]"


def draw(diag,d):
    fig,axes=plt.subplots(1,2,figsize=(13.1,5.0),gridspec_kw={"width_ratios":[1.03,1]})
    fig.subplots_adjust(left=.17,right=.97,bottom=.24,top=.79,wspace=.54)
    fig.suptitle("Qué altera la selección en MorphoArena",x=.055,y=.97,ha="left",
                 color="#17343f",fontsize=19,fontweight="bold")
    ax=axes[0]
    items=list(LABELS)
    y=np.arange(len(items))
    for i,(stage,stats,color,marker) in enumerate((
        ("Diagnóstico",diag["estimaciones"],"#986120","s"),("Confirmación",d["fuentes"],"#006c73","o"))):
        series=[stats[t+"_relativo"] for t in items]
        values=np.array([s["mean"] for s in series])
        ranges=np.array([s["ci"] for s in series])
        ax.errorbar(values,y+(i-.5)*.22,xerr=np.array([values-ranges[:,0],ranges[:,1]-values]),
                    fmt=marker,ms=6,elinewidth=1.4,capsize=3,color=color,label=stage)
    ax.set_yticks(y,labels=[LABELS[t] for t in items])
    ax.invert_yaxis()
    ax.set_xlim(-.28,8.4)
    ax.set_xlabel("Cambio de ventaja relativa (puntos de área)")
    ax.set_title("Cambiar una sola fuente de azar",loc="left",fontsize=12,pad=12)
    ax.legend(loc="upper left",bbox_to_anchor=(0,-.22),frameon=False,ncols=2,fontsize=9)
    ax=axes[1]
    res=d["sensibilidad"]
    for y,(label,color) in enumerate((("distancia_tipica","#a74e37"),("mde8","#407992"),("mde4","#1b6271"))):
        item=res[label]
        ax.scatter(item["runs"],y+np.linspace(-.13,.13,len(RUNS)),c=color,s=26,alpha=.63,linewidths=0)
        ax.scatter(item["mean"],y,c=color,s=70,marker="D",edgecolors="white",linewidths=.8,zorder=3)
    ax.set_yticks([0,1,2],labels=["Distancia observada","Detectable · 8 bloques","Detectable · 4 bloques"])
    ax.set_ylim(2.45,-.50)
    ax.set_xlim(0,max(res["mde4"]["runs"])*1.12)
    ax.set_xlabel("Diferencia entre dos genomas (puntos de área)")
    ax.set_title("Separación y potencia del ensayo",loc="left",fontsize=12,pad=12)
    ax.text(.02,-.24,"Punto  ·  genealogía       Rombo  ·  media de seis",transform=ax.transAxes,
            fontsize=9,color="#354952")
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9ba8ac")
        ax.tick_params(axis="y",length=0,pad=6)
        ax.grid(axis="x",color="#d7dfe0",lw=.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:n(x,0)))
    fig.savefig(OUT/"diagnostico_arena.png",dpi=165,facecolor="white",metadata={"Software":"TT1 · 8.1-R2"})
    plt.close(fig)


def write(diag,d,a,archive,budgets):
    s,eff,precision=d["estimaciones"],d["fuentes"],d["sensibilidad"]
    control=d["fundador"]
    historic=archive["stages"]
    differences=d["contrastes_fuente"]["acciones"]
    picked_global=round(12*s["coincidencia_global"]["mean"])
    picked_profile=round(12*s["coincidencia_perfil"]["mean"])
    paragraphs=[
        "# 8.1-R2 · Qué altera la selección de progenitores en MorphoArena","",
        f"**El fundador ganó {n(control['diferencia']['mean'])} puntos de área al practicar frente a su gemelo congelado.** "
        f"Entre los ocho genomas G3 de cada genealogía, la distancia típica entre dos candidatos fue {n(precision['distancia_tipica']['mean'])} puntos. "
        f"La correlación entre clasificaciones en los dos paneles de mapas nuevos fue {n(s['rho_global']['mean'])}, IC exploratorio del 95 % {ci(s['rho_global'])}. "
        f"Se repitieron {picked_global} de 12 plazas de progenitor con el área del currículo y {picked_profile} con selección por perfil. "
        "La revisión cierra con el diagnóstico de resolución. La nueva competición entre generaciones queda pendiente. [Protocolo previo](PROTOCOLO.md) · [Resultado firmado](artifacts/confirmacion_resultado.json)","",
        "![Efectos de mapas, acciones, nacimiento y examen junto a la separación detectable entre los genomas](artifacts/diagnostico_arena.png)","",
        "En cada condición se resta al área de cada genoma la media de los ocho candidatos. El eje izquierdo muestra cuánto se mueve esa ventaja al cambiar una sola fuente de azar. Las barras son intervalos t exploratorios del 95 % entre seis genealogías. A la derecha, la distancia observada es la mediana de las 28 parejas dentro de cada genealogía. Los valores detectables corresponden al 80 % de potencia para una pareja fijada.","",
        "## Las vidas de R1, releídas por habilidad","",
        "Se recuperaron 1.536 vidas de G3 y se reprodujeron las doce correlaciones globales originales de arena, una por genealogía y etapa. Las dos patrullas reciben una primera visita y un retorno. Recolección sólo aparece en el tercer bloque. El área original pesa las habilidades 40/40/20. El área con pesos iguales y la selección de una pareja por perfil permiten comprobar si ese promedio oculta especialistas. [Datos del archivo](artifacts/archivo.json)","",
        "| Ranking de los ocho candidatos | Desarrollo de R1 | Confirmación de R1 | Confirmación nueva de R2 |",
        "|---|---:|---:|---:|"]
    for key,label in (("rho_global","Área original"),("rho_igual","Media con igual peso"),
                      *[("rho_"+x,y) for x,y in SKILLS.items()],("rho_norte_primera","Primera visita norte"),
                      ("rho_norte_retorno","Retorno norte"),("rho_sur_primera","Primera visita sur"),
                      ("rho_sur_retorno","Retorno sur"),("especializacion","Especialización relativa")):
        paragraphs.append("| "+label+" | "+" | ".join(n(v[key]["mean"]) for v in
                    (historic["desarrollo"]["stats"],historic["confirmacion"]["stats"],s))+" |")
    paragraphs+=["","En R1 ningún rival mostró una clasificación positiva consistente entre las dos etapas. En la confirmación nueva mejoró la ordenación por habilidad. El aumento coincide con más trayectorias y dos lecturas de examen por fenotipo. El desglose por presupuesto figura más abajo. La posición fija de recolección impide separar completamente la habilidad de su lugar en el currículo.","",
        "## Qué cambia la práctica y qué cambia el examen","",
        "Se cruzaron mapas, azar de acciones y semilla natal a dos niveles dentro de cada bloque de semillas. Cada comparación entre celdas conserva el mismo examen, rival y orden. El factor de acciones comprende al jugador, al rival y al explorador público. Cada fenotipo también rindió dos exámenes congelados en mapas y con llaves de acción independientes. Esta comparación entre exámenes tiene una lectura por lado. Para comparar cambios en la práctica se promedian ambas lecturas.","",
        "| Fuente que cambia | Cambio relativo en diagnóstico, puntos | Cambio relativo en confirmación, puntos [IC 95 %] | Correlación entre los ocho candidatos |",
        "|---|---:|---:|---:|"]
    for key,label in LABELS.items():
        item=eff[key+"_relativo"]
        paragraphs.append(f"| {label} | {n(diag['estimaciones'][key+'_relativo']['mean'])} | {n(item['mean'])} {ci(item)} | {n(eff[key+'_rho']['mean'],3)} |")
    paragraphs+=["",
        f"El diagnóstico fijó mapas como primera fuente. En confirmación las acciones quedaron ligeramente por encima. El contraste emparejado mapas menos acciones fue {sign(differences['mean'])} puntos, IC {ci(differences)}. El orden entre ambas sigue abierto. Dentro de este factorial, los efectos sobre las ventajas relativas se repartieron en {n(100*eff['fraccion_mapa']['mean'],1)} % para mapas, {n(100*eff['fraccion_acciones']['mean'],1)} % para acciones y {n(100*eff['fraccion_mapa+acciones']['mean'],1)} % para su interacción. Son fracciones de variación **dentro de las celdas ensayadas**. El azar natal de este controlador actúa sobre su memoria interna y su inicialización de pesos es determinista. [Predicción previa](artifacts/diagnostico_resultado.json)","",
        "## ¿Sirvió elegir dos progenitores complementarios?","",
        "En cada panel se eligieron dos de ocho candidatos y se asignó cada habilidad a uno de los dos. Las asignaciones quedaron fijas antes de evaluarlas en el otro panel. Se promediaron las dos direcciones. La cobertura es el área media que consigue el progenitor asignado a cada una de las tres habilidades.","",
        "| Criterio | Cobertura exterior sobre 100 | Padres repetidos de 12 | Ventaja media de los padres sobre su población, área original |",
        "|---|---:|---:|---:|"]
    for key,label in METHODS.items():
        paragraphs.append(f"| {label} | {n(s['cobertura_'+key]['mean'])} | {round(12*s['coincidencia_'+key]['mean'])} | {sign(s['ventaja_padres_'+key]['mean'])} |")
    same=sum(set(g["parents"]["perfil"]["parents"][p])==set(g["parents"]["global"]["parents"][p])
             for g in d["corridas"] for p in (0,1))
    eligible=sum(row[-1]>=40 for g in d["corridas"] for m in g["means"] for row in m)
    paragraphs+=["",
        f"La especialización relativa, tras descontar lo bueno que es cada individuo en general y la dificultad de cada rival, correlacionó {n(s['especializacion']['mean'])} entre paneles, IC {ci(s['especializacion'])}. El protocolo pedía 0,40. El perfil eligió la misma pareja que el promedio original en {same} de las 12 selecciones. Su diferencia de cobertura fue {sign(s['perfil_menos_global']['mean'])} puntos, IC {ci(s['perfil_menos_global'])}. Se exigía una mejora de al menos un punto con límite inferior positivo y 6 de 12 plazas repetidas. Dos selecciones uniformes compartirían en promedio 3 de 12. Cumplieron el suelo de retención de 40 puntos {eligible} de 96 evaluaciones genoma/panel.","",
        f"El criterio global alcanzó {n(s['rho_global']['mean'])} de correlación frente a la meta de 0,50, con {picked_global} plazas repetidas frente a la meta de 6. La ventaja media de los padres elegidos sobre su población fue {sign(s['ventaja_padres_global']['mean'])} puntos, IC {ci(s['ventaja_padres_global'])}. El efecto de esa elección sobre los descendientes requeriría nuevas genealogías. [Decisiones por criterio](artifacts/confirmacion_resultado.json)","",
        "## Qué diferencia puede resolver la arena","",
        f"Con ocho bloques de semillas independientes por genealogía, la distancia típica observada entre parejas fue {n(precision['distancia_tipica']['mean'])} puntos. Entre primero y segundo hubo {n(precision['ventaja_primero']['mean'])} puntos en promedio. Con cuatro bloques, la diferencia típica detectable al 80 % de potencia fue {n(precision['mde4']['mean'])} puntos. Con los ocho fue {n(precision['mde8']['mean'])}. El cálculo usa variación emparejada entre bloques para una pareja fijada y supone diferencias aproximadamente normales. La selección entre 28 parejas añade incertidumbre.","",
        f"Como comprobación directa, la siguiente tabla parte de la diferencia observada en un panel y pregunta si se conservó el signo en el otro. Se incluyen ambas direcciones. Las {len(RUNS)} genealogías siguen siendo las réplicas independientes.","",
        "| Diferencia inicial en puntos | Comparaciones dirigidas | Mismo signo | Empates en destino |",
        "|---|---:|---:|---:|"]
    for i,band in enumerate(("Menos de 1","1 a menos de 3","3 a menos de 5","5 o más")):
        bins=[g["bins"][i] for g in d["corridas"]]
        total=sum(b["n"] for b in bins)
        wins=sum(b["same"] for b in bins)
        pct=n(100*wins/total,1)+" %" if total else "sin observaciones"
        paragraphs.append(f"| {band} | {total} | {wins} ({pct}) | {sum(b['tie'] for b in bins)} |")
    paragraphs+=["",
        f"El fundador plástico obtuvo {n(control['plastico']['mean'])} puntos y su gemelo congelado {n(control['congelado']['mean'])}, diferencia {sign(control['diferencia']['mean'])}, IC {ci(control['diferencia'])}. La arena distingue ese cambio amplio. Las distancias pequeñas entre candidatos quedan dentro de la incertidumbre del instrumento. Con seis genealogías y dos loci variables, el resultado deja abierta la existencia de diferencias heredables menores.","",
        "## Qué se gana con más vidas o una segunda lectura","",
        "El suplemento de igual coste toma ocho vidas por genoma y panel, cuatro sorteos y ambos órdenes, como el componente de arena de R1. Se promediaron simétricamente las selecciones posibles de celda y examen dentro de cada genealogía. Las cuatro recetas comparten datos. La decisión del protocolo usa sólo el presupuesto completo. [Registro suplementario](artifacts/registro_presupuesto.json) · [Resultados de las cuatro recetas](artifacts/presupuestos.json)","",
        "| Vidas por genoma y panel | Bancos de examen por fenotipo | Correlación global | Correlación de especialización | Ventaja del perfil frente a la media, puntos |",
        "|---:|---:|---:|---:|---:|"]
    for lives in (8,64):
        for exams in (1,2):
            b=budgets["recipes"][f"v{lives}_e{exams}"]
            paragraphs.append(f"| {lives} | {exams} | {n(b['rho_global']['mean'])} | {n(b['especializacion']['mean'])} | {sign(b['perfil_menos_global']['mean'])} |")
    paragraphs+=["","## Resultados por genealogía","",
        "| Genealogía | Correlación global | Correlación de especialización | Ventaja exterior de perfil, puntos | Diferencia detectable con cuatro bloques, puntos |",
        "|---|---:|---:|---:|---:|"]
    for r in RUNS:
        paragraphs.append(f"| {r+1} | {n(s['rho_global']['runs'][r])} | {n(s['especializacion']['runs'][r])} | {sign(s['perfil_menos_global']['runs'][r])} | {n(precision['mde4']['runs'][r])} |")
    paragraphs+=["","## Coste y verificación","",
        "| Etapa | Vidas de candidatos | Vidas de control | Partidas de práctica o exposición | Partidas de examen | Tiempo de simulación, min |",
        "|---|---:|---:|---:|---:|---:|"]
    total=lambda metric:sum(v[metric] for v in a["counts"].values())
    for name,label in zip(PANEL_REPS,("Diagnóstico","Confirmación I","Confirmación II"),strict=True):
        c=a["counts"][name]
        minutes=load_json(OUT/(name+"_tiempo.json"))["wall_s"]/60
        paragraphs.append(f"| {label} | {k(c['candidates'])} | {k(c['controls'])} | {k(c['practice'])} | {k(c['exams'])} | {n(minutes,2)} |")
    paragraphs+=["",
        f"Se ejecutaron {k(total('lives'))} vidas nuevas. De las {k(total('practice'))} partidas de práctica o exposición, {k(total('plastic_practice'))} correspondieron a organismos con aprendizaje habilitado. El presupuesto lógico imputa {k(total('scout_steps'))} pasos de observación auxiliar. El simulador comparte su ejecución cuando varios candidatos reciben el mismo sorteo. Las vidas consumieron {n(total('cpu_sec')/60,1)} minutos de CPU de bloques y un máximo de {n(max(x['rss_mib'] for x in a['counts'].values()),1)} MiB residentes por trabajador. Se usaron 12 trabajadores en el entorno Mamba de TT1. Las 1.536 vidas históricas sólo se releyeron.","",
        f"La auditoría verificó {k(total('states'))} estados, reconstruyó los marcadores desde los márgenes y ambos asientos, reprodujo las {a['parent_selections']} selecciones de padres y repitió el último bloque de un lote en cada panel. Las {k(sum(a['partitions']['fresh'].values()))} llaves exógenas nuevas son disjuntas de las {k(a['partitions']['historical_arena'])} verificadas en MorphoArena de R1. Se corrigió la evaluación numérica de la potencia bilateral y se comprobó por integración independiente. Los bloques ya firmados se conservaron. [Auditoría](artifacts/auditoria.json) · [Corrección numérica](registro_tecnico/NOTA.md) · [Reproducción](README.md)","",
        "## Siguiente decisión","",
        "Una 8.1-R3 puede calibrar la sensibilidad genética antes de elegir progenitores otra vez. Usaría el mismo fundador, intervendría por separado el gen de tasa y el de margen en varios niveles y mediría la diferencia de área que producen frente a su gemelo en mapas y trayectorias emparejados. El diseño debería incluir varias cintas de acciones por mapa y más de un mapa por nivel. Un contraste genético intermedio y reproducible permitiría comparar la selección por curva con la selección por victoria final usando una escala empírica. La coevolución 8.2 y la reserva final M8 quedan para etapas posteriores.",""]
    atomic_text(HERE/"RESULTS.md","\n".join(paragraphs))


def manifest():
    files=[p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py",".sh",".md")]
    files.extend(p for p in (HERE/"registro_tecnico").iterdir() if p.is_file())
    files.extend(p for p in OUT.rglob("*") if p.is_file() and p.name!="cierre.json" and p.suffix in (".json",".gz",".png"))
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(files)}


def report():
    d=load_json(OUT/"confirmacion_resultado.json")
    diag=load_json(OUT/"diagnostico_resultado.json")
    audit=load_json(OUT/"auditoria.json")
    if audit["confirmed"]!=sha(OUT/"confirmacion_resultado.json") or not audit["verified"]:
        raise ValueError("falta auditar las mediciones")
    draw(diag,d)
    write(diag,d,audit,load_json(OUT/"archivo.json"),load_json(OUT/"presupuestos.json"))
    commit(OUT/"cierre.json",dict(predecessor=sha(PREV/"artifacts/cierre.json"),files=manifest()))


def verify():
    from informe_r1 import verify as preceding
    preceding()
    closure=load_json(OUT/"cierre.json")
    if closure["predecessor"]!=sha(PREV/"artifacts/cierre.json") or manifest()!=closure["files"]:
        raise ValueError("las fuentes o productos difieren del cierre de R2")
    print("Cierre 8.1-R2 ·",len(closure["files"]),"archivos verificados",flush=True)
