"""Informe reproducible y manifiesto de 8.3-R3."""
from itertools import product
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from base72 import atomic_text, load_json, sha
from design_r2 import read_group
from diseno81 import commit
from estadistica_r4 import interval
from informe_arena import ci,k,n,sign
from report_short import table
from analisis_progreso import PRIMARY, SECONDARY, curves, line_at
from diseno_progreso import ARMS, CUTS, HERE, METHODS, N, OUT, PREV, TASKS

NAMES = ("Arena familiar","Flechas rotadas","Una respuesta conservada","Dos respuestas conservadas",
         "Flechas directas","Rival alternante","Dos convergentes","Tres conservadas")
CONTRASTS = {"parciales_r2":"Dos reglas nuevas, R3 − R2",
             "rotadas_apagada":"Rotadas, R3 − apagada", "convergentes_apagada":"Dos convergentes, R3 − apagada",
             "tres_apagada":"Tres conservadas, R3 − apagada","arena_encendida":"Arena, R3 − encendida",
             "progreso_inicial":"R3 − elección por retorno inicial a igual coste",
             "progreso_posterior":"R3 − elección por retorno posterior a igual coste"}


def chart(means):
    xs = np.array([0,4,4,8,12,16,16,24,40,64,96])
    ix = [CUTS.index(x) for x in xs]
    arms = ("adaptativa","r2","misma_inicial","apagada")
    acc = np.zeros((2,len(arms),len(xs)))
    count = 0
    for p,m,side,rep in product(range(N),METHODS,range(2),range(4)):
        folder=OUT/"vidas"/f"l{p:02d}"/m
        for j,t in enumerate((6,7)):
            raw=read_group(folder/f"s{side}m{rep}_{TASKS[t]}.json.gz")
            y=curves(raw)
            mixture=y[[5,6]].mean(0)[ix]
            for i,arm in enumerate(arms):
                delay,weight=raw["decisions"][arm]
                curve=line_at(y,delay,weight)[ix].copy()
                if delay:
                    end=list(xs).index(delay)+1
                    curve[:end]=mixture[:end]
                acc[j,i]+=curve
        count+=1
    acc/=count
    np.testing.assert_allclose(np.trapezoid(acc,xs,axis=2)/96,
        means[[6,7]][:,[ARMS.index(a) for a in arms],0],rtol=0,atol=1e-10)
    fig,axes=plt.subplots(1,2,figsize=(11,5.3),sharey=True)
    fig.subplots_adjust(left=.075,right=.98,bottom=.25,top=.77,wspace=.1)
    fig.suptitle("Qué gana el hijo al probar dos copias antes de elegir",fontsize=17,
                 x=.055,ha="left",y=.96,fontweight="bold")
    fig.text(.055,.855,"Rendimiento en mapas de examen con un presupuesto de 96 partidas por hijo.",fontsize=11)
    for j,ax in enumerate(axes):
        for point in (4,16):
            ax.axvline(point,color="#7c8792",alpha=.32,lw=.8)
        for i,(label,color,style) in enumerate((("R3 por progreso","#00796b","-"),("R2 en 4 partidas","#a2541b","--"),
                                     ("Retorno inicial a igual coste","#8c578d",":"),("Apagada al nacer","#345c80","-."))):
            ax.plot(xs,acc[j,i],color=color,ls=style,lw=2.5 if i==0 else 1.9,label=label,marker="o" if i==0 else None,ms=3.2)
        ax.set_title(NAMES[6+j],loc="left",fontweight="bold")
        ax.set_xticks([0,4,16,40,64,96])
        ax.set_ylim(-1,101)
        ax.set_xlabel("Partidas consumidas")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.16)
    axes[0].set_ylabel("Puntuación (0–100)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.082),
               ncol=4,frameon=False,fontsize=9.7)
    fig.text(.055,.032,"Las líneas verticales indican cuándo puede adoptarse una copia. Se promedian 16 genealogías.",fontsize=9,color="#445762")
    fig.savefig(OUT/"aprendizaje.png",dpi=150,metadata={"Software":"TT1 8.3-R3"})
    plt.close(fig)


def contrast_table(effects, family):
    rows=[]
    for key,_,_,kind in family:
        v=effects[key]
        rows.append([CONTRASTS[key],sign(v["mean"]),ci(v),*map(sign,v["panels"]),
                     "≥2" if kind=="sup" else "Margen −5","Cumple" if v["passed"] else "Pendiente"])
    return table(["Comparación de área","Diferencia","IC simultáneo del 95 %","Panel A","Panel B","Criterio","Resultado"],rows)


def report():
    data=load_json(OUT/"resultados.json")
    audit=load_json(OUT/"auditoria.json")
    if not audit["verified"] or sha(OUT/"resultados.json")!=audit["source"]:
        raise ValueError("se requiere la auditoría correspondiente")
    units=np.asarray(data["units"]).mean(1)
    means=units.mean(0)
    detail=np.array(data["detail"],dtype=object).reshape(-1,len(TASKS))
    effects=data["effects"]
    cost=audit["cost"]
    chart(means)
    doc=[]
    def para(s):
        doc.extend([s,""])
    def rows(lines):
        doc.extend([*lines,""])
    para("# 8.3-R3 · Cuándo vale la pena entrenar dos copias antes de elegir")
    para("Medir el progreso de las copias ayudó a elegir en las dos tareas nuevas consideradas juntas. Con el mismo calendario y coste, la decisión por progreso ganó "
         f"{n(effects['progreso_inicial']['mean'])} puntos de área sobre la decisión por retorno inicial (IC simultáneo del 95 % {ci(effects['progreso_inicial'])}). "
         f"Frente a R2, que puede decidir siempre en cuatro partidas, la ganancia neta fue {sign(effects['parciales_r2']['mean'])} {ci(effects['parciales_r2'])}. "
         "La revisión cumplió uno de sus cinco criterios principales. La evidencia apoya el valor de observar el aprendizaje a igual coste. La ventaja neta sobre R2 queda abierta.")
    para("Las 16 genealogías y los 96 paquetes parentales G3 vienen de las etapas anteriores. Cada paquete se probó en cuatro mundos nuevos por escenario. Las dos tareas añadidas conservan dos o tres de las cuatro asociaciones originales entre flecha y acción. En ambas, varias flechas tienen la misma respuesta correcta. El panel de confirmación M8 sigue reservado. [Protocolo registrado](PROTOCOLO.md)")
    para("![Curvas en reglas de flechas nuevas](artifacts/aprendizaje.png)")
    para("## Comparación principal")
    rows(contrast_table(effects,PRIMARY))
    para("El área mide la puntuación media del hijo a lo largo de las 96 partidas, en escala 0–100. Cada linaje aporta un promedio emparejado. La superioridad requiere al menos dos puntos de media, límite inferior positivo y medias positivas en ambos paneles. La no inferioridad exige límite inferior y medias de panel superiores a −5. Las familias principal y secundaria se corrigieron por separado. En dos convergentes, incluso el límite superior sitúa a R3 más de cinco puntos por debajo de empezar apagado. En arena y rotadas los intervalos cruzan el margen. En tres conservadas se satisface la comparación con empezar apagado.")
    rows(table(["Escenario","Área R3","Área R2","Área apagada al nacer","Área encendida al nacer","R3 a 96","R2 a 96"],
               [[name,*[n(means[t,ARMS.index(a),0]) for a in ("adaptativa","r2","apagada","encendida")],
                 n(means[t,0,1]),n(means[t,1,1])] for t,name in enumerate(NAMES)]))
    para("## Cuánto aportaron la señal y el coste")
    rows(contrast_table(effects,SECONDARY))
    para("En los casos ambiguos ambas copias aprenden cuatro partidas y se releen con los mismos dos asientos y azar del sondeo inicial. La proyección multiplica por cuatro el cambio de ventaja observado. El control inicial y el control posterior disponen de los mismos dos estados entrenados y pagan las mismas 16 partidas. Frente a decidir simplemente por el retorno posterior, la estimación fue positiva y quedó por debajo de los dos puntos de mejora media exigidos.")
    parts=(("Elegir por progreso con el mismo sondeo","adaptativa","misma_inicial"),
           ("Entrenar y releer las copias manteniendo el criterio inicial","misma_inicial","rapida_binaria"),
           ("Usar una decisión binaria en el sondeo corto de R2","rapida_binaria","r2"),
           ("Efecto total frente a R2","adaptativa","r2"))
    decomp=[]
    for label,a,b in parts:
        z=units[:,[6,7],ARMS.index(a),0]-units[:,[6,7],ARMS.index(b),0]
        v=interval(z.mean(1))
        decomp.append([label,*map(sign,z.mean(0)),sign(v["mean"]),ci(v)])
    rows(table(["Componente de la diferencia de área","Dos convergentes","Tres conservadas","Promedio","IC nominal del promedio"],decomp))
    para("Las tres primeras filas suman la cuarta antes del redondeo. La segunda mide el coste neto de practicar con copias, conservar las cuatro actualizaciones de la ganadora y empezar más tarde la práctica exclusiva. El control binario rápido usa el signo del retorno y elige entre 0 y 1. R2 también dispone del peso ½.")
    para("## Dónde cambió la decisión")
    diagnostics=[]
    for t,name in enumerate(NAMES):
        records=detail[:,t]
        choices=np.array([e["decisions"] for e in records])
        scores=np.array([e["areas"] for e in records])
        probed=choices[:,0,0]==16
        quant=int(probed.sum())
        flips=int((choices[:,0,1]!=choices[:,ARMS.index("misma_inicial"),1]).sum())
        regret=np.max(scores[:,-2:],axis=1)-scores[:,0]
        diagnostics.append([name,f"{quant}/384",flips,int(choices[:,0,1].sum()),
                            n(choices[:,0,0].mean()),n(regret[probed].mean()) if quant else "—"])
    rows(table(["Escenario","Usó ambas copias","Cambió de elección por el progreso","Adoptó encendida","Partidas medias hasta elegir","Distancia al mejor desenlace entre los sondeados"],diagnostics))
    para("La última columna utiliza retrospectivamente la mejor de las dos continuaciones pagadas en cada mundo. Sirve como techo descriptivo y estuvo oculta al selector. En dos convergentes R3 cambió 269 decisiones de los 349 sondeos. Allí ganó 5,85 puntos de área sobre R2, aunque siguió por debajo de empezar apagado. En tres conservadas cambió 29 de 123 sondeos y quedó 1,63 puntos por debajo de R2. Las dos reglas invierten qué inicialización fija obtiene mayor área.")
    rows(table(["Escenario","R3 adaptativa","Progreso obligatorio","Inicial obligatorio","Forzar apagada tras sondeo","Forzar encendida tras sondeo"],
               [[name,*[n(means[t,ARMS.index(a),0]) for a in ("adaptativa","siempre_progreso","siempre_inicial","forzar_0","forzar_1")]] for t,name in enumerate(NAMES)]))
    para("## Qué haría a continuación")
    para("Mantendría R2 como referencia y probaría una única regla pública de sondeo más corto. Usaría las cuatro partidas del primer sondeo como primeras actualizaciones de ambas copias, mediría después con datos sin usar para entrenar y cobraría cada partida. Eso permitiría contrastar si el progreso conserva su ventaja a igual coste y mejora el resultado neto frente a R2. Prerregistraría el contraste por separado en cada regla nueva, con el mismo margen frente a empezar apagado. Dejaría M8 para evaluar una política ya fijada.")
    para("La inferencia se limita a las 16 genealogías, los juegos públicos y el horizonte de 96 partidas. El umbral y la proyección son reglas manuales. Repetir un mapa permite aislar cambios en la conducta para un mismo estímulo, pero deja abierta la generalización de la lectura de progreso a otros mapas de sondeo. Las curvas de evaluación sí utilizan mapas independientes.")
    para("## Reproducción y coste")
    timer=load_json(OUT/"tiempo.json")
    para(f"Se verificaron {k(cost['contexts'])} encuentros donante–mundo–escenario, {k(cost['physical_lives'])} vidas físicas y {k(cost['logical_lives'])} trayectorias lógicas. Se contaron {k(cost['physical_updates'])} partidas físicas con actualización, {k(cost['physical_frozen_support'])} partidas congeladas de soporte y {k(cost['physical_exam'])} episodios de examen. Los recuentos físicos incluyen los controles contrafactuales. Cada política desplegable consumió exactamente 96 partidas. En el camino largo, 8 se dedican a leer, 4 a entrenar la copia descartada y 84 quedan incorporadas en la copia adoptada. En el camino corto, 4 se dedican a leer y 92 a entrenar.")
    para(f"La campaña utilizó el entorno Mamba del proyecto y {timer['workers']} procesos de CPU. El entrenamiento tardó {n(timer['wall_s'],1)} segundos de pared. Los recibos suman {n(cost['cpu_s']/60,1)} minutos de CPU. La auditoría recalculó cada decisión, presupuesto, puntuación, área y contraste, y volvió a ejecutar un encuentro completo por escenario. Verificó {k(audit['r3_unique'])} semillas únicas disjuntas de {k(audit['r2_disjoint'])} en R2. La relectura del mismo mapa de soporte es deliberada. Pasaron las seis pruebas automatizadas, incluida recuperación de un checkpoint interrumpido.")
    para("[Datos por genealogía y mundo](artifacts/resultados.json) · [Auditoría](artifacts/auditoria.json) · [Reproducción](README.md)")
    atomic_text(HERE/"RESULTS.md","\n".join(doc))
    commit(OUT/"cierre.json",dict(previous=sha(PREV/"artifacts/cierre.json"),files=manifest()))


def manifest():
    files=[p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py",".sh",".md")]
    files.extend(p for p in OUT.rglob("*") if p.is_file() and p.suffix in (".json",".gz",".png") and p.name!="cierre.json")
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(files)}


def verify():
    from report_short import verify as previous
    previous()
    closure=load_json(OUT/"cierre.json")
    if closure["previous"]!=sha(PREV/"artifacts/cierre.json") or closure["files"]!=manifest():
        raise ValueError("el manifiesto 8.3-R3 no coincide con los archivos")
    print("Cierre 8.3-R3 ·",len(closure["files"]),"archivos verificados",flush=True)
