"""Informe reproducible, curvas y verificación del cierre público de 8.3."""
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from base72 import atomic_text,load_json,sha
from design_r2 import read_group
from diseno81 import commit
from informe_arena import ci,k,n,sign
from informe_progreso import NAMES
from report_short import table
from analisis_ocho import PRIMARY,SECONDARY,curves,segments
from diseno_ocho import ARMS,CUTS,HERE,METHODS,N,OUT,PREV,TASKS


def chart(means):
    xs=[v for x in CUTS for v in ([x,x] if x in (4,8,16) else [x])]
    ix=[CUTS.index(v) for v in xs]
    arms=("r4","r2","apagada","inicial8")
    acc=np.zeros((2,len(arms),len(xs)))
    count=0
    for p,m,side,rep in product(range(N),METHODS,range(2),range(4)):
        folder=OUT/"vidas"/f"l{p:02d}"/m
        for j,t in enumerate((6,7)):
            raw=read_group(folder/f"s{side}m{rep}_{TASKS[t]}.json.gz")
            y=curves(raw)
            for i,name in enumerate(arms):
                delay,weight=raw["decisions"][name]
                mix,sel=segments(y,delay,weight)
                line=sel[ix].copy()
                if delay:
                    end=xs.index(delay)+1
                    line[:end]=mix[ix][:end]
                acc[j,i]+=line
        count+=1
    acc/=count
    np.testing.assert_allclose(np.trapezoid(acc,xs,axis=2)/96,
                               means[[6,7]][:,[ARMS.index(a) for a in arms],0],atol=1e-10,rtol=0)
    fig,axes=plt.subplots(1,2,figsize=(11.4,5.35),sharey=True)
    fig.subplots_adjust(left=.081,right=.977,top=.77,bottom=.25,wspace=.13)
    fig.suptitle("Qué cambia al elegir la rama después de ocho partidas",x=.055,y=.96,ha="left",
                 weight="bold",fontsize=17.5)
    fig.text(.055,.86,"Aprendizaje en mundos nuevos con 96 partidas por hijo. Las líneas verticales marcan las decisiones de R2 y R4.",fontsize=10.3)
    for j,ax in enumerate(axes):
        for cut in (4,8):
            ax.axvline(cut,color="#8f9ea5",alpha=.4,lw=.8)
        for i,(label,color,style) in enumerate((("R4 por progreso","#007769","-"),("R2 en 4 partidas","#9a5716","--"),
                                  ("Apagada al nacer","#365779","-."),("Retorno inicial a igual coste","#87476f",":"))):
            ax.plot(xs,acc[j,i],label=label,color=color,ls=style,lw=2.6 if i==0 else 1.9,marker="o" if i==0 else None,ms=3)
        ax.set_title(NAMES[j+6],loc="left",weight="bold",fontsize=13)
        ax.set_ylim(-2,100)
        ax.set_xticks([0,8,24,40,64,96])
        ax.set_xlabel("Partidas consumidas")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    axes[0].set_ylabel("Puntuación en el examen (0–100)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.074),ncol=4,
               frameon=False,fontsize=9.8)
    fig.text(.055,.029,"Cada curva promedia 16 genealogías. El área incluye las partidas de la copia descartada y los exámenes de selección.",fontsize=9,color="#45535d")
    fig.savefig(OUT/"ocho_partidas.png",dpi=150,metadata={"Software":"TT1 8.3-R4"})
    plt.close(fig)


LABELS={"r2":"R2","apagada":"apagada al nacer","encendida":"encendida al nacer","inicial8":"por retorno inicial",
        "posterior8":"por retorno posterior"}


def contrasts(effects,family):
    rows=[]
    for key,task,ref,kind in family:
        obj=effects[key]
        rows.append([NAMES[task],LABELS[ref],sign(obj["mean"]),ci(obj),*map(sign,obj["panels"]),
                     "≥2" if kind=="sup" else "Margen −5","Cumple" if obj["passed"] else "Pendiente"])
    return table(["Escenario","Referencia","R4 − referencia","IC simultáneo 95 %","Panel A","Panel B","Criterio","Resultado"],rows)


def report():
    r=load_json(OUT/"resultados.json")
    audit=load_json(OUT/"auditoria.json")
    assert audit["verified"] and audit["source"]==sha(OUT/"resultados.json")
    cost=audit["cost"]
    units=np.asarray(r["units"])
    means=units.mean((0,1))
    detail=np.asarray(r["detail"],dtype=object).reshape(-1,len(TASKS))
    e=r["effects"]
    chart(means)
    doc=[]
    def paragraph(text):
        doc.extend([text,""])
    def rows(lines):
        doc.extend([*lines,""])
    paragraph("# 8.3-R4 · Qué aporta elegir una rama con ocho partidas")
    paragraph(f"Con dos respuestas convergentes, R4 obtuvo {sign(e['convergentes_r2']['mean'])} puntos de área frente a R2 "
              f"(IC simultáneo del 95 % {ci(e['convergentes_r2'])}). Cuando tres respuestas seguían siendo correctas, la diferencia fue "
              f"{sign(e['tres_r2']['mean'])} {ci(e['tres_r2'])}. Se cumplieron {sum(e[row[0]]['passed'] for row in PRIMARY)} de los seis criterios principales. "
              f"La regla fijada para los siguientes ensayos de herencia somática es {r['selected'].upper()}.")
    paragraph("R4 recibe la misma rama parental de 128 bytes en dos copias con igual genoma. Una empieza con la rama apagada y la otra encendida. Cada copia practica dos partidas y conserva ambas actualizaciones. Luego juega dos partidas congelada en otro mapa. Tras las ocho partidas totales, la copia elegida practica las 88 restantes. El procedimiento probó 96 paquetes de las mismas 16 genealogías G3 que R3, con cuatro réplicas y semillas nuevas en cada escenario.")
    paragraph("![Aprendizaje en las dos tareas prioritarias](artifacts/ocho_partidas.png)")
    paragraph("## ¿Sustituye a R2?")
    rows(contrasts(e,PRIMARY))
    paragraph("Se promedió la puntuación de examen durante las 96 partidas, en una escala de 0 a 100. La unidad estadística fue la genealogía. Para superioridad se exigieron media ≥2, límite inferior positivo y mejora en ambos paneles. Para no inferioridad se exigieron límite inferior y ambas medias de panel por encima de −5. Las seis comparaciones principales se corrigieron conjuntamente. Dos convergentes superó a R2 en ambos paneles y aun así quedó por debajo de empezar apagado en promedio. En arena y rotadas, los intervalos completos indican una pérdida superior al margen frente a la referencia fija favorable. En tres conservadas, el intervalo frente a R2 permite tanto una pérdida como una pequeña ganancia.")
    rows(table(["Escenario","Área R4","Área R2","Área R3","Apagada","Encendida","R4 a 96","R2 a 96"],
               [[name,*[n(means[t,ARMS.index(a),0]) for a in ("r4","r2","r3","apagada","encendida")],
                 n(means[t,0,1]),n(means[t,1,1])] for t,name in enumerate(NAMES)]))
    paragraph("R3 y R2 se volvieron a ejecutar en los mismos mundos de R4. La comparación entre revisiones usa ese emparejamiento. En dos convergentes R4 terminó por encima de R2 y tuvo un área próxima a R3. En tres conservadas R4 y R2 llegaron a una puntuación final similar. La diferencia de área recoge lo ocurrido antes del final.")
    paragraph("## Qué aporta la señal al igualar el coste")
    rows(contrasts(e,SECONDARY))
    paragraph("Cada gemelo recibe exactamente las mismas dos copias ya entrenadas, con el mismo azar y ocho partidas consumidas. Uno elige con la diferencia de retorno de las dos partidas de práctica por copia. Otro usa sólo el retorno posterior. R4 proyecta el cambio entre ambas lecturas, con el mismo multiplicador 4 fijado en R3. En dos convergentes la proyección aventajó a ambos controles. En tres conservadas los intervalos de ambos contrastes incluyen cero. El control inicial observa una partida a edad cero y otra a edad uno por copia.")
    decisions=[]
    diagnostics=[]
    for t,name in enumerate(NAMES):
        entries=detail[:,t]
        vals=np.array([v["returns"] for v in entries])
        ons=np.array([v["decisions"] for v in entries])[:,:,1]
        areas=np.array([v["areas"] for v in entries])
        d,h,frozen,_,fresh=vals.T
        changed=int((ons[:,0]!=ons[:,4]).sum())
        same_map=4*h-3*fresh>0
        best=areas[:,[ARMS.index("forzar0"),ARMS.index("forzar1")]].max(1)
        decisions.append([name,int(ons[:,0].sum()),changed,n(means[t,7,0]),n(means[t,8,0]),
                          n((best-areas[:,0]).mean())])
        diagnostics.append([name,n(np.abs(fresh-frozen).mean()),sign((h-fresh).mean()),n(np.abs(h-fresh).mean()),
                            int((same_map!=ons[:,0]).sum())])
    rows(table(["Escenario","Encendió / 384","Cambió frente al retorno inicial / 384","Área si apagada tras 8","Área si encendida tras 8","Distancia a mejor copia retrospectiva"],decisions))
    paragraph("La mejor copia retrospectiva usa las dos continuaciones forzadas hasta las 96 partidas. Es una cota descriptiva calculada después del experimento. Incluso si elegía la copia correcta, el sondeo ya había consumido ocho partidas. La comparación con empezar directamente apagado o encendido incluye ese coste.")
    paragraph("## Influencia del mapa y del aprendizaje")
    rows(table(["Escenario","Cambio absoluto por mapa al nacer","Cambio tras entrenar, medido en el segundo mapa¹","Cambio absoluto por entrenar¹","Elecciones distintas con base del mismo mapa / 384"],diagnostics))
    paragraph("¹ Se compara la ventaja encendida menos apagada en el segundo mapa con y sin las dos actualizaciones previas. Ese mapa estuvo fuera del entrenamiento. Las tres primeras columnas son unidades de retorno por partida de 40 pasos. La segunda es una media con signo y la tercera promedia magnitudes. La última columna sustituye, sólo en el análisis, la ventaja online inicial por la ventaja congelada al nacer en ese segundo mapa. Esta sustitución también retira del punto inicial la actualización intermedia de la primera lectura. Una decisión distinta mide sensibilidad a la referencia disponible. No identifica por sí sola la causa de una derrota.")
    paragraph("## Decisión de cierre y paso a 8.4")
    paragraph(f"El protocolo elige {r['selected'].upper()} como referencia para herencia de ramas. Se cierra 8.3 con evidencia específica de que el progreso ayuda en dos convergentes, junto con límites claros a su uso general. El siguiente hito es 8.4. Antes de abrir M8 se deben fijar las cohortes, el umbral de competencia y el análisis del tiempo de adaptación de los recién nacidos en el juego reservado. La selección de una regla de transferencia somática y el contraste principal de descendientes con nacimiento limpio responden a preguntas distintas. [Plan de confirmación](../PLAN.md)")
    paragraph("## Auditoría y reproducción")
    timer=load_json(OUT/"tiempo.json")
    first=load_json(HERE/"trazabilidad/lote_inicial/tiempo.json")
    paragraph(f"La auditoría verificó {k(cost['contexts'])} encuentros, {k(cost['lives'])} vidas físicas y {k(cost['logical'])} trayectorias lógicas de política. El lote corregido utilizó {k(cost['updates'])} partidas con actualización, {k(cost['frozen'])} lecturas congeladas de los selectores, {k(cost['diagnostic_games'])} lecturas adicionales del investigador y {k(cost['exams'])} episodios de examen. La copia de R4 llega a edad 90 y su presupuesto incluye además las dos partidas de práctica de la descartada y cuatro partidas de lectura. La auditoría reconstruyó los dos estados de edad dos de cada encuentro y comprobó la separación de {k(audit['unique'])} semillas respecto de R2 y R3. Reprodujo un caso completo por escenario, incluyendo los gemelos del simulador R3 original.")
    paragraph(f"En el primer lote una parte de las tarjetas de contexto del checkpoint de edad dos compartía memoria con el estado que siguió entrenando. Se corrigió la copia, se conservaron el lote y el registro originales, y se repitió la campaña con las mismas semillas. Se compararon todos los expedientes. Las diferencias se limitaron a las filas archivadas de tarjetas, con coincidencia exacta en retornos, decisiones, exámenes, hashes de entrenamiento y estados finales. Pasaron las seis pruebas automatizadas. Cada campaña usó {timer['workers']} procesos de CPU en el entorno Mamba, con {n(first['wall_s'],1)} y {n(timer['wall_s'],1)} segundos de entrenamiento respectivamente. [Detalle y registros de la corrección](CORRECCION.md)")
    paragraph("[Protocolo registrado](PROTOCOLO.md) · [Datos por genealogía y mundo](artifacts/resultados.json) · [Auditoría](artifacts/auditoria.json) · [Comandos](README.md)")
    atomic_text(HERE/"RESULTS.md","\n".join(doc))
    commit(OUT/"cierre.json",dict(previous=sha(PREV/"artifacts/cierre.json"),files=manifest()))


def manifest():
    files=[p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py",".sh",".md",".json",".gz",".png")
           and p!=OUT/"cierre.json"]
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(files)}


def verify():
    from informe_progreso import verify as previous
    previous()
    closure=load_json(OUT/"cierre.json")
    if closure["previous"]!=sha(PREV/"artifacts/cierre.json") or closure["files"]!=manifest():
        raise ValueError("los archivos difieren del cierre 8.3-R4")
    print("Cierre 8.3-R4 ·",len(closure["files"]),"archivos verificados",flush=True)
