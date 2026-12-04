"""Informe y cierre del único ensayo retenido de M8."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from base72 import atomic_text,load_json,sha
from birth80 import decode
from neurodev_phase4.genome.representation import TypedGenome
from diseno81 import commit
from informe_arena import ci,k,n,sign
from report_short import table
from analisis84 import estimate
from diagnostico84 import diagnose
from diseno84 import CUTS,FILES,HERE,OLD82,OUT,PREV,RECEIPT,TAGS,integrity,registered

DISPLAY={"g0":"G0 inicial","reciente":"G3 reciente","liga":"G3 liga con archivo","fijo":"G3 rivales fijos",
         "donante":"G3 liga donante","por_tasa":"G3 selección por tasa","origen81":"G0 de 8.1-R4",
         "curva":"G2 selección por curva","terminal":"G2 selección terminal","deriva":"G2 deriva",
         "fundador":"Fundador plástico","congelado":"Fundador congelado","mem_g0":"G0 con práctica A/C","mem_g3":"G3 con práctica A/C"}


def chart(r):
    x=np.array(r["curves"]).mean(0); d=np.array(r["saving"]["values"])
    fig,(left,right)=plt.subplots(1,2,figsize=(11.6,5.75),gridspec_kw={"width_ratios":[1.35,1]})
    fig.subplots_adjust(left=.075,right=.96,top=.77,bottom=.24,wspace=.34)
    fig.suptitle("Aprendizaje en el juego reservado de cambio de zona",x=.055,y=.96,ha="left",fontsize=17.5,weight="bold")
    fig.text(.055,.86,"G0 y G3 se evaluaron desde el nacimiento en los mismos mapas, asientos y rivales.",fontsize=11)
    left.axhline(60,color="#52616c",lw=1,ls=":")
    left.text(2,61.3,"Competencia individual · 60",fontsize=9,color="#52616c")
    for tag,color,ls in (("g0","#a65c17","--"),("reciente","#00796b","-"),("congelado","#616776","-.")):
        left.plot(CUTS,x[TAGS.index(tag)],color=color,ls=ls,lw=2.4,label=DISPLAY[tag])
    left.set_title("Puntuación media en el examen",loc="left",fontsize=12,weight="bold")
    left.set_ylabel("Puntos (0–100)");left.set_xlabel("Partidas de práctica");left.set_xticks([0,24,48,72,96])
    left.set_ylim(20,68); left.grid(axis="y",alpha=.16)
    left.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,-.32),ncol=3,fontsize=8.3)
    for p in (0,1):
        group=d[p*8:p*8+8]
        right.scatter(group,p+np.array([-.16,.02,.14,-.05,.09,-.1,.2,-.2]),alpha=.7,s=25,color=("#427aa1","#9b6a9e")[p])
        effect=r["panels"][p]
        right.errorbar(effect["mean"],p+.34,xerr=[[effect["mean"]-effect["ci"][0]],[effect["ci"][1]-effect["mean"]]],
                       fmt="D",ms=5,color="#263847",capsize=3,lw=1.6)
    right.axvline(0,color="#52616c",lw=1)
    right.axvline(4,color="#00796b",lw=1,ls=":")
    right.set_title("Partidas ahorradas por G3",loc="left",fontsize=12,weight="bold")
    right.set_xlabel("G0 menos G3 (partidas)")
    right.set_yticks([0,1],["Panel A","Panel B"]);right.set_ylim(-.5,1.7)
    right.set_xlim(-16,11);right.grid(axis="x",alpha=.13)
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
    fig.text(.055,.025,"Cada punto es una corrida evolutiva. Los diamantes muestran la media de panel y su IC del 95 %. La línea punteada vertical marca +4 partidas.",fontsize=9,color="#405762")
    fig.savefig(OUT/"confirmacion_m8.png",dpi=155,metadata={"Software":"TT1 8.4"})
    plt.close(fig)


def report():
    r=load_json(OUT/"resultados.json"); audit=load_json(OUT/"auditoria.json")
    assert audit["verified"] and audit["result"]==sha(OUT/"resultados.json")
    diagnose()
    public=np.array([x["reads"] for x in load_json(OUT/"diagnostico_publico.json")["cases"]])
    u=np.array(r["units"]); avg=u.mean(0); idx=TAGS.index
    chart(r)
    text=[]
    def paragraph(s):
        text.extend([s,""])
    def rows(lines):
        text.extend([*lines,""])
    paragraph("# 8.4 · Confirmación en el juego reservado M8")
    g0,g3=avg[0],avg[1]
    delay=estimate(u[:,1,0]-u[:,0,0])
    paragraph(f"Los descendientes G3 de la liga con rival reciente tardaron {n(g3[0])} partidas en alcanzar el criterio de competencia, frente a {n(g0[0])} para G0. "
              f"La demora media restringida de G3 fue {n(delay['mean'])} partidas (IC del 95 % {ci(delay)}). "
              f"Alcanzaron el criterio {n(g0[1])} % de los hijos G0 y {n(g3[1])} % de los G3. H7 queda sin apoyo para estas tres rondas evolutivas y esta familia reservada.")
    paragraph("El fundador que pudo aprender ganó 19,39 puntos de área frente a su gemelo congelado. El cambio de comportamiento durante la vida fue medible. El criterio de H8, reducir la especialización frente a rivales habituales y conservar el rendimiento externo, también quedó pendiente. G5 se cumple en el sentido experimental fijado. La adaptación en la liga se reprodujo en dos paneles públicos y la evaluación retenida se ejecutó con integridad y una necesidad funcional distinta.")
    paragraph("![Curvas de aprendizaje y diferencias por corrida](artifacts/confirmacion_m8.png)")
    paragraph("## Planificación y apertura")
    paragraph("Se fijaron el umbral de 60/100, cuatro partidas como ahorro relevante, un máximo de 96 y la confirmación en dos cortes consecutivos. Quien ya alcanza 60 al nacer recibe tiempo cero. Se conservan los casos censurados con tiempo 96 y se informa por separado de quienes realmente llegaron. Se eligieron cuatro de las ocho plazas al azar en cada lado de las 16 corridas y se congelaron los genomas y el controlador antes de conocer el juego. Así, cada cohorte principal aporta 128 vidas y 16 unidades estadísticas. El diseño abreviado usa G0 y G3 porque la campaña de 8.2 llega a G3. No hay evidencia en G25, G50 ni G100.")
    calibration=load_json(OUT/"calibracion.json")
    paragraph(f"En la calibración histórica pública, la diferencia G0 menos G3 en tiempo de práctica fue {sign(calibration['league_saving']['mean'])} {ci(calibration['league_saving'])}. "
              "Dos pruebas físicas públicas adicionales comprobaron los cortes de cuatro partidas, los nacimientos y el gemelo congelado. Los IC de M8 son condicionales al banco común de mapas y al juego. El pequeño número de corridas por panel limita la precisión. [Protocolo anterior a la apertura](PROTOCOLO.md) · [Calibración pública](artifacts/calibracion.json) · [Registro](artifacts/registro.json) · [Constancia única de apertura](artifacts/apertura.json)")
    paragraph("El juez oficial conservaba la misma observación local, las cuatro acciones y los dos asientos de MorphoArena. Para ganar crédito tras la primera recogida, cada jugador debe cambiar de zona respecto a su recogida anterior. Se ejecutó la clase comprometida en Phase 7 con sus 256 raíces. Práctica, examen y observación auxiliar utilizaron cuatro particiones disjuntas. En una prueba física, dos historias alcanzaron exactamente la misma observación pública y la misma acción valió cero o un punto según la zona anterior. Esto demuestra una dependencia del historial en el juego. El uso causal de memoria por los hijos requeriría una intervención sobre ellos. [Integración del juez](INTEGRACION.md)")
    paragraph("## H7 · Adaptación de los hijos")
    rows(table(["Grupo","Tiempo restringido","Llegan (%)","Al nacer","Área total","Al completar 96"],
               [[DISPLAY[tag],*map(n,avg[idx(tag)])] for tag in TAGS if tag not in ("mem_g0","mem_g3")]))
    paragraph("En las dos poblaciones de un mismo linaje se compartieron fundador, mapas, asientos y azar de acción entre condiciones. Esas vidas se promediaron antes del intervalo. Para curva, terminal y deriva se usaron los genomas G2 de 8.1-R4 y su propio G0. Se evaluaron los mismos cuatro representantes por corrida en dos calendarios exteriores. Son controles de otro proceso evolutivo y sus resultados se interpretan frente a su propio origen.")
    rows(table(["Ahorro G0 menos G3","Media","IC del 95 %","Corridas con ahorro >0"],
        [[name,sign(est["mean"]),ci(est),f"{sum(x>0 for x in est['values'])}/{len(est['values'])}"]
          for name,est in zip(("Total","Panel A","Panel B"),[r["saving"],*r["panels"]],strict=True)]))
    paragraph(f"La inversión exacta de signos sobre las 16 diferencias dio p bilateral = {n(r['sensitivity'],4)}. El criterio registrado exigía una ventaja media de cuatro partidas y límite inferior positivo en cada panel. En el panel B la incertidumbre incluye cero. La mayoría de las vidas llegó al horizonte sin dos cortes consecutivos en 60. Las diferencias de tiempo estiman la adaptación hasta la partida 96, incluyendo las vidas censuradas.")
    rows(table(["Salvaguarda G3 − G0","Diferencia","IC simultáneo del 95 %","Margen −5"],
               [[name,sign(r["guards"][f]["mean"]),ci(r["guards"][f]),"Cumple" if r["guards"][f]["ci"][0]>-5 else "Pendiente"]
                for f,name in (("natal","Puntuación al nacer"),("area","Área absoluta"),("retencion","Cambio en A/C, cohorte auxiliar"))]))
    slow=avg[idx("por_tasa")]
    population=load_json(OUT/"cohortes.json")["rows"]
    mean_rates=[np.mean([decode(TypedGenome.from_dict(g)).rate for unit in population for g in unit["genes"][tag]]) for tag in ("g0","reciente")]
    paragraph(f"Las tasas expresadas medias de las plazas muestreadas fueron {n(mean_rates[0],3)} en G0 y {n(mean_rates[1],3)} en G3. Seleccionar directamente por tasa llegó a {n(slow[0])} partidas restringidas y {n(slow[1])} % de éxito. Son comparaciones de poblaciones. Atribuir el resultado al alelo de tasa requeriría cambiar ese alelo y conservar lo demás en el mismo genoma.")
    paragraph("## H8, juego oficial y desarrollo físico")
    v=r["h8_public"]["reduction"]; external=r["h8_transfer"]
    paragraph(f"En la liga pública, añadir archivo al emparejamiento redujo la brecha entre rivales habituales y externos en {sign(v['mean'])} puntos {ci(v)}. El criterio fijado en 8.2 quedó pendiente. En M8 el área G3 liga menos reciente fue {sign(external['mean'])}, IC bilateral del 90 % {ci(external)}. Este último límite inferior supera el margen de −2. El resultado conjunto sigue sin apoyar H8.")
    opp=np.array(r["opponents"]).mean(0)
    rows(table(["Cohorte en examen a 96","Recolector","Patrulla norte","Patrulla sur","Alternante"],
         [[DISPLAY[tag],*map(n,opp[idx(tag)])] for tag in ("g0","reciente","liga","fundador","congelado")]))
    resources=np.array(audit["resources"]).sum((0,1))
    rows(table(["Examen a 96","Recogidas físicas del hijo","Con crédito oficial","Con crédito (%)"],
               [[DISPLAY[tag],k(resources[idx(tag),0]),k(resources[idx(tag),1]),n(100*resources[idx(tag),1]/resources[idx(tag),0])]
                for tag in ("g0","reciente","fundador","congelado")]))
    ops=audit["ops"]
    paragraph(f"Durante la práctica M8 los 128 recién nacidos G3 recientes usaron la rama residente 0 en {k(ops.get('reciente|rama/0',0))} partidas. En el ensayo auxiliar los G3 ya llegaban con 96 partidas públicas y registraron {ops.get('mem_g3|entrada/reactivar',0)} reactivaciones al entrar. El controlador juvenil admite una revisión estructural educativa en la cuarta partida. La falta de reactivación desde nacimiento es específica de la ruta, el calendario de desarrollo y el horizonte probados. El registro permite examinar las operaciones de cada grupo. [Operaciones auditadas](artifacts/auditoria.json)")
    paragraph("## Conservación y reaprendizaje")
    data=[[side[j] for line in r["memory"] for side in line] for j in (0,1)]
    rows(table(["Gemelos auxiliares","A al entrar","A al salir","C al entrar","C al salir","Cambio medio A/C","Partidas para volver a A¹"],
               [[tag,n(np.mean([s["pre"][0] for s in group])),n(np.mean([s["post"][0] for s in group])),
                 n(np.mean([s["pre"][1] for s in group])),n(np.mean([s["post"][1] for s in group])),
                 n(np.mean([s["change"] for s in group])),n(np.mean([s["recovery"][0] for s in group]))] for tag,group in zip(("G0","G3"),data,strict=True)]))
    paragraph("¹ El umbral de vuelta es la puntuación de A al entrar menos cinco, con máximo de 24 partidas. Ningún gemelo alcanzaba 60 en A ni en C al entrar a M8. Por eso, aunque la salvaguarda numérica quedó dentro del margen, este ensayo no demuestra conservación ni recuperación de una habilidad competente en M8.")
    rows(table(["Sonda exploratoria pública","A después de aprender A","A al terminar C","Llegaban a 60 en A tras aprenderla","Conservaban 60 en A al terminar C"],
               [[label,n(public[:,1,0,j].mean()),n(public[:,2,0,j].mean()),f"{int((public[:,1,0,j]>=60).sum())}/32",
                 f"{int((public[:,2,0,j]>=60).sum())}/32"] for j,label in enumerate(("G0","G3"))]))
    paragraph("El diagnóstico adicional reprodujo solamente el prefijo público. La pérdida de A ya había ocurrido durante las 48 partidas de C, antes de entrar al juego reservado. El resultado original de M8 y la decisión registrada se conservaron. [Datos del diagnóstico público](artifacts/diagnostico_publico.json)")
    paragraph("## Dictamen y reproducibilidad")
    paragraph(f"**H7 queda sin apoyo.** G3 precisó más práctica restringida que G0 en promedio en el juego reservado. **H8 queda sin apoyo.** El archivo pasó la comprobación de rendimiento exterior y el criterio público de reducción de especialización quedó pendiente. **G5 se cumple en su definición experimental.** El fundador plástico superó al congelado en {n(r['league_sensitivity'][0])} y {n(r['league_sensitivity'][1])} puntos de área en los dos paneles públicos de liga (mínimo 15), y el juez retenido se ejecutó y verificó. La Phase 8 aporta una validación de aprendizaje individual con un resultado desfavorable para la mejora intergeneracional evaluada.")
    t=load_json(OUT/"tiempo.json"); c=audit["cost"]
    paragraph(f"El entrenamiento y la evaluación principal usaron {t['workers']} procesos de CPU en Mamba. Se ejecutaron {k(c['lives'])} vidas en {c['worlds']} combinaciones de corrida y lado, con {k(c['practice'])} partidas presupuestadas (incluidos los gemelos congelados), {k(c['native_updates'])} actualizaciones nativas y {k(c['exams'])} episodios individuales de examen en M8. El árbitro independiente reconstruyó los puntos oficiales a partir de las acciones de cada una de esas partidas de práctica y examen. La práctica pública auxiliar, las observaciones iniciales de ocho pasos y las reproducciones se cuentan aparte. Las 64 vidas auxiliares practicaron además 96 partidas públicas antes de M8 y 24 después. Las evaluaciones congeladas se mantuvieron fuera del presupuesto de entrenamiento.")
    paragraph(f"Se verificaron 128 checkpoints, las decisiones estadísticas y dos bloques completos reentrenados, uno desde nacimiento y otro tras restaurar el corte 72. El máximo registrado en cortes fue de {c['max_params']} coeficientes físicos de la política de ramas por individuo. Los controladores compartidos son fijos y se identifican por hash. El lote original tardó {n(t['wall'],1)} segundos de pared y los bloques acumularon {n(c['cpu_s']/60,1)} minutos de CPU, con un máximo registrado de {n(c['peak_mib'],0)} MiB por proceso. La suite contiene seis pruebas específicas, incluida la reanudación de un checkpoint sin recibo.")
    paragraph("[Datos por corrida](artifacts/resultados.json) · [Protocolo](PROTOCOLO.md) · [Auditoría](artifacts/auditoria.json) · [Reproducción](README.md)")
    atomic_text(HERE/"RESULTS.md","\n".join(text))
    commit(OUT/"cierre.json",dict(previous=sha(PREV),receipt=sha(RECEIPT),files=manifest()))


def manifest():
    files=[p for p in HERE.rglob("*") if p.is_file() and p.suffix in (".py",".sh",".md",".json",".gz",".png")
           and p!=OUT/"cierre.json"]
    return {str(p.relative_to(HERE)):sha(p) for p in sorted(files)}


def verify():
    from informe_ocho import verify as previous
    from adaptador84 import integration_stamp
    previous()
    integrity(); registered(); integration_stamp()
    c=load_json(OUT/"cierre.json")
    if c["files"]!=manifest() or c["receipt"]!=sha(RECEIPT) or c["previous"]!=sha(PREV):
        raise ValueError("inconsistencia en el cierre de 8.4")
    print("Cierre de 8.4 ·",len(c["files"]),"archivos verificados",flush=True)
