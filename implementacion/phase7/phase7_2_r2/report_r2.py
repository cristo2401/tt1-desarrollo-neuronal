"""Scientific report and the result delivered for the integrated three-action controller."""
import numpy as np
from design_r2 import ROOT,OUT,CUTS,seal,verify,load_json,atomic_text
from results_r2 import analyze
from partial_r2 import run as run_partial
from integration_r2 import run as run_integration
from evidence_r2 import audit

P=("principal","replica")
U=("union_principal","union_replica")
D=("parcial_principal","parcial_replica")
WORLDS=("opuesta","continua","parcial","morpho","giro")
NAME={"opuesta":"Invertir","continua":"Seguir","parcial":"Transferencia parcial","morpho":"MorphoArena","giro":"Giro reservado"}
def number(v,d=2,plus=False):
    return (f"{v:+.{d}f}" if plus else f"{v:.{d}f}").replace("-","−").replace(".",",")
def pair(values,d=2):
    return " / ".join(number(v,d) for v in values)
def ci(v):
    return f"{number(v[0],plus=True)} [{number(v[1],plus=True)}, {number(v[2],plus=True)}]"
def count(v):
    return f"{v:,}".replace(","," ")
def table(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","|"+"|".join(["---"]+["---:"]*(len(columns)-1))+"|",
                      *["| "+" | ".join(map(str,r))+" |" for r in rows]])

def draw(u):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig=plt.figure(figsize=(12.3,8.2),layout="constrained")
    grid=fig.add_gridspec(2,2,width_ratios=[1.,1.05])
    bars=fig.add_subplot(grid[0,0]);curves=fig.add_subplot(grid[0,1]);effects=fig.add_subplot(grid[1,:])
    palette={"reusar":"#3a596b","copia":"#cb742b","explorar":"#25836f"}
    names={"reusar":"Reusar","copia":"Copiar","explorar":"Explorar"}
    labels=[];ys=[]
    for wi,w in enumerate(("continua","parcial","opuesta")):
        for k,p in enumerate(U):
            y=wi*2.5+k
            choices=u["panels"][p][w]["preservable"]["arms"]["integrado"]["initial"]
            total=sum(choices.values())
            left=0.
            for a in palette:
                size=100*choices.get(a,0)/total
                bars.barh(y,size,left=left,color=palette[a],height=.76)
                if size>25:
                    bars.text(left+size/2,y,f"{size:.0f} %",color="white",va="center",ha="center",fontsize=9)
                left+=size
            labels.append(NAME[w]+(" · P" if not k else " · R"));ys.append(y)
    bars.set_yticks(ys,labels);bars.set_xlim(0,100);bars.invert_yaxis()
    bars.set_xlabel("Porcentaje de primeras decisiones");bars.set_title("Elección con espacio para conservar A",loc="left",weight="bold")
    bars.set_ylim(ys[-1]+1.7,-.6)
    bars.legend(handles=[Patch(color=c,label=names[a]) for a,c in palette.items()],frameon=False,ncol=3,loc="lower center",fontsize=8)
    for idx,p in enumerate(U):
        v=np.array(u["panels"][p]["opuesta"]["preservable"]["arms"]["integrado"]["curve"])
        for j,color in enumerate(("#365972","#26836d")):
            curves.plot(CUTS,v[:,j,0],ls=("-","--")[idx],color=color,marker=("o","s")[j],ms=3.5)
            if idx==0:
                curves.fill_between(CUTS,v[:,j,1],v[:,j,2],color=color,alpha=.12)
    curves.axhline(25,color="#777",ls=":",lw=1);curves.set_xticks(CUTS)
    curves.set_xlabel("Partidas posteriores a la primera decisión");curves.set_ylabel("Aciertos (%)")
    curves.set_ylim(0,100);curves.set_title("Aprender a invertir conservando A",loc="left",weight="bold")
    curves.legend(handles=[Line2D([0],[0],color=c,label=l) for c,l in (("#365972","A · seguir"),("#26836d","B · invertir"))],
                  frameon=False,loc="lower right",fontsize=8)
    xx=np.arange(len(WORLDS))
    for j,p in enumerate(U):
        vals=np.array([u["panels"][p][w]["todas"]["contrasts"]["reusar"][-1][3] for w in WORLDS])
        effects.errorbar(xx+(j-.5)*.17,vals[:,0],yerr=np.vstack((vals[:,0]-vals[:,1],vals[:,2]-vals[:,0])),
                         fmt=("o","s")[j],color=("#12654e","#7a5186")[j],capsize=4,label=("Principal","Réplica")[j])
    effects.axhline(0,color="#777",lw=1);effects.grid(axis="y",alpha=.2)
    effects.set_xticks(xx,[NAME[w] for w in WORLDS]);effects.set_ylabel("Balance A/B menos reuso (puntos)")
    effects.set_title("Ventaja al cabo de 64 partidas · tres configuraciones de plazas",loc="left",weight="bold")
    effects.legend(frameon=False,ncol=2,loc="upper right",fontsize=9)
    for ax in (bars,curves,effects):
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Decisiones y aprendizaje del controlador integrado en ligas nuevas",fontsize=15,weight="bold")
    fig.savefig(OUT/"decisiones_y_aprendizaje.png",dpi=155)
    plt.close(fig)

def write(r,d,u,aud,ia):
    up=u["panels"];rp=r["panels"];dp=d["panels"]
    parts=["# Phase 7.2-R2 · Un controlador que elige entre reusar, copiar y explorar",
           "**El mismo controlador eligió las tres acciones en ligas autónomas y cumplió los criterios de la integración en dos paneles nuevos.** Con espacio para conservar A, casi siempre abrió una rama exploratoria si la consigna exigía invertir la flecha. Prefirió copiar si la mitad de las respuestas anteriores seguía siendo útil y reusó con más frecuencia si toda la estrategia anterior seguía funcionando. Los pesos de ambos jugadores se actualizaban durante la competición. [Protocolo de la integración](INTEGRACION.md) · [Controlador congelado](artifacts/integrado.json)",
           "## La primera decisión y sus consecuencias",
           "La comparación usa exactamente los mismos nacimientos y flechas al variar qué respuesta recompensa B. Cada panel contiene 64 ligas emparejadas por mundo. Se prueban sus dos miembros y tres configuraciones físicas. En la tabla se incluyen las dos configuraciones en que A puede conservar su ruta. Cada emisión de P / R muestra los resultados del principal y de la réplica. Los 256 casos por panel son observaciones agrupadas en 64 ligas."]
    rows=[]
    for w in ("continua","parcial","opuesta","giro"):
        policies=[up[p][w]["preservable"]["arms"]["integrado"] for p in U]
        def pct(a):
            return pair([100*v["initial"].get(a,0)/sum(v["initial"].values()) for v in policies],1)
        rows.append([NAME[w],pct("reusar"),pct("copia"),pct("explorar"),
                     pair([v["curve"][-1][0][0] for v in policies]),pair([v["curve"][-1][1][0] for v in policies])])
    parts+=[table(["Qué pide B","Reusar, %","Copiar, %","Explorar, %","A tras 64, %","B tras 64, %"],rows),
            "Al invertir la flecha, B comenzó con unos 25 % de aciertos al abrir la rama, subió a 44 % tras 16 partidas, llegó a 60–62 % tras 32 y terminó en 78,95 % y 82,94 %. A terminó en 91,27 % y 91,28 %. Con una sola plaza, el controlador reusó en las 512 oportunidades de cada panel de ese mundo. Conservó A en 91,57 % y 92,52 % y B quedó en 14,59 % y 10,21 %. Esta limitación importa al decidir el presupuesto de una vida.",
            "![Primera elección del controlador, adquisición de B y ventaja por escenario](artifacts/decisiones_y_aprendizaje.png)",
            "En la curva de adquisición, las líneas continuas representan el principal y las discontinuas la réplica. Las bandas representan IC95 % del principal. En la comparación inferior las barras muestran IC95 % de ligas emparejadas.",
            "## Cuánto ganó frente a seguir entrenando los pesos",
            "Balance es el promedio de A y B. En las consignas se mide en puntos porcentuales de acierto por decisión. En MorphoArena se promedian los puntos frente a los dos tipos de adversario. La tabla cubre las tres configuraciones iniciales con igual peso. Cada estimación se acompaña de su intervalo bootstrap percentil sobre 10 000 remuestreos de las ligas completas."]
    rows=[]
    for w in WORLDS:
        rows.append([NAME[w],*[ci(up[p][w]["todas"]["contrasts"]["reusar"][-1][3]) for p in U],
                     *[ci(up[p][w]["todas"]["contrasts"]["r2"][-1][3]) for p in U]])
    parts+=[table(["Mundo","Integrado menos reuso P","Integrado menos reuso R","Integrado menos R2 inicial P","Integrado menos R2 inicial R"],rows),
            "La ventaja más grande se replicó al invertir una respuesta adquirida. Cuando B seguía premiando la misma respuesta, el reuso simple obtuvo mayor balance. En transferencia parcial, incluyendo la configuración con una sola plaza, las diferencias frente a reusar abarcaron cero. El giro de 90° quedó fuera del ajuste y de la calibración. El integrado superó a reusar en ese giro y quedó por debajo del R2 inicial en el primer panel. Es una prueba de transferencia a otra regla de la misma familia. [Curvas completas, condiciones y comparadores](artifacts/integrado_resultado.json)",
            "## Qué parte de la ventaja procede de copiar",
            "El gemelo sincronizado abre una rama en las mismas oportunidades que el integrado. Si el integrado copia, el gemelo inicializa esa rama con las cuatro acciones equiprobables. Ambos pueden encontrarse después con estados diferentes. En las dos configuraciones con espacio para preservar A, el beneficio de copiar se observa tanto frente a ese gemelo como frente al controlador R2 inicial."]
    rows=[]
    for key,label in (("r2","Integrado menos R2 inicial"),("gemelo_uniforme","Integrado menos exploración sincronizada"),
                      ("reusar","Integrado menos reuso"),("directo","Integrado menos el reajuste directo")):
        rows.append([label,*[ci(up[p]["parcial"]["preservable"]["contrasts"][key][-1][3]) for p in U]])
    parts+=[table(["Transferencia parcial a 64 partidas","Principal [IC95 %]","Réplica [IC95 %]"],rows),
            "El margen elegido para autorizar la copia fue cero puntos. El modelo aprendió a estimar su ventaja sobre las otras dos opciones. El algoritmo exige además que la etiqueta propuesta carezca de rama residente y que la víctima permita conservar las otras rutas. La recomendación se refiere a esta combinación de aprendizaje y restricciones físicas. En los tres mundos originales los límites inferiores de la diferencia frente al R2 inicial superaron −3 para A y para el balance en los dos paneles. [Selección del margen en ligas de desarrollo](artifacts/integrado.json)",
            "## Cómo se llegó al controlador único",
            "**Primera confirmación.** Se entrenaron estimadores de la ganancia futura en A y B con gemelos de desarrollo y se congeló el mejor disparador antes de abrir las ligas. Se compararon seis brazos, incluyendo el R1 histórico, una regla de novedad y capacidad, un selector reajustado sin la opción de explorar y una copia sincronizada. El R2 inicial superó a reusar en balance al invertir por 22,55 y 22,25 puntos. En la primera oportunidad con espacio, la diferencia de frecuencia de explorar entre señal opuesta y compatible fue de 96,88 y 100 puntos porcentuales. Al promediar ambas reglas de pago, superó a la regla sencilla por 1,97 y 2,92 puntos en ese estrato. En el enfrentamiento directo final contra el brazo de reuso, obtuvo 82,02 y 82,55 puntos competitivos en la tarea de invertir, sobre una escala donde 50 representa empatar. [Diseño principal](PROTOCOL.md) · [Resultados del R2 inicial](artifacts/resultados.json)",
            "Al ocultar únicamente la recompensa de los cuatro primeros encuentros del cambio, los mundos opuesto y compatible produjeron estados, sensores y decisiones exactamente iguales en los 768 pares auditados. El R2 inicial eligió explorar en ambos mundos en todos los casos con A preservable de ese control. Las recompensas anteriores eran necesarias para la separación observada. También se verificó que los actores vieron las mismas flechas y señales al cambiar la regla de pago. [Auditoría causal y de reproducción](artifacts/auditoria.json)",
            "**Diagnóstico de copia.** El R2 inicial escogió entre reusar y explorar en todas sus ligas de confirmación. En un estudio aparte se mantuvo la respuesta correcta en dos direcciones y se cambió en las otras dos. Desde el mismo checkpoint con una plaza libre se asignó una única acción y se entrenó 64 partidas frente a un compañero que también aprendía. La ventaja de copiar frente a explorar fue de 6,10 y 5,10 puntos en balance. Frente a reusar fue de 2,18 y 2,46. Al añadir gemelos de este caso al entrenamiento, el reajustado eligió copiar en 113 y 115 de 128 encuentros y superó a su ablación sin copia por 1,99 y 2,52 puntos. [Prerregistro del diagnóstico](TRANSFERENCIA_PARCIAL.md) · [Resultados por intervención y corte](artifacts/parcial_resultado.json)",
            "**Confirmación integrada.** Se combinaron los dos estimadores congelados y se calibró sólo el margen para aceptar una copia en nuevas ligas. La prueba final permitió cuatro oportunidades a cada jugador en cinco mundos. Se preespecificó que el integrado debía ganar en parcial frente al R2 inicial y frente al gemelo uniforme cuando A era preservable, conservar las prestaciones originales dentro de tres puntos y usar efectivamente las tres acciones. Los dos paneles cumplieron esos criterios. [Protocolo](INTEGRACION.md) · [Resultado y comprobaciones por panel](artifacts/integrado_resultado.json)",
            "## Alcance y coste",
            "Cada jugador emplea dos cabezales sobre la misma base, 32 coeficientes corporales activos por decisión y entre una y dos ramas residentes con sitio para una copia fría. El cuerpo puede almacenar hasta 64 coeficientes. Copiar y explorar usan el mismo tamaño y asignador. Los sensores y los dos estimadores del controlador tienen un coste adicional al cuerpo. El soporte público retiene 64 vectores de seis valores y cuatro trayectorias resumidas de 40 pasos. El selector se consulta cuatro veces por vida de liga. Los árboles se entrenan en desarrollo y permanecen congelados durante el examen; los pesos del jugador y del rival continúan cambiando en la liga.",
            "Las cuatro consignas comparten un lector pequeño y explícito. MorphoArena agrega un juego espacial genuinamente interactivo. La periodicidad de las oportunidades, la capacidad física y la regla que protege rutas forman parte del diseño. Los resultados sostienen la selección de inicialización bajo esas condiciones. Queda abierta la pregunta de si el controlador conserva esa especialización al pasar después por una secuencia larga de tareas nuevas sin reiniciar al jugador.",
            f"Se ejecutaron {count(r['total_games'])} partidas en el estudio principal, {count(d['total_games'])} en el diagnóstico parcial y {count(u['total_games'])} en la integración. El total de {count(r['total_games']+d['total_games']+u['total_games'])} incluye entrenamiento, evaluaciones y controles emparejados. El tamaño independiente de cada panel final es de 64 ligas por mundo. La auditoría volvió a juzgar {count(aud['rejudged_endpoints'])} checkpoints del estudio principal, {count(aud['partial_rejudged_endpoints'])} del diagnóstico y {count(ia['refrozen_endpoints'])} de la integración. Para esta última también recalculó {count(ia['verified_decisions'])} decisiones y reprodujo {ia['full_group_replays']} grupos completos desde el nacimiento. [Auditoría de integración](artifacts/integracion_auditoria.json) · [Uso y reproducción](README.md)"]
    atomic_text(ROOT/"RESULTS.md","\n\n".join(parts)+"\n")

def report(workers):
    end=OUT/"cierre.json"
    if end.exists():
        verify(end)
        audit(workers)
        return
    r=analyze()
    d=run_partial(workers)
    u=run_integration(workers)
    aud=audit(workers)
    ia=load_json(OUT/"integracion_auditoria.json")
    draw(u)
    write(r,d,u,aud,ia)
    seal(end,[OUT/f for f in ("confirmacion_sello.json","parcial_sello.json","integracion_sello.json","auditoria.json",
              "integracion_auditoria.json","resultados.json","integrado_resultado.json","decisiones_y_aprendizaje.png")]+
             [ROOT/f for f in ("RESULTS.md","README.md","report_r2.py","results_r2.py","evidence_r2.py","audit_union_r2.py")])
    print("Informe completo, política integrada y auditorías sellados.",flush=True)
