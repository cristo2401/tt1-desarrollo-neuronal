"""Construye el informe y la figura desde los recuentos verificados."""
from hashlib import sha256
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
data=json.loads((HERE/"resultados.json").read_text())
design=json.loads((HERE/"seleccion.json").read_text())
assert data["selection_sha256"]==sha256((HERE/"seleccion.json").read_bytes()).hexdigest()
assert design["protocol_sha256"]==sha256((HERE/"PROTOCOLO.md").read_bytes()).hexdigest()
rows=data["summary"]
chosen=rows[data["selected_index"]]
base=rows[0]
classes=data["classes"]
assert len(data["rows"])==3*33*5 and [r["dose"] for r in rows]==[0,.25,.5,.75,1]
assert max(r["max_logit_error"] for r in data["rows"])<1e-4

def f(n, decimals=2):
    return f"{n:.{decimals}f}".replace(".",",")
def signed(n):
    return ("+" if n>0 else "−" if n<0 else "")+f(abs(n))
def integer(n):
    return f"{n:,}".replace(",",".")
def diff(r):
    return np.array(r["damage"]["by_class"])-np.array(base["damage"]["by_class"])

doses=[int(100*r["dose"]) for r in rows]
selected=int(100*chosen["dose"])
ref=base["damage"]["accuracy"]
final=chosen["damage"]["accuracy"]
saved=base["params"]-chosen["params"]
reduction=100*saved/base["params"]
g=diff(chosen)
worst=int(g.argmin())
ci=data["selected_delta_ci"]

fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.6),width_ratios=(1.12,1))
fig.subplots_adjust(left=.075,right=.965,top=.82,bottom=.20,wspace=.32)
fig.suptitle("Qué conserva una red al podarla en Fashion-MNIST",x=.073,y=.962,ha="left",fontsize=18,fontweight="bold")
blue="#007577";orange="#AD5127"
for method,label,color,marker,style in (("damage","Por daño estimado",blue,"o","-"),("random","Al azar",orange,"s","--")):
    vals=[r[method]["accuracy"] for r in rows]
    ax.plot(doses,vals,style,marker=marker,markersize=6,linewidth=2.4,color=color,label=label)
ax.set(title="Acierto en las diez prendas",xlabel="Neuronas retiradas de cada capa oculta (%)",ylabel="Acierto (%)",xlim=(-3,103),ylim=(0,100),xticks=doses)
ax.legend(loc="lower left",frameon=False)
ax.grid(axis="y",alpha=.2)
order=np.argsort(g)
bx.barh(np.arange(10),g[order],color=[blue if v>=0 else orange for v in g[order]],height=.65)
bx.set_yticks(np.arange(10),[classes[i] for i in order])
bx.set(title=f"Cambio por prenda al podar el {selected} % por daño",xlabel="Variación del acierto (puntos porcentuales)")
bx.axvline(0,color="#354552",linewidth=.8)
bx.grid(axis="x",alpha=.16)
for panel in (ax,bx):
    panel.set_axisbelow(True)
    panel.spines[["top","right"]].set_visible(False)
    panel.title.set_fontsize(12)
    panel.title.set_fontweight("bold")
fig.text(.074,.06,f"Tres redes congeladas · 9.000 imágenes internas · 32 órdenes aleatorios por red · Dosis elegida en validación: {selected} %",fontsize=10,color="#3e5060")
fig.savefig(HERE/"curva.png",dpi=165,facecolor="white")
plt.close(fig)

report=["# Poda de redes ya entrenadas en Fashion-MNIST","",
        f"Retirar el **{selected} % de las neuronas de cada capa oculta** redujo el modelo de **{integer(base['params'])} a {integer(chosen['params'])} parámetros**. Son {integer(saved)} parámetros menos ({f(reduction)} %). El acierto medio pasó de **{f(ref)} % a {f(final)} %** ({signed(final-ref)} puntos porcentuales, intervalo emparejado del 95 % de {signed(ci[0])} a {signed(ci[1])}). La poda al azar a la misma anchura obtuvo {f(chosen['random']['accuracy'])} %.","",
        "![Curva de poda y variación por clase](curva.png)","","## Curva de acierto en el examen interno","",
        "| Neuronas retiradas en cada capa | Parámetros restantes | Acierto por daño | Acierto al azar | Diferencia daño menos azar |","|---:|---:|---:|---:|---:|"]
for r in rows:
    a,b=r["damage"]["accuracy"],r["random"]["accuracy"]
    report.append(f"| {int(100*r['dose'])} % | {integer(r['params'])} | {f(a)} % | {f(b)} % | {signed(a-b)} pp |")
report+=["","Cada porcentaje es una media de tres redes densas de dos capas ocultas (512 y 256 neuronas). Los controles aleatorios promedian 32 órdenes por red. Al 100 % se retiraron las dos capas ocultas y sólo quedaron diez sesgos de salida. Cada modelo predijo siempre la misma clase y acertó 900 de las 9.000 imágenes balanceadas.","",
         "## Elección de la dosis y distribución del daño","",
         "Se fijó un límite de pérdida de un punto en validación para cada red. Al 25 % las tres cumplieron. Al 50 % las caídas en validación fueron de "+", ".join(f(v["validation"][0]-v["validation"][2]) for v in design["runs"].values())+" puntos, respectivamente. La selección se guardó antes de evaluar el examen interno.",
         "",f"En la dosis elegida, la clase con mayor pérdida media fue **{classes[worst].lower()}** ({signed(g[worst])} puntos). El límite de selección se aplicó al acierto global en validación. Estos resultados por clase son descriptivos.","",
         "| Clase | Red intacta | Poda por daño | Cambio | Poda al azar |","|---|---:|---:|---:|---:|"]
for i,c in enumerate(classes):
    report.append(f"| {c} | {f(base['damage']['by_class'][i])} % | {f(chosen['damage']['by_class'][i])} % | {signed(g[i])} pp | {f(chosen['random']['by_class'][i])} % |")
report+=["","## Cómo se obtuvo","","Se usaron los mismos tres checkpoints de la diapositiva 12 y una nueva muestra de calibración de 1.000 imágenes. El daño es el aumento positivo medio de la pérdida cuando se anula una neurona. El método recalcula el orden al compactar las capas. Para ambas estrategias se eliminaron físicamente filas y columnas y se contrastaron sus salidas con las de los pesos enmascarados. Los pesos supervivientes conservaron sus valores. El método y las semillas constan en el [protocolo](PROTOCOLO.md).",
         "","Se usaron 9.000 imágenes de validación y 9.000 imágenes distintas para el examen interno. Esta última partición ya se había usado para estudiar los mismos modelos. El intervalo se calcula sobre imágenes emparejadas y es condicional a los tres checkpoints. El informe anterior obtuvo 88,73 % con poda al 25 %. Esta repetición cambia la muestra utilizada para estimar el daño y promedia más órdenes aleatorios. [Estudio previo](../RESULTS.md).",
         "","El 99,00 % recordado corresponde a la clasificación de dígitos MNIST con una CNN en otra prueba. [Comparación de las redes convolucionales](../../../phase5_5/vision_transfer/cnn_controller/RESULTS.md).","","[Resultados por checkpoint, clase, método y dosis](resultados.json) · [Selección y máscaras](seleccion.json). Para reproducir desde esta carpeta, ejecutar primero `mamba run -n ml-repro-pytorch python experimento.py` y después `mamba run -n ml-repro-pytorch python informe.py`."]
(HERE/"RESULTADOS.md").write_text("\n".join(report)+"\n")
