"""Valida los recuentos y publica la comparación sin redondear antes de agregar."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
def read(name): return json.loads((HERE/name).read_text())
def pct(x,places=2): return f"{x:.{places}f}".replace(".",",")
def signed(x): return ("+" if x>0 else "−" if x<0 else "")+pct(abs(x))
def integer(x): return f"{x:,.0f}".replace(",",".")
def dose(x): return f"{x*100:g}".replace(".",",")+" %"

tests={}
for key in ("fashion","cifar100","cifar100_fina"):
    record=read(f"{key}_resultados.json")
    plan=read(f"{key}_seleccion.json"); plans=plan["runs"]
    assert sha256((HERE/f"{key}_seleccion.json").read_bytes()).hexdigest()==record["selection_hash"]
    assert sha256((HERE/"PROTOCOLO.md").read_bytes()).hexdigest()==plan["protocol"]
    if key.endswith("_fina"):
        assert sha256((HERE/"AMPLIACION.md").read_bytes()).hexdigest()==plan["addendum"]
    selected=0
    for j in range(1,len(record["summary"])):
        if any(v["validation"][j]-v["validation"][0]<-1-1e-8 for v in plans.values()):
            break
        selected=j
    assert selected==plan["selected_index"]==record["selected_index"]
    for r in record["summary"]:
        for m in ["damage","random"]:
            raw=[v for v in record["rows"] if v["dose"]==r["dose"] and v["method"]==m]
            assert len(raw)==len(plans)*(32 if m=="random" else 1)
            assert all(sum(v["class_hits"])==v["correct"] for v in raw)
            assert np.isclose(mean(v["correct"] for v in raw)*100/record["examples"], r[m]["accuracy"])
            for v in raw:
                assert v["params"]==r["params"][list(plans).index(v["run"])]
    tests[key]=record
f,c,fine=[tests[k] for k in ("fashion","cifar100","cifar100_fina")]
for endpoint in [0,.25]:
    assert next(r for r in fine["summary"] if r["dose"]==endpoint)==next(r for r in c["summary"] if r["dose"]==endpoint)
previous=read("../experimento_fashion_mnist/resultados.json")
assert f["summary"][0]["damage"]["by_class"]==previous["summary"][0]["damage"]["by_class"]

fig,axs=plt.subplots(1,2,figsize=(12,5.1))
fig.subplots_adjust(left=.073,right=.977,bottom=.22,top=.78,wspace=.26)
fig.suptitle("¿Cuánto acierto se conserva al podar una red?",x=.073,y=.97,ha="left",fontsize=18,fontweight="bold")
for ax,record,title,top in zip(axs,(f,c),("Fashion-MNIST · tres redes","CIFAR-100 · cinco redes que crecieron"),(100,30),strict=True):
    if record is c:
        series=fine["summary"]+[r for r in c["summary"] if r["dose"]>.25]
        chosen=fine["summary"][fine["selected_index"]]
    else:
        series=record["summary"]; chosen=series[record["selected_index"]]
    for method,label,color,marker,style in [("damage","Por daño estimado","#006F70","o","-"),("random","Al azar","#A84E27","s","--")]:
        ax.plot([r["dose"]*100 for r in series],[r[method]["accuracy"] for r in series],style,marker=marker,
                markersize=4.5,linewidth=2,color=color,label=label)
    x,y=chosen["dose"]*100,chosen["damage"]["accuracy"]
    ax.scatter([x],[y],s=110,marker="o",facecolor="none",edgecolor="#151F35",linewidth=1,zorder=5)
    ax.annotate("Elegida: "+dose(chosen["dose"]),(x,y),xytext=(x+9,y+top*.056),
                fontsize=9,arrowprops=dict(arrowstyle="-",color="#40505E"))
    ax.set(xlabel="Neuronas retiradas por capa (%)",ylabel="Acierto (%)",title=title,
           xticks=[0,25,50,75,100],ylim=(0,top),xlim=(-2.5,102.5))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
axs[0].legend(loc="lower left",frameon=False)
fig.text(.073,.055,"Pesos congelados. Azar: 32 órdenes por red. Los puntos de CIFAR-100 entre 0 y 25 % corresponden al análisis exploratorio.",fontsize=10,color="#415361")
fig.savefig(HERE/"curvas.png",dpi=155,facecolor="white")
plt.close(fig)

lines=["# Qué margen de poda conservan Fashion-MNIST y CIFAR-100","",
       "Se midieron las mismas redes densas de Fashion-MNIST de la prueba anterior y las cinco redes densas del experimento de crecimiento en CIFAR-100. Todos los pesos supervivientes conservaron su valor. El acierto es el porcentaje de imágenes clasificadas correctamente, con igual número de imágenes por clase.","",
       "![Curvas de precisión y poda](curvas.png)","","## Comparación principal","",
       "| Neuronas retiradas en cada capa oculta | Fashion por daño | Fashion al azar | CIFAR-100 por daño | CIFAR-100 al azar |","|---:|---:|---:|---:|---:|"]
for a,b in zip(f["summary"],c["summary"],strict=True):
    lines.append("| "+dose(a["dose"])+" | "+" | ".join(pct(v[m]["accuracy"])+" %" for v in (a,b) for m in ("damage","random"))+" |")
lines+=["","En Fashion-MNIST, el 25 % volvió a ser la mayor dosis probada que costó como máximo un punto en validación a cada red. El acierto por daño pasó de "+pct(previous["summary"][1]["damage"]["accuracy"])+" % en la ejecución anterior a "+pct(f["summary"][1]["damage"]["accuracy"])+" % en la réplica. Cambiaron los ejemplos de calibración y las permutaciones, con los mismos pesos y el mismo examen interno.","",
        "En la escala principal de CIFAR-100 sólo pasó la red intacta. Al 25 %, la poda por daño perdió "+pct(c["summary"][0]["damage"]["accuracy"]-c["summary"][1]["damage"]["accuracy"])+" puntos y superó al azar por "+pct(c["summary"][1]["damage"]["accuracy"]-c["summary"][1]["random"]["accuracy"])+" puntos. Al 50 %, la media al azar fue ligeramente mayor. En ambos conjuntos, la retirada total dejó sólo los sesgos de salida y cada red predijo una clase para todas las imágenes.","",
        "## CIFAR-100 por debajo del 25 %","",
        "Tras observar la curva principal se fijaron más niveles, con los mismos cinco modelos y las mismas particiones. Se reprodujeron las máscaras, el acierto y los parámetros de los extremos del 0 y del 25 %. La regla de un punto en cada modelo eligió el "+dose(fine["summary"][fine["selected_index"]]["dose"])+" nominal. Este resultado es exploratorio.","",
        "| Poda nominal | Acierto por daño | Acierto al azar |","|---:|---:|---:|"]
for r in fine["summary"]:
    lines.append(f"| {dose(r['dose'])} | {pct(r['damage']['accuracy'])} % | {pct(r['random']['accuracy'])} % |")
lines+=["","## Parámetros y acierto en la dosis elegida",""]
for rec,title in ((f,"Fashion-MNIST"),(fine,"CIFAR-100, escala fina")):
    base=rec["summary"][0];end=rec["summary"][rec["selected_index"]]
    change=end["damage"]["accuracy"]-base["damage"]["accuracy"]
    ratios={}
    for p0,p1 in zip(base["params"],end["params"],strict=True):
        ratios[(p0,p1)]=ratios.get((p0,p1),0)+1
    lines+=["### "+title,"",f"La elección fue {dose(end['dose'])}. El acierto fue de {pct(base['damage']['accuracy'])} % a {pct(end['damage']['accuracy'])} % ({signed(change)} puntos, IC del 95 % de {signed(rec['ci'][0])} a {signed(rec['ci'][1])}). Al azar fue de {pct(end['random']['accuracy'])} % a la misma dosis.",""]
    for (p0,p1),n in sorted(ratios.items(),reverse=True):
        lines.append(f"- {n} de {rec['n_models']} modelos. De {integer(p0)} a {integer(p1)} parámetros. Se retiraron {integer(p0-p1)} ({pct(100*(p0-p1)/p0)} %).")
    changes=np.array(end["damage"]["by_class"])-base["damage"]["by_class"]
    i=int(changes.argmin())
    lines+=["",f"La categoría con mayor caída media fue «{rec['classes'][i]}» ({signed(changes[i])} puntos). El criterio de selección se aplicó al conjunto de imágenes en cada modelo. Los resultados de las clases individuales son descriptivos.",""]
lines+=["## Datos e interpretación","",
        "Fashion-MNIST usó tres MLP de dos capas ocultas, una nueva calibración de 1.000 prendas disjunta de la anterior, 9.000 imágenes para elegir dosis y otras 9.000 para evaluar. CIFAR-100 usó las cinco MLP adaptativas de la fase 3.5, una calibración de 10.000 imágenes de entrenamiento y dos particiones internas distintas de 5.000 para elegir y evaluar. La curva de CIFAR usa la validación histórica para la evaluación final de la poda. El 23,72 % de la diapositiva 11 es de otra partición, el examen oficial histórico. Los modelos y las tareas difieren entre conjuntos. La diferencia en tolerancia observada no permite atribuir su causa exclusivamente al crecimiento o al número de clases.",
        "","Los intervalos son de remuestreo estratificado de imágenes emparejadas, condicionales a estos checkpoints. Las medidas se hicieron sin reentrenamiento. El 2,5 % de CIFAR-100 es nominal y se redondeó al número entero de neuronas más cercano al ancho resultante. No se usaron datos del test oficial para elegir umbrales ni para construir estas curvas.","",
        "[Protocolo principal](PROTOCOLO.md) · [Ampliación exploratoria](AMPLIACION.md) · [Resultados Fashion-MNIST por modelo y clase](fashion_resultados.json) · [Resultados CIFAR-100 por modelo y clase](cifar100_resultados.json) · [Curva fina de CIFAR-100](cifar100_fina_resultados.json) · [Experimento Fashion-MNIST anterior](../experimento_fashion_mnist/RESULTADOS.md)","",
        "Para reproducir en el entorno mamba ml-repro-pytorch, ejecutar medir.py primero con fashion, después con cifar100 y después con cifar100_fina. Ejecutar informe.py para reconstruir el informe y la figura."]
(HERE/"RESULTADOS.md").write_text("\n".join(lines)+"\n")
