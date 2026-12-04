"""Audita los dos brazos reconstruidos y resume su curva de eliminación de canales."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reconstruir import HERE, SEEDS, ARMS, hashfile, partition, read_images
from podar import DOSES, ids_hash

def read(path):
    return json.loads(path.read_text())

def fmt(v,d=2):
    return f"{v:.{d}f}".replace(".",",")

def dose_name(v):
    return f"{v*100:g}".replace(".",",")+" %"

def signed(v):
    return ("+" if v>0 else "−" if v<0 else "")+fmt(abs(v))

def integer(v):
    return f"{v:,.0f}".replace(",",".")

_,labels=read_images("cifar100")
exam=partition(labels,100)[2]
counts=np.bincount(labels[exam],minlength=100)
assert np.all(counts==50)
selection=read(HERE/"seleccion.json")
out={}
for arm in ARMS:
    results=[read(HERE/"evaluacion"/f"{seed}_{arm}.json") for seed in SEEDS]
    train=[read(HERE/"pesos"/f"{seed}_{arm}.json") for seed in SEEDS]
    cals=[read(HERE/"calibracion"/f"{seed}_{arm}.json") for seed in SEEDS]
    assert all(r["exam_hash"]==ids_hash(exam) and r["selection"]==hashfile(HERE/"seleccion.json") for r in results)
    assert all(t["events"]==t["historical_events"] and t["params"]==t["historical_params"] for t in train)
    chosen=selection[arm]["index"]
    safe=0
    for k in range(1,len(DOSES)):
        if any(c["val_hits"][k]<c["val_hits"][0]-10 for c in cals):
            break
        safe=k
    assert safe==chosen
    summary=[]
    for d in DOSES:
        records=[row for r in results for row in r["rows"] if row["dose"]==d]
        damage=[x for x in records if x["order"]==-1]
        random=[x for x in records if x["order"]>=0]
        assert len(damage)==5 and len(random)==160
        for i,r in enumerate(results):
            same=[v for v in r["rows"] if v["dose"]==d]
            assert len({v["params"] for v in same})==1 and len({v["order"] for v in same})==33
            assert all(sum(v["per_class"])==v["hits"] for v in same)
        summary.append(dict(dose=d,damage=np.mean([x["hits"] for x in damage])/50,
                            random=np.mean([x["hits"] for x in random])/50,
                            widths=damage[0]["widths"],params=[x["params"] for x in damage],
                            damage_class=(np.mean([x["per_class"] for x in damage],axis=0)*2).tolist(),
                            random_class=(np.mean([x["per_class"] for x in random],axis=0)*2).tolist()))
    assert np.isclose(summary[0]["damage"],np.mean([r["native_hits"] for r in results])/50)
    assert summary[-1]["damage"]==summary[-1]["random"]==1
    delta=np.mean([np.load(HERE/"evaluacion"/f"{seed}_{arm}.npy") for seed in SEEDS],axis=0)
    assert np.isclose(100*delta.mean(),summary[chosen]["damage"]-summary[0]["damage"],atol=1e-5)
    rng=np.random.default_rng(76321)
    draws=np.zeros(10000)
    for c in range(100):
        group=delta[labels[exam]==c]
        draws+=group[rng.integers(0,len(group),(len(draws),len(group)))].sum(1)
    out[arm]=dict(summary=summary,selected=DOSES[chosen],ci=np.quantile(draws/50,[.025,.975]).tolist(),
                  published=np.mean([t["historical_hits"] for t in train])/50,
                  rebuilt=np.mean([t["correct"] for t in train])/50,
                  historical_hits=[t["historical_hits"] for t in train],
                  intact_hits=[r["native_hits"] for r in results],
                  val_first_loss=[(c["val_hits"][0]-c["val_hits"][1])/10 for c in cals])
(HERE/"resultados.json").write_text(json.dumps(out,indent=2)+"\n")
fig,axs=plt.subplots(1,2,figsize=(11.7,4.8),sharey=True)
fig.subplots_adjust(left=.068,right=.98,top=.77,bottom=.22,wspace=.13)
fig.suptitle("¿Qué acierto conserva la CNN al podar sus canales?",x=.066,y=.965,ha="left",fontsize=17,fontweight="bold")
for ax,arm,label in zip(axs,ARMS,("CNN con ramas y controlador anterior","CNN fija convencional"),strict=True):
    rows=out[arm]["summary"]
    for m,title,color,shape,style in (("damage","Por daño estimado","#006f73","o","-"),("random","Al azar","#b15428","s","--")):
        ax.plot([r["dose"]*100 for r in rows],[r[m] for r in rows],marker=shape,linestyle=style,
                label=title,color=color,linewidth=2.2,markersize=5)
    ax.set(title=label,xlabel="Canales retirados por capa (%)",xlim=(-2,102),ylim=(0,45),xticks=[0,25,50,75,100])
    ax.grid(axis="y",alpha=.22); ax.spines[["top","right"]].set_visible(False)
axs[0].set_ylabel("Acierto en CIFAR-100 (%)")
axs[1].legend(loc="upper right",frameon=False)
fig.text(.068,.05,"Cinco semillas por arquitectura · 5.000 imágenes internas · 32 órdenes al azar por semilla · Pesos congelados durante la poda",fontsize=9.5)
fig.savefig(HERE/"curvas.png",dpi=155)
plt.close(fig)
a,b=[out[k] for k in ARMS]
rows=["# Poda de la CNN de CIFAR-100 que alcanzó el 40,47 %","",
      f"La campaña original obtuvo {fmt(a['published'])} % para la CNN residual con el selector de secuencias y {fmt(b['published'])} % para la CNN convencional. Al reconstruir las cinco semillas se obtuvieron {fmt(a['rebuilt'])} % y {fmt(b['rebuilt'])} %. Los cinco donantes, los índices de las imágenes, los flujos, las decisiones de crecimiento y los tamaños finales coinciden con los registros originales. Los pesos de estos dos brazos se reconstruyeron porque en la campaña se había guardado otro selector. El conjunto de referencia contiene 5.000 imágenes internas con clases mezcladas.","",
      "![Acierto de ambas arquitecturas a cada dosis](curvas.png)","","| Canales retirados por capa (nominal) | Canales conservados | CNN con ramas, por daño | CNN con ramas, al azar | CNN fija, por daño | CNN fija, al azar |","|---:|---|---:|---:|---:|---:|"]
for x,y in zip(a["summary"],b["summary"],strict=True):
    rows.append("| "+dose_name(x["dose"])+" | "+" / ".join(map(str,x["widths"]))+" | "+" | ".join(fmt(r[m])+" %" for r in (x,y) for m in ("damage","random"))+" |")
rows+=["","## Cuánto se pudo retirar","","La dosis se eligió en 1.000 imágenes de validación antes de abrir la evaluación de poda. Se exigió una pérdida máxima de un punto porcentual en cada semilla. Los puntos inferiores al 25 % son proporciones nominales redondeadas a canales enteros. Los recuentos corresponden a parámetros físicamente presentes en el cuerpo, las ramas y el clasificador, según la definición de la campaña original. El selector externo se contabiliza aparte.",""]
for arm,title in zip(ARMS,("CNN con ramas","CNN fija"),strict=True):
    o=out[arm]; base=o["summary"][0];q=next(r for r in o["summary"] if r["dose"]==.25)
    sel=next(r for r in o["summary"] if r["dose"]==o["selected"])
    discount=100*(1-np.mean(q["params"])/np.mean(base["params"]))
    rows.extend([f"**{title}.** Se eligió {dose_name(o['selected'])}. El cambio de acierto a esa dosis fue {signed(sel['damage']-base['damage'])} puntos. En el primer nivel positivo, las pérdidas en validación por semilla fueron "+", ".join(fmt(v,1) for v in o["val_first_loss"])+" puntos.",
                 "",f"Al retirar el 25 % de los canales, el acierto por daño cayó {fmt(base['damage']-q['damage'])} puntos. Los modelos pasaron de {integer(np.mean(base['params']))} a {integer(np.mean(q['params']))} parámetros en promedio (ahorro medio de {integer(np.mean(base['params'])-np.mean(q['params']))}, {fmt(discount)} % del total agregado).",""])
rows+=["## Alcance","","El 24,55 % informado antes pertenecía a las MLP que crecieron en otra prueba. Aquí se podan canales del extractor convolucional y sus conexiones al clasificador. Las rutas se fijan por lote según el controlador intacto y las ramas conservan sus dimensiones internas en las dosis parciales. El ranking de daño se obtiene por ablación de un canal sobre 1.000 imágenes de entrenamiento y se mantiene fijo para toda la curva. Esta prueba mide el daño inmediato; no incluye recuperación con entrenamiento. Al retirar todos los canales del extractor y su entrada al clasificador bastan cien sesgos para reproducir la salida constante. En los niveles intermedios se comprobó la concordancia con la versión enmascarada.","",
       "La partición interna ya fue usada antes para publicar el acierto intacto. Se ha mantenido separado el examen oficial de CIFAR-100. [Protocolo](PROTOCOLO.md) · [Resultados originales](../../../phase5_5/vision_transfer/cnn_controller/RESULTS.md) · [Resultados por arquitectura y clase](resultados.json) · [Selección en validación](seleccion.json)."]
(HERE/"RESULTADOS.md").write_text("\n".join(rows)+"\n")
