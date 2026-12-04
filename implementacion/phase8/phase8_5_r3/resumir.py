"""Análisis emparejado; cada genealogía contribuye un dato a cada contraste."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
OUT = HERE/"artifacts"
ARMS = ("None", "0.025", "0.1", "0.25", "0.5")
DOSES = (0,.25,.5,.75,1.)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def interval(values):
    v = np.asarray(values).reshape(16,4).mean(1)
    rad = t.ppf(1-.05/8,15)*v.std(ddof=1)/4
    return [float(v.mean()-rad),float(v.mean()+rad)]


def aggregate():
    stamp = digest(OUT/"registro_arena.json")
    worlds = sorted([load(p) for p in (OUT/"mundos").glob("*.json")],key=lambda w:w["world"])
    assert [tuple(w["world"]) for w in worlds]==list(product(range(16),range(2),range(2)))
    assert all(w["stamp"]==stamp for w in worlds)
    alive, frozen = {}, []
    for arm in ARMS:
        rows=[w["arms"][arm] for w in worlds]
        delta=np.array([r["exams"]["864"][0]-w["arms"]["None"]["exams"]["864"][0] for r,w in zip(rows,worlds,strict=True)])
        for r in rows:
            assert 0<=r["logical"]<=r["allocated"]
        alive[arm]=dict(arrival=np.mean([r["exams"]["864"][0] for r in rows]),delta=delta.mean(),
                        ci=interval(delta),final=np.mean([r["exams"]["912"] for r in rows],axis=0).tolist(),
                        erased=sum(r["operations"].get("borra",0) for r in rows),
                        exposed=sum(r["operations"].get("borra",0)>0 for r in rows),
                        **{key:np.mean([r[key] for r in rows]) for key in ("seconds","allocated","logical","state_bytes")})
    for method in ("daño","azar"):
        for dose in DOSES:
            deltas,counts,eligible,allocated=[],[],[],[]
            for w in worlds:
                r,=[e for e in w["snapshot"] if (e["method"],e["dose"])==(method,dose)]
                base=w["arms"]["0.1"]["exams"]["864"]
                deltas.append(np.subtract(r["scores"],base))
                counts.append(r["cut"])
                eligible.append(r["eligible"])
                allocated.append(r["allocated"])
            worst=np.min(deltas,axis=1)
            frozen.append(dict(method=method,dose=dose,cut=np.mean(counts),eligible=np.mean(eligible),
                        weight_share=100*np.mean(2*np.asarray(counts)/allocated),avg=np.mean(deltas),
                        task_delta=np.mean(deltas,axis=0).tolist(),worst=np.mean(worst),ci=interval(worst),
                        severe=int((worst < -5).sum()),biggest=float(min(worst))))
    for w in worlds:
        snap=w["snapshot"]
        for k in (0,4):
            np.testing.assert_array_equal(snap[k]["scores"],snap[k+5]["scores"])
        assert snap[0]["scores"]==w["arms"]["0.1"]["exams"]["864"]
    return dict(alive=alive,frozen=frozen)


def scoped_report():
    summary=aggregate()
    (OUT/"arena_resumen.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    net=load(OUT/"redes.json")
    design=load(OUT/"seleccion.json")
    assert net["selection_sha256"]==digest(OUT/"seleccion.json") and len(net["rows"])==54
    bench=load(OUT/"rendimiento.json")
    assert len(bench["results"])==44
    assert all(len(row["block_us"])==21 for row in bench["results"])
    alive=summary["alive"]
    frozen=summary["frozen"]
    selected=net["selected"]
    def n(x,d=2):
        if abs(x)<.5*10**(-d):
            x=0.
        return f"{x:.{d}f}".replace(".",",")
    ci=lambda v:"["+n(v[0])+"; "+n(v[1])+"]"
    names={"None":"Conservar","0.025":"0,025","0.1":"0,10 vigente","0.25":"0,25","0.5":"0,50"}
    methods=("daño","magnitud","azar")
    curve=sorted(set(r["dose"] for r in net["rows"]))
    def subset(method,dose):
        return [r for r in net["rows"] if (r["method"],r["dose"])==(method,dose)]
    def accuracy(method,dose):
        return np.mean([r["accuracy"] for r in subset(method,dose)])
    def timing(device,batch,model):
        return next(r for r in bench["results"] if (r["device"],r["batch"],r["name"])==(device,batch,model))
    ref=subset("daño",0)[0]
    chosen=subset("daño",selected)
    current=alive["0.1"]; keep=alive["None"]
    inner=["# Estudio de poda · Phase 8.5-R3","",
        f"En 64 mundos, el organismo que aplicó la regla vigente alcanzó {n(current['arrival'])} % en A al regresar tras 720 partidas en otras tareas. Conservar todo dio {n(keep['arrival'])} %. En tres redes de visión entrenadas en Phase 1, la dosis elegida por validación retiró {n(100*selected,1)} % de las neuronas de cada capa oculta. El acierto medio en 9.000 imágenes de examen pasó de {n(accuracy('daño',0))} % a {n(accuracy('daño',selected))} %. En la arena se retiran contribuciones locales a una rama. En la red de visión se retiran neuronas y se compactan las matrices.","",
        "![Dosis, retención y despliegue](artifacts/dosis.png)","",
        "## Durante el aprendizaje","",
        "Cada fila recoge 64 vidas de 912 partidas. Se emparejaron las ofertas, la aleatoriedad de acción y los nacimientos entre hermanos. Los intervalos usan 16 genealogías como unidad independiente. Los borrados son eventos acumulados hasta volver a A. Un patrón puede aprenderse de nuevo.","",
        "| Daño permitido | A al volver (%) | Diferencia con conservar (IC simultáneo, puntos) | Mundos con borrado | Borrados | Coef. lógicos medios | CPU por vida (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for arm,r in alive.items():
        inner.append(f"| {names[arm]} | {n(r['arrival'])} | {n(r['delta'])} {ci(r['ci'])} | {r['exposed']}/64 | {r['erased']} | {n(r['logical'])} | {n(r['seconds']*1000,1)} |")
    passed=[names[a] for a in ARMS[1:] if alive[a]["ci"][0]>-2]
    inner+=["",f"Pasaron el margen predefinido de −2 puntos frente a conservar los umbrales {', '.join(passed)}. Con el umbral vigente el ahorro lógico medio fue {n(100*(1-current['logical']/keep['logical']),1)} %. La reserva media de coeficientes fue {n(current['allocated'])} frente a {n(keep['allocated'])}. El estado completo al final, serializado en JSON sin espacios, ocupó {n(current['state_bytes']/1024,1)} frente a {n(keep['state_bytes']/1024,1)} KiB. Incluye las experiencias que permiten estimar daño y reanudar la vida. La duración usa tiempo de CPU del proceso en esta implementación instrumentada. El tamaño serializado describe el checkpoint, no el RSS del proceso.","",
        "| Umbral | A final (%) | B final (%) | C final (%) |","|---|---:|---:|---:|"]
    for arm,r in alive.items():
        inner.append("| "+names[arm]+" | "+" | ".join(n(e) for e in r["final"])+" |")
    inner+=["","En esta arena conservar todo sigue siendo razonable cuando la prioridad es ahorrar recursos físicos. La regla por daño sirve cuando interesa retirar material con el menor coste funcional. Subir el umbral permite más operaciones, pero la diferencia en material retirado es pequeña. La prueba histórica con azar a igual dosis y eliminación de ramas se encuentra en [8.5-R2](../phase8_5_r2/RESULTS.md).","",
        "## El mismo organismo, una vez congelado","",
        "Se intervino el cuerpo exacto que iba a reencontrarse con A. La dosis es una fracción de los patrones residuales con suficiente experiencia y algún peso distinto de cero. Cada patrón ocupa dos posiciones. Se ordenaron una vez, se quitaron en conjunto y se restauró el original al cambiar de condición. El peor cambio se obtiene primero entre A, B y C de cada mundo y luego se promedia. «Caída >5» cuenta mundos con alguna habilidad que pierde más de cinco puntos.","",
        "| Dosis | Patrones retirados (media) | Posiciones retiradas / coef. reservados | Cambio medio, daño (puntos) | Peor habilidad, daño (IC simultáneo) | Caída >5 | Peor habilidad, azar |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for dose in DOSES:
        a,b=[r for r in frozen if r["dose"]==dose]
        inner.append(f"| {n(100*dose,0)} % | {n(a['cut'])} | {n(a['weight_share'],1)} % | {n(a['avg'])} | {n(a['worst'])} {ci(a['ci'])} | {a['severe']}/64 | {n(b['worst'])} |")
    limit=0.
    for r in [r for r in frozen if r["method"]=="daño"]:
        if r["ci"][0]<=-2: break
        limit=r["dose"]
    quarter=next(r for r in frozen if r["method"]=="daño" and r["dose"]==.25)
    inner+=["",f"La mayor dosis consecutiva que pasó el margen de −2 puntos en la peor habilidad media fue {n(100*limit,0)} %. Había {n(quarter['eligible'])} patrones evaluables por organismo. Al 25 % el caso individual más afectado perdió {n(-quarter['biggest'])} puntos. La protección del promedio permite excepciones individuales. Las dosis intermedias entre el 25 % y el 50 % quedan sin medir. Al suprimir el 100 %, ambos rankings producen exactamente el mismo resultado en cada mundo.","",
        "## Tres redes ya entrenadas en Fashion-MNIST","",
        "Los checkpoints finales recuperaron la precisión de validación publicada. Se usaron 1.000 imágenes de entrenamiento para puntuar neuronas, 9.000 de validación para fijar la dosis y otras 9.000 del conjunto meta para el examen. Los pesos supervivientes se copiaron directamente. El ranking por magnitud combina las normas de los pesos entrantes y salientes. La referencia de azar usó una permutación independiente por semilla.","",
        "| Reducción de anchura por capa | Parámetros | Daño (%) | Magnitud (%) | Azar (%) |","|---|---:|---:|---:|---:|"]
    for d in curve:
        inner.append("| "+n(d*100,1)+" % | "+str(subset("daño",d)[0]["params"])+" | "+" | ".join(n(accuracy(m,d)) for m in methods)+" |")
    labels=["camiseta/top","pantalón","suéter","vestido","abrigo","sandalia","camisa","zapatilla","bolso","botín"]
    by_class=np.mean([r["class_delta"] for r in chosen],axis=0)
    worst=int(np.argmin(by_class))
    inner+=["",f"Con {n(selected*100,1)} %, la diferencia media emparejada en examen fue {n(net['delta'])} puntos, IC 95 % {ci(net['ci'])}. El intervalo remuestrea imágenes dentro de clase y conserva juntas las predicciones de las tres redes. Es condicional a esos tres checkpoints. La clase con mayor deterioro medio fue {labels[worst]} ({n(by_class[worst])} puntos). El criterio de aceptación registrado se refiere al acierto global.","",
        "| Semilla CPU de Phase 1 | Validación completa → compacta (%) | Examen completo → compacto (%) |","|---|---:|---:|"]
    for run,seed in zip([r["run"] for r in chosen],(20260821,20260921,20261021),strict=True):
        ix=curve.index(selected)
        val=design["validation"][run]["daño"]["accuracy"]
        target=lambda d:next(r["accuracy"] for r in subset("daño",d) if r["run"]==run)
        inner.append(f"| {seed} | {n(val[0])} → {n(val[ix])} | {n(target(0))} → {n(target(selected))} |")
    level=chosen[0]
    inner+=["","## Ahorro físico al desplegar la red de visión","",
        f"Los pesos FP32 pasaron de {n(4*ref['params']/1048576,3)} a {n(4*level['params']/1048576,3)} MiB ({n(100*(1-level['params']/ref['params']),1)} % menos), el archivo de pesos de {n(ref['disk']/1048576,3)} a {n(level['disk']/1048576,3)} MiB y los MAC densos por imagen de {ref['mac']} a {level['mac']}. Al anular las columnas en la arquitectura completa se obtuvieron los mismos logits dentro de una diferencia máxima absoluta de {max(r['max_error'] for r in net['rows']):.2g} en las 54 evaluaciones. El archivo compartido contiene la red compacta de la primera semilla.","",
        f"CPU {bench['cpu']}, un hilo fijado al núcleo lógico {bench['core']}. GPU {bench['gpu']}. PyTorch {bench['torch']}, CUDA {bench['cuda']}. Entradas residentes y llamadas individuales sincronizadas. Cada cifra es la mediana de 21 bloques de 31 llamadas. El pico CUDA es incremental y excluye la entrada y el espacio persistente de la biblioteca. Los tiempos varían con la carga y los relojes del equipo.","",
        "| Equipo y lote | Completa (µs) | Con ceros (µs) | Compacta (µs) | Completa / compacta por bloque, mediana [Q1; Q3] | Pico CUDA completa → compacta (MiB) |","|---|---:|---:|---:|---:|---:|"]
    for dev,batch in product(("cpu","cuda"),(1,128)):
        orig,mask,comp=[timing(dev,batch,k) for k in ("original",f"ceros_{selected}",f"compacto_{selected}")]
        ratios=np.array(orig["block_us"])/comp["block_us"]
        mem="—" if dev=="cpu" else n(orig["peak"]/1048576,3)+" → "+n(comp["peak"]/1048576,3)
        inner.append(f"| {dev.upper()}, {batch} | {n(orig['median_us'],1)} | {n(mask['median_us'],1)} | {n(comp['median_us'],1)} | {n(np.median(ratios))}× {ci(np.quantile(ratios,[.25,.75]))} | {mem} |")
    inner+=["","## Alcance y reproducción","",
        "El estudio cubre una familia de arena, tres habilidades y una arquitectura de visión con tres inicializaciones. No se examinó el consumo eléctrico, entrenamiento posterior a la compactación ni otras arquitecturas. En el organismo, los patrones lógicos pueden reactivarse. En la MLP exportada se eliminan filas y columnas físicamente. Cada aplicación requiere decidir si las clases o habilidades individuales tienen un límite de daño propio.","",
        "El contraste experimental entre sensibilidad funcional y magnitud tiene como antecedente la estimación de importancia para poda estructurada. Aquí estimamos el daño mediante ablación directa, viable a esta escala. [Molchanov et al., CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.html)","",
        "[Protocolo](PROTOCOLO.md) · [Reproducción y artefactos](README.md) · [Curvas por mundo](artifacts/mundos/) · [Resultados por red y clase](artifacts/redes.json) · [Mediciones de hardware por bloque](artifacts/rendimiento.json)"]
    (HERE/"RESULTS.md").write_text("\n".join(inner)+"\n")
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout="constrained")
    main,other,neutral="#006b69","#b55516","#656d78"
    ax=axes[0,0]
    for i,key in enumerate(ARMS[1:]):
        r=alive[key]
        ax.errorbar(i,r["delta"],yerr=[[r["delta"]-r["ci"][0]],[r["ci"][1]-r["delta"]]],fmt="o",capsize=4,color=main)
    ax.axhline(-2,color=other,ls="--",label="Margen de preservación")
    ax.axhline(0,color=neutral,lw=.8)
    ax.set(xticks=range(4),xticklabels=["0,025","0,10","0,25","0,50"],title="Durante el aprendizaje",xlabel="Daño máximo admitido",ylabel="A al volver, diferencia en puntos")
    ax.legend(fontsize=8)
    ax=axes[0,1]
    for m,col in zip(("daño","azar"),(main,neutral),strict=True):
        rows=[e for e in frozen if e["method"]==m]
        ax.plot([r["dose"]*100 for r in rows],[r["worst"] for r in rows],"o-",color=col,label=m)
    ax.set(title="El organismo congelado",xlabel="Patrones evaluables retirados (%)",ylabel="Peor habilidad, cambio en puntos")
    ax.legend()
    ax=axes[1,0]
    for m,col in zip(methods,(main,other,neutral),strict=True):
        ax.plot(np.array(curve)*100,[accuracy(m,d) for d in curve],"o-",label=m,color=col)
    ax.axvline(selected*100,color=neutral,ls=":",lw=1)
    ax.set(title="Fashion-MNIST sin reentrenamiento",xlabel="Neuronas retiradas por capa (%)",ylabel="Acierto medio (%)")
    ax.legend(fontsize=8)
    ax=axes[1,1]
    for mode,col,offset in (("ceros",neutral,-.18),("compacto",main,.18)):
        ratios=[timing(d,b,f"{mode}_{selected}")["median_us"]/timing(d,b,"original")["median_us"] for d,b in product(("cpu","cuda"),(1,128))]
        ax.bar(np.arange(4)+offset,ratios,width=.34,color=col,label=mode)
    ax.axhline(1,color=other,lw=1)
    ax.set(xticks=range(4),xticklabels=["CPU/1","CPU/128","GPU/1","GPU/128"],title=f"Latencia con {selected:.0%} de poda",ylabel="Tiempo relativo a la red completa")
    ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(OUT/"dosis.png",dpi=165)
    plt.close(fig)

if __name__=="__main__":
    scoped_report()
