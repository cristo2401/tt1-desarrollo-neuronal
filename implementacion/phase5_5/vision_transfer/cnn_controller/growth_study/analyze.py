"""Validate paired records, aggregate exact counts and report all prespecified controls."""
from pathlib import Path
from collections import Counter
from math import sqrt
from statistics import mean, stdev
import json

HERE=Path(__file__).resolve().parent
DATASETS=("mnist","cifar10","cifar100")
LABELS={"mnist":"MNIST","cifar10":"CIFAR-10","cifar100":"CIFAR-100"}
ARMS={
    "controllers":{"patch_old":"Parches · anterior","early_old":"Primera CNN · anterior","early_visual":"Primera CNN · visual",
                   "res_old":"CNN residual · anterior","res_visual":"CNN residual · visual","res_no_add":"CNN residual · visual, sólo ramas heredadas","cnn":"CNN convencional fija"},
    "capacity":{"fixed8":"Fija de 8","schedule":"Calendario 8 → 64","diagnostic":"Disparador diagnóstico","fixed30":"Fija de 30 (igual cómputo que calendario)","fixed64":"Fija de 64"},
    "forks":{"fixed8":"Fija de 8","diagnostic":"Disparador diagnóstico","trial":"Controlador por ensayo","matched":"Fija de cómputo equiparado por semilla","fixed64":"Fija de 64"}}
PAIRS={"controllers":[("early_visual","early_old"),("res_visual","res_old"),("res_visual","res_no_add"),("res_visual","cnn"),("res_old","patch_old")],
       "capacity":[("schedule","fixed8"),("schedule","fixed30"),("schedule","fixed64"),("diagnostic","fixed8")],
       "forks":[("trial","diagnostic"),("trial","fixed8"),("trial","matched"),("trial","fixed64")]}
HEADING={"controllers":"A. El cuerpo y el selector de ramas", "capacity":"B. Ensanchar frente a mantener la capacidad", "forks":"C. Decidir mediante dos copias entrenables"}
def pct(v):return f"{v:.2f}".replace(".",",")
def delta(v):return ("+" if v>0 else "")+pct(v)
def summarize_pair(x,y):
    d=[(a["correct"]-b["correct"])/50 for a,b in zip(x,y,strict=True)]
    m=mean(d);t=2.7764451051977987*stdev(d)/sqrt(len(d))
    return dict(pp=m,lo=m-t,hi=m+t,wins=sum(v>0 for v in d),ties=d.count(0),seed_pp=d)
def load():
    report={}
    for section,labels in ARMS.items():
        datasets={}
        for d in DATASETS:
            seeds=range(986,991) if section=="forks" else range(981,986)
            arms={a:[json.loads((HERE/section/f"{d}_{s}_{a}.json").read_text()) for s in seeds] for a in labels}
            for i,s in enumerate(seeds):
                group=[rs[i] for rs in arms.values()]
                assert all(r["seed"]==s and r["dataset"]==d and abs(r["correct"]/5000-r["top1"])<1e-8 for r in group)
                for field in (["exam_hash","stream_hash","train_hash"] if section=="controllers" else ["test_hash","feature_donor","stream_hash"]):
                    assert len({r[field] for r in group})==1, (section,d,s,field)
                equal=[("early_old","early_visual"),("res_old","res_visual","res_no_add")] if section=="controllers" else [("fixed8","diagnostic","schedule" if section=="capacity" else "trial")]
                for same in equal:
                    assert len({arms[a][i]["initial_sha256"] for a in same})==1
                if section=="controllers":
                    assert all(arms[a][i].get("rng_aligned") for a in ("early_visual","res_visual","res_no_add"))
                    assert all(r["n"]==5000 and len(r["events"])==5 and r["deterministic"] for r in group)
                    if arms["res_visual"][i]["additions"]==0:
                        assert arms["res_visual"][i]["correct"]==arms["res_no_add"][i]["correct"]
                        assert arms["res_visual"][i]["validation"]==arms["res_no_add"][i]["validation"]
                    assert arms["res_no_add"][i]["additions"]==0
                elif section=="capacity":
                    w=arms["schedule"][i]
                    assert w["first_boundary_sha256"]==arms["fixed8"][i]["first_boundary_sha256"]
                    assert w["train_macs"]==arms["fixed30"][i]["train_macs"]
                    assert [v["width"] for v in w["events"]]==[16,32,64]
                    assert all(v["committed"] and v["optimizer_state_valid"] and v["shadow_prediction_agreement"]==1 for v in w["events"])
                    assert w["test_hash"]==report["controllers"][d]["exam"]
                else:
                    assert arms["trial"][i]["test_hash"]!=report["capacity"][d]["exam"]
                    assert all(r["updates"]==1280 for r in group)
                    match=arms["matched"][i]
                    macs_per_width=match["train_macs"]/match["final_width"]
                    assert abs(match["train_macs"]-arms["trial"][i]["train_macs"])<=macs_per_width/2
                    for ev in arms["trial"][i]["events"]:
                        assert ev["accepted"]==(ev["expanded_loss"]<=.995*ev["current_loss"] and ev["expanded_valid_hits"]>=ev["current_valid_hits"]-10)
            stats={}
            for a,rows in arms.items():
                v={"mean":mean(r["correct"]/50 for r in rows), "seed_pct":[r["correct"]/50 for r in rows]}
                if section=="controllers":
                    v.update(new=sum(r["additions"] for r in rows),choices=dict(Counter(e["choice"] for r in rows for e in r["events"])))
                else:
                    v.update(final_width=[r["final_width"] for r in rows], mean_macs=mean(r["train_macs"] for r in rows))
                    if a=="trial":
                        v.update(attempts=sum(len(r["events"]) for r in rows),accepted=sum(e["accepted"] for r in rows for e in r["events"]),
                                 discarded_fraction=sum(r["discarded_macs"] for r in rows)/sum(r["train_macs"] for r in rows))
                stats[a]=v
            datasets[d]=dict(arms=stats,paired={f"{a}-{b}":summarize_pair(arms[a],arms[b]) for a,b in PAIRS[section]},
                             exam=group[0].get("exam_hash",group[0].get("test_hash")))
        report[section]=datasets
    return report

def emit(out):
    lines=["# ¿Cuándo ayuda crecer en visión?", "",
           "Se completaron 255 entrenamientos con clases mezcladas en MNIST, CIFAR-10 y CIFAR-100. Cada condición usa cinco semillas y 1.280 pasos por trayectoria. Los porcentajes corresponden al acierto medio en 5.000 imágenes reservadas por conjunto y partición, con 5.000 imágenes únicas compartidas entre las semillas. Los exámenes oficiales siguen reservados. Las medias dan el mismo peso a cada semilla.",
           "", "Los dos primeros paneles usan las semillas 981–985. Su diseño se fijó en [el protocolo inicial](PROTOCOL.md). La tercera prueba se formuló después de observar la segunda. Tiene [su propio protocolo](PROTOCOL_FORK.md), otras semillas (986–990) y otras imágenes de evaluación. Se añadieron 15 entrenamientos de control con el ancho fijo más cercano al cómputo de ensayo por semilla, calculado sin usar el acierto y después de observar el resultado de la extensión. Todas las cabezas de predicción se inicializan en el destino. Los extractores de los dos últimos paneles fueron entrenados en Fashion-MNIST y se congelaron. La CNN completa del primer panel sí puede seguir entrenando sus filtros."]
    cap=[out["capacity"][d]["paired"]["schedule-fixed8"] for d in DATASETS]
    forks=[out["forks"][d]["paired"]["trial-diagnostic"] for d in DATASETS]
    assert sum(z["wins"] for z in cap)==15 and sum(z["wins"] for z in forks)==15
    match=[out["forks"][d]["paired"]["trial-matched"] for d in DATASETS]
    lines+=["","## Resultados principales","",
            "Ensanchar según el calendario mejoró el acierto frente a mantener ocho neuronas en las 15 parejas. La ventaja media fue de "+", ".join(delta(z["pp"]) for z in cap)+" puntos en MNIST, CIFAR-10 y CIFAR-100, respectivamente. Tanto la fija de igual cómputo como la fija de igual tamaño final alcanzaron mayor acierto medio en los tres conjuntos.",
            "", "El controlador por ensayo también superó al disparador diagnóstico en las 15 parejas de la segunda partición. Las ganancias fueron de "+", ".join(delta(z["pp"]) for z in forks)+" puntos. Con el cómputo equiparado por semilla, las diferencias frente a la cabeza fija fueron de "+", ".join(delta(z["pp"]) for z in match)+" puntos. El ensayo corrigió oportunidades de crecimiento perdidas y gastó más cómputo que el disparador.",
            "", "Pasar del organismo de parches a la CNN residual con el mismo selector anterior elevó el acierto medio de CIFAR-100 del "+pct(out["controllers"]["cifar100"]["arms"]["patch_old"]["mean"])+" % al "+pct(out["controllers"]["cifar100"]["arms"]["res_old"]["mean"])+" %. El cuerpo y sus pesos previos cambiaron a la vez. El ajuste visual del selector sobre la misma CNN residual se evalúa por separado en el panel A."]
    for sec, labels in ARMS.items():
        lines+=["","## "+HEADING[sec],"","| Condición | MNIST | CIFAR-10 | CIFAR-100 |","|---|---:|---:|---:|"]
        for a,label in labels.items():
            lines.append("| "+label+" | "+" | ".join(pct(out[sec][d]["arms"][a]["mean"])+" %" for d in DATASETS)+" |")
        lines+=["","Diferencias en puntos porcentuales, con intervalo t exploratorio del 95 % entre las cinco parejas. Los intervalos describen variación de entrenamiento en una partición fija y se presentan sin ajuste por comparaciones múltiples.","","| A menos B | MNIST | CIFAR-10 | CIFAR-100 |","|---|---:|---:|---:|"]
        for a,b in PAIRS[sec]:
            nums=[out[sec][d]["paired"][f"{a}-{b}"] for d in DATASETS]
            lines.append(f"| {labels[a]} menos {labels[b]} | "+" | ".join(f"{delta(v['pp'])} [{delta(v['lo'])}, {delta(v['hi'])}]" for v in nums)+" |")
        if sec=="controllers":
            lines+=["","Ramas nuevas entre 25 oportunidades por conjunto, en orden MNIST / CIFAR-10 / CIFAR-100.",""]
            for a in ["patch_old","early_old","early_visual","res_old","res_visual"]:
                lines.append("- "+labels[a]+". "+" / ".join(str(out[sec][d]["arms"][a]["new"]) for d in DATASETS)+".")
            lines+=["","El contraste dentro de cada cuerpo comparte pesos iniciales, donante y flujo de ejemplos. En el panel final se activó el modo determinista de PyTorch. Cuando la CNN residual visual no propuso nuevas ramas, el gemelo con el crecimiento bloqueado produjo exactamente la misma trayectoria de validación y el mismo número de aciertos de evaluación. La comparación entre parches y CNN residual incluye arquitectura y pesos previos diferentes. El controlador visual de cada cuerpo se había ajustado a ese cuerpo. El control que bloquea ramas nuevas permite seguir entrenando las heredadas."]
        elif sec=="capacity":
            lines+=["","Ensanchamiento programado después de 320, 640 y 960 pasos. Las parejas fija de 8 y programada tienen idénticos pesos también justo antes de la primera ampliación. Los 45 cambios mantuvieron las predicciones en el lote de comprobación y pasaron la verificación del optimizador. El cómputo de entrenamiento de la cabeza programada coincide exactamente con el de la cabeza fija de 30 según la convención MAC del proyecto. El coste excluye el diagnóstico y el extractor compartido.","",
                    "Anchuras finales decididas por el disparador, semilla por semilla. " + " · ".join(f"{LABELS[d]} {out[sec][d]['arms']['diagnostic']['final_width']}" for d in DATASETS)+"."]
        else:
            lines+=["","El controlador por ensayo compara 48 actualizaciones de dos copias de la misma red con idénticos ejemplos. Conserva la copia ancha sólo si mejora suficientemente la pérdida y mantiene el acierto en validación. La evaluación final se consulta después de terminar. El coste incluye entrenar las trayectorias descartadas.","","| Conjunto | Ensanches aceptados / intentados | Anchuras finales | Cómputo de entrenamiento de la cabeza frente al diagnóstico | Fracción gastada en copias descartadas |","|---|---:|---|---:|---:|"]
            for d in DATASETS:
                a=out[sec][d]["arms"];v=a["trial"]
                lines.append(f"| {LABELS[d]} | {v['accepted']} / {v['attempts']} | {v['final_width']} | {pct(v['mean_macs']/a['diagnostic']['mean_macs'])}× | {pct(v['discarded_fraction']*100)} % |")
    lines+=["","## Alcance y comparación histórica","","En el protocolo anterior con un MLP adaptativo en CIFAR-100, el acierto balanceado final fue 23,72 %. Superó en 2,27 puntos al fijo del mismo tamaño final (IC exploratorio del 95 % de +0,47 a +4,07) y en 3,93 puntos al fijo de igual cómputo. El resultado pertenece a otra arquitectura y otro presupuesto. [Informe original](../../../../phase3_5/docs/MULTIDOMAIN_REPORT.md)","",
            "La ampliación de una capa y la creación de un experto son intervenciones diferentes. Los dos últimos paneles evalúan el ancho de la cabeza con un extractor congelado. El primero evalúa elegir y crear expertos en organismos entrenables. Los resultados comparan acierto final, con conteos de cómputo teórico cuando se indica. No miden olvido, ventaja de poda ni tiempos de inferencia.","",
            "Los registros originales están en las carpetas controllers, capacity y forks. Cada archivo incluye la semilla, los aciertos y las huellas de los datos. Los eventos de los ensayos conservan ambas pérdidas de validación y la decisión antes del examen. Para repetir con la GPU, ejecutar compare.py, capacity.py y fork.py usando el entorno mamba ml-repro-pytorch. Ejecutar analyze.py para rehacer estas tablas y summary.json."]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    (HERE/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    emit(load())
