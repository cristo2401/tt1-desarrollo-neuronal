"""Audita el emparejamiento y genera resultados reproducibles para la presentación."""
from collections import Counter
import json
from pathlib import Path
import statistics

import numpy as np

from data import BLOCKS, DATASETS, POLICIES, SEEDS, partition, read_images, signature, stream

BASE = Path(__file__).resolve().parent
NAMES = {"joint":"Elige ramas y ajusta preferencias", "phenotype":"Elige sólo ramas",
         "fixed":"Rama densa inicial fija", "fixed_conv1d":"Rama Conv1D fija",
         "random_branch":"Elige ramas al azar", "cnn":"CNN espacial fija", "flat_mlp":"MLP plana fija",
         "dino":"DINOv2-S/14 preentrenado + lineal"}
ORDER = ("joint","phenotype","fixed","fixed_conv1d","flat_mlp","cnn","random_branch","dino")
DS = {"mnist":"MNIST", "cifar10":"CIFAR-10", "cifar100":"CIFAR-100"}
protocols = {"primario":("results", list(SEEDS),64,False),
             "mezclado":("results_mixed_64",list(SEEDS),64,True),
             "largo":("results_incremental_256",list(SEEDS),256,False),
             "base_visual":("results_shared_cnn",list(range(911,916)),64,False)}
def num(x):
    return f"{x:.2f}".replace(".",",")

def audit():
    full, routes = {}, {}
    for name in DATASETS:
        images, labels = read_images(name)
        del images
        classes = int(labels.max())+1
        train,valid,exam = partition(labels,classes)
        assert not set(train)&set(exam) and not set(valid)&set(exam)
        assert np.all(np.bincount(labels[exam]) == 5000//classes)
        for protocol,(folder,seeds,steps,mixed) in protocols.items():
            subset = ("joint","phenotype","fixed","fixed_conv1d","random_branch") if protocol=="base_visual" else POLICIES
            groups = {p:[] for p in subset}
            for seed in seeds:
                _,blocks,_,_ = stream(labels,classes,seed,mixed,steps)
                for cur,rep,probe in blocks:
                    assert np.isin(cur,train).all() and np.isin(rep,train).all() and np.isin(probe,train).all()
                digest = signature(*(arr for block in blocks for arr in block))
                for policy in subset:
                    r = json.loads((BASE/folder/f"{name}_{seed}_{policy}.json").read_text())
                    assert (r["seed"],r["dataset"],r["policy"],r["stream_hash"],r["exam_hash"]) == (seed,name,policy,digest,signature(exam))
                    assert r["n"]==5000 and r["top1"]==r["correct"]/r["n"] and len(r["events"])==BLOCKS
                    assert r["additions"]==sum(e["added"] for e in r["events"])
                    groups[policy].append(r)
            stats={}
            joint=np.array([r["top1"] for r in groups["joint"]])*100
            for policy,rows in groups.items():
                values = np.array([r["top1"] for r in rows])*100
                delta=joint-values
                mean=float(delta.mean())
                half=2.7764451051977987*float(delta.std(ddof=1))/np.sqrt(len(delta))
                stats[policy]=dict(mean=float(values.mean()),sd=float(values.std(ddof=1)),mean_params=float(np.mean([r["params"] for r in rows])),
                                   gains_vs_control_pp=mean,paired_t95=[mean-half,mean+half],seeds_joint_higher=int((delta>1e-7).sum()),
                                   added=int(sum(r["additions"] for r in rows)), events=len(rows)*BLOCKS,
                                   used=dict(Counter(e["choice"] for r in rows for e in r["events"])),
                                   new=dict(Counter(e["choice"] for r in rows for e in r["events"] if e["added"])))
            full.setdefault(protocol,{})[name]=stats
        ds_rows=[json.loads((BASE/"route_diagnostics"/f"{name}_{s}.json").read_text()) for s in SEEDS]
        # Replayed GPU kernels can have small numerical drift. Compare paired interventions on the same rerun.
        routes[name]=dict(auto=100*statistics.mean(r["rerun"] for r in ds_rows),
                          original=100*statistics.mean(r["original"] for r in ds_rows),
                          grouped=100*statistics.mean(r["grouped_unlabelled"] for r in ds_rows),
                          oracle=100*statistics.mean(r["original_training_route_oracle"] for r in ds_rows),
                          max_drift_pp=100*max(abs(r["original"]-r["rerun"]) for r in ds_rows),
                          mlp_share=100*sum(r["frozen_route_counts"].get("MLP",0) for r in ds_rows)/25000)
    return full,routes

def mean_table(study):
    lines=["| Política | MNIST | CIFAR-10 | CIFAR-100 |","|---|---:|---:|---:|"]
    for p in ORDER:
        if p in study["mnist"]:
            lines.append("| "+NAMES[p]+" | "+" | ".join(num(study[d][p]["mean"]) for d in DATASETS)+" |")
    return lines

def binary_summary():
    result = {}
    policies = ("joint", "phenotype", "fixed", "cnn", "random_branch", "dino")
    for name in DATASETS:
        track = {p: [] for p in policies}
        for seed in (921,922,923):
            run = [json.loads((BASE / "results_binary" / f"{name}_{seed}_{p}.json").read_text()) for p in policies]
            assert len({r["stream_hash"] for r in run}) == 1 and len({r["exam_hash"] for r in run}) == 1
            for r in run:
                assert r["weights_frozen"] and len(r["curriculum"]) == len(r["events"]) == len(r["cases"]) == 12
                assert len({(v["positive"],v["negative"]) for v in r["curriculum"]}) == 12
                assert r["steps"] == 672
                track[r["policy"]].append(r)
        result[name] = {key: {"mean":100*statistics.mean(r["accuracy"] for r in rows),
                              "sd":100*statistics.stdev(r["accuracy"] for r in rows),
                              "additions":sum(r["additions"] for r in rows),
                              "mean_by_seed":[r["accuracy"]*100 for r in rows]} for key,rows in track.items()}
    return result


def main():
    full,routes=audit()
    binary = binary_summary()
    (BASE/"summary.json").write_text(json.dumps({"accuracy":full,"routing":routes,"binary":binary},indent=2)+"\n")
    text=["# Crecimiento y reutilización en imágenes", "",
          "Probamos si la política aprendida en secuencias sintéticas se transfiere a clasificación visual. La medida principal es el acierto global top-1 con todas las clases mezcladas al final y los pesos congelados. Los porcentajes son medias de cinco semillas emparejadas. El examen interno incluyó 5.000 imágenes por conjunto. Cada semilla tuvo el mismo orden y los mismos ejemplos en cada estrategia.",
          "", "## Prueba principal", "",
          "Cinco bloques de clases nuevas, 64 actualizaciones por bloque, 320 en total. El organismo partió con una rama densa y recibió parches en orden de lectura. Las políticas conservaron los pesos PPO entrenados en secuencias. En DINOv2 se ajustó sólo el clasificador sobre representaciones preentrenadas. Las CNN y MLP de comparación se entrenaron desde cero.",
          "",*mean_table(full["primario"]),"",
          "Azar de etiqueta uniforme esperado: 10 %, 10 % y 1 %. La fila de elección aleatoria sí entrena la red y sólo aleatoriza la selección de ramas. Las MLP planas conservan información de posición al aplanar la imagen. La rama densa inicial comparte pesos entre parches y usa agregación.","",
          "### Diferencias por semilla", "",
          "Diferencia en puntos del controlador conjunto menos el comparador. Intervalos t emparejados exploratorios con cuatro grados de libertad, sin corrección por comparaciones múltiples y condicionales a esta partición. Entre paréntesis, semillas a favor de la política conjunta sobre cinco.", "",
          "| Comparador | MNIST | CIFAR-10 | CIFAR-100 |","|---|---:|---:|---:|"]
    for pol in ("phenotype","fixed","fixed_conv1d","random_branch","flat_mlp","cnn","dino"):
        cells=[]
        for d in DATASETS:
            u=full["primario"][d][pol]; a,b=u["paired_t95"]
            cells.append(f'{num(u["gains_vs_control_pp"])} [{num(a)}, {num(b)}] ({u["seeds_joint_higher"]}/5)')
        text.append('| '+NAMES[pol]+' | '+' | '.join(cells)+' |')
    text.extend(["","### Crecimiento y recuperación de la rama", "",
                 "| Conjunto | Ramas nuevas / decisiones | Tipo nuevo | Reutilizaciones | Examen por rama densa | Selector en repetición (%) | Lotes por bloque (%) | Con la ruta que usó al aprender (%) |",
                 "|---|---:|---|---:|---:|---:|---:|---:|"])
    for d in DATASETS:
        u=full["primario"][d]["joint"]; v=routes[d]
        text.append(f'| {DS[d]} | {u["added"]} / {u["events"]} | {", ".join(str(n)+" "+kind for kind,n in u["new"].items())} | {u["events"]-u["added"]} | {num(v["mlp_share"])} % | {num(v["auto"])} | {num(v["grouped"])} | {num(v["oracle"])} |')
    text.extend(["","El diagnóstico usa los mismos pesos entrenados para comparar dos rutas en cada repetición. También se midió presentar un solo bloque por lote, como en la prueba sintética, sin comunicar su identidad al controlador. Suministrar la rama que aprendió el bloque requiere conocer a qué bloque pertenece la imagen. Sirve para medir qué capacidad seguía en las ramas. La deriva máxima entre el resultado original y la repetición fue "+num(max(v["max_drift_pp"] for v in routes.values()))+" puntos por semilla.",
                 "", "## Comprobaciones complementarias", "",
                 "### Clases mezcladas desde el principio (320 actualizaciones)", "",
                 "Cada bloque recibe un quinto estratificado y disjunto del entrenamiento y contiene todas las clases. El examen y los presupuestos se mantienen.","",*mean_table(full["mezclado"]),
                 "", "### Más entrenamiento incremental (1.280 actualizaciones)", "",*mean_table(full["largo"]),
                 "", "### Misma base convolucional entrenable (320 actualizaciones)", "",
                 "Exploratorio diseñado después de ver el contraste primario con la CNN. Cinco semillas nuevas, misma partición de examen. La CNN entrenable entrega 64 tokens al organismo y las cinco condiciones parten de los mismos pesos iniciales en la base espacial. El controlador sigue leyendo los parches originales. Los contrastes correctos son dentro de esta tabla.","",*mean_table(full["base_visual"]),
                 "", "## Réplica binaria en el corredor original", "",
                 "Cada vida atravesó 12 pares de clases reales con dos opciones de respuesta. Se usó el corredor canónico, 56 pasos por tarea y tres semillas nuevas. Al terminar, se evaluó cada pareja por separado con pesos congelados y sin informar al controlador de su identidad. La probabilidad de acertar una etiqueta uniforme es 50 %. El promedio otorga el mismo peso a cada pareja y a cada semilla. Una imagen de una clase presente en varias parejas puede evaluarse en más de una tarea. No equivale al acierto de clasificación global en 10 o 100 clases.",
                 "",*mean_table(binary),"", "## Interpretación", "",
                 f"En tareas binarias, el controlador conjunto superó en promedio al selector aleatorio en las tres bases. Frente a la rama inicial fija, los cambios medios fueron +{num(binary['mnist']['joint']['mean'] - binary['mnist']['fixed']['mean'])} puntos en MNIST, +{num(binary['cifar10']['joint']['mean'] - binary['cifar10']['fixed']['mean'])} en CIFAR-10 y {num(binary['cifar100']['joint']['mean'] - binary['cifar100']['fixed']['mean'])} en CIFAR-100. La CNN espacial logró mayor acierto medio en los tres casos. Son tres semillas por conjunto y el mismo procedimiento no alcanzó el 97,54 % observado en las secuencias sintéticas.", "", "En la prueba principal cada organismo del grupo conjunto añadió exactamente una rama Conv1D y reutilizó su anatomía en las cuatro decisiones restantes. La CNN fija superó al controlador conjunto en cada una de las 15 comparaciones emparejadas. La ganancia conjunta frente a elegir ramas al azar fue pequeña y los tres intervalos incluyeron cero. Con cuatro veces más actualizaciones, el controlador conjunto quedó por debajo de la CNN y de la MLP convencional en los tres conjuntos.",
                 "", "El controlador que sólo elige ramas obtuvo prácticamente el mismo acierto que preinstalar Conv1D en la prueba principal. La comparación de rutas con los pesos congelados indica que dirigir todos los ejemplos de un lote mixto a una sola rama contribuyó a la pérdida de acierto. El diagnóstico que indica la ruta original también aporta información de bloque; no aísla toda la diferencia con una CNN ni toda la capacidad de los pesos. El piloto evalúa la transferencia de los controladores existentes; entrenar un nuevo selector visual es otra hipótesis.",
                 "", "## Referencias de alto rendimiento", "",
                 "En pruebas estándar publicadas, An et al. reportan 99,91 % en MNIST con un ensamble, y Dosovitskiy et al. reportan 99,50 % y 94,55 % en CIFAR-10/100 con ViT-H/14 preentrenado en JFT-300M. Estos antecedentes tienen otra partición, receta y presupuesto. No son réplicas locales ni certifican el récord actual. [MNIST](https://arxiv.org/abs/2008.10400) · [CIFAR, tabla 2](https://arxiv.org/pdf/2010.11929)",
                 "", "Se midió localmente un modelo visual preentrenado fuerte. DINOv2-S/14 lleva 22.056.576 parámetros de base y vio datos externos antes del piloto. Se usó resolución de 98 píxeles para este presupuesto. [Pesos oficiales](https://huggingface.co/facebook/dinov2-small) · [Método](https://arxiv.org/abs/2304.07193)",
                 "", "## Reproducción", "",
                 "RTX 5090, entorno mamba ml-repro-pytorch. Las imágenes proceden de phase1/data. Los pesos externos y las representaciones calculadas quedan en ~/.cache/tt1/vision_transfer (dinov2-small y features). Se guardan aciertos por semilla, acciones por bloque, particiones por huella y parámetros del modelo. La partida oficial de examen permanece reservada. Corrección técnica: la carga del directorio CIFAR omitió después el marcador .extracted. No cambió el protocolo ni se descartó ninguna vida completa.",
                 "", "El extractor necesita transformers==4.57.3 y dependencias, instalables en un directorio temporal con pip --target. El ensayo modular sólo requiere las dependencias habituales del proyecto. Descargar config.json y model.safetensors del repositorio oficial facebook/dinov2-small a MODEL. SHA-256 de los pesos: ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1.",
                 "", "Desde esta carpeta, con el entorno mamba ml-repro-pytorch activo. MODEL y FEATURES pueden apuntar a los directorios dinov2-small y features de la caché anterior:", "", "~~~bash",
                 "python extract.py --model \"$MODEL\" --cache \"$FEATURES\"",
                 "python run.py --features \"$FEATURES\"",
                 "python run.py --features \"$FEATURES\" --curriculum mixed",
                 "python run.py --features \"$FEATURES\" --steps 256",
                 "python shared_cnn.py","python diagnose_routes.py",'python binary.py --features "$FEATURES"',"python analyze.py","~~~",""])
    (BASE/"RESULTS.md").write_text("\n".join(text))

if __name__=="__main__":
    main()
