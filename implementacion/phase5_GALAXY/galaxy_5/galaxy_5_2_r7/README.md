# GALAXY.5.2-R7 · Memoria selectiva por instrucción

Dos señales de igual energía compiten por la escritura. Una plantilla visible al inicio especifica qué signo deberá recuperar el organismo después del distractor. El contraste principal cambia sólo la instrucción mientras conserva todos los valores sensoriales. Se evaluaron los mismos cuatro tratamientos en cada uno de los 24 receptores principales y, por separado, en doce de réplica. Ambos conjuntos parten de sus propios checkpoints R6.

[Resultados](RESULTS.md) · [Protocolo](PROTOCOL.md) · [Intervención de escritura](MECHANISM.md) · Conteos por receptor (`artifacts/test`, archivo histórico) · [Intervalos y decisión](artifacts/summary.json) · [Repetición individual e intervención](analysis/verification.json)

## Reproducir

Desde la raíz de TT1, con el entorno Mamba existente `ml-repro-pytorch` y las entregas locales selladas de R5 y R6:

```bash
r7=phase5_GALAXY/galaxy_5/galaxy_5_2_r7
bash "$r7/run.sh" -m pytest -q -p no:cacheprovider test_r7.py
bash "$r7/run.sh" run_r7.py
bash "$r7/run.sh" verify_r7.py
bash "$r7/run.sh" figure.py
```

Una entrega ya terminada se verifica por SHA-256. Una ejecución interrumpida reanuda el entrenamiento desde el último checkpoint de 128 pasos con los pesos, el optimizador y la misma secuencia de minibatches. Doce organismos se vectorizan a la vez en la GPU, cada uno con su checkpoint, gradiente, recorte y ejemplos propios. Se conserva en `preflight` el inicio técnico anterior a esa agrupación. Se reinició desde los progenitores antes de evaluar y se mantuvieron el protocolo, los ejemplos y los criterios.

Para cargar un receptor individual se recupera su progenitor con `run_r7.parents`, se construye el brazo con `run_r7.create` y se aplican los pesos con `fit_r7.restore`. La salida del modelo contiene los logits de clasificación, el estado recién escrito y el estado después de la demora. En cada escena, `scenes.scenes` entrega las ocho combinaciones y devuelve por separado las etiquetas e índices de auditoría. Sólo el tensor de observaciones entra en la red.
