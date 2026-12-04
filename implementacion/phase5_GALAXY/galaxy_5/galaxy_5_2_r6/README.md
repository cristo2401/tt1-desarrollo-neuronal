# GALAXY.5.2-R6 · Transferencia a sensores nuevos

R6 conserva la topología, el escritor y la compuerta de R5. Compara cinco interfaces en 24 organismos nuevos y en una réplica de 12 organismos recuperados de R5. Examina cuánto se transfiere directamente y cuánto se recupera con 1 a 256 pares etiquetados. [Protocolo principal](PROTOCOL.md) · [Intervención sobre los pesos de los sensores](MECHANISM.md) · [Informe de resultados](RESULTS.md)

## Ejecutar y verificar

Desde la raíz de TT1, el lanzador utiliza el entorno Mamba existente `ml-repro-pytorch` y carga las dependencias locales de las revisiones previas.

```bash
R6=phase5_GALAXY/galaxy_5/galaxy_5_2_r6
bash "$R6/run.sh" -m pytest -q -p no:cacheprovider test_r6.py
bash "$R6/run.sh" run_r6.py
bash "$R6/run.sh" sensor_check.py
bash "$R6/run.sh" verify_r6.py
```

El ejecutor principal verifica la entrega ya terminada. Durante un ajuste incompleto reanuda pesos, optimizador y secuencia de minibatches desde la última frontera de 128 actualizaciones. Las redes y los adaptadores se sellan antes de abrir los episodios externos. Los archivos sellados emplean las rutas absolutas del workspace.

## Usar los resultados

Los identificadores individuales se obtienen con `fit.cohort`. `run_r6.family` recupera el organismo anterior al entrenamiento R6 y `run_r6.restored` carga cada interfaz entrenada. `run_r6.Multitask` permite consultar A, SET o GRID con el cuerpo compartido. Para GRID, el resultado de inferencia contiene los logits nativos, el estado al escribir y el estado después de la demora.

Los archivos `artifacts/adapt/{cohorte}_{grupo}.json` referencian los checkpoints de las correcciones de 49 parámetros. `channels.adjusted` aplica la corrección correspondiente a un receptor y a un presupuesto de soporte sin cambiar los pesos de origen. El resultado con cero ejemplos es la predicción nativa.

[Datos resumidos](artifacts/summary.json) · Conteos por receptor (`artifacts/test`, archivo histórico) · [Intervención con distractor](sensor_artifacts/results.json) · [Verificación independiente](analysis/verification.json)
