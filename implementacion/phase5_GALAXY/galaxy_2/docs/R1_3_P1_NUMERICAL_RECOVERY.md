# GALAXY.2 R1.3 P1 recuperación de fallos numéricos

El 15 de octubre de 2026 se detectó un fallo del manejo de candidatos numéricamente inestables
en el linaje 207, SEQUENCE_ROUTING con evolución regularizada. La norma de gradientes dejó de
ser finita durante una evaluación de 128 actualizaciones. El detector detuvo correctamente el
entrenamiento, pero el runner sólo manejaba ese rechazo en las evaluaciones cortas. La excepción
interrumpió al trabajador y bloqueó los despachos nuevos. Se conservaron 209 linajes terminados.

## Alcance de la corrección

P1 atribuye el fallo al brazo candidato o al control NOOP. Un candidato que falla en cualquier
réplica de una etapa se registra como rechazo numérico, sin promediar sólo sus réplicas exitosas.
En las etapas media y larga no se repone la promoción fallida ni se amplía el presupuesto. Se
continúa con los demás candidatos ya seleccionados. La regla existente del embudo corto sigue
buscando candidatos válidos hasta su objetivo o límite de propuestas, conservando sus rechazos.

El campeón sigue seleccionándose exclusivamente en LONG_SEARCH_INNER. Un fallo posterior en
locked se registra sin sustituirlo por otro campeón. Si el campeón congelado no es evaluable,
el análisis debe detenerse para revisión científica, sin imputar un éxito ni una precisión ficticia.
También se mantiene la parada ante un fallo del NOOP, de un control estático, de infraestructura,
de integridad, no atribuible o de todos los candidatos largos.

La arquitectura ya incorpora una ruta residual con un gate neutral. No se añaden residuales,
normalizaciones, recortes artificiales de activaciones ni cambios de learning rate para rescatar
un programa fallido. Se conserva gradient clipping con rechazo de normas no finitas. Una futura
investigación sobre estabilización arquitectónica deberá tener su propia comparación experimental.

## Conservación y trazabilidad

- `artifacts/r1_3_discovery` conserva resultados, atlas, checkpoints, manifiestos y código archivado
  de la ejecución original. Su bloqueo STOP se mantiene como registro del incidente.
- `artifacts/r1_3_discovery_p1` recibe copias independientes o copy-on-write de los caches de
  entrenamiento. No comparte archivos mutables mediante hard links con la ejecución original.
- La nueva revisión reconstruye la selección y el atlas con un único código congelado. Los
  entrenamientos válidos se recuperan desde su cache con verificación de identidad e integridad;
  no se reinician desde cero para resolver un cambio de procedencia.
- Los fallos antiguos sin atribución se reproducen una vez desde su checkpoint para identificar
  el brazo. La ausencia de reproducción exige revisión, no la aceptación silenciosa del programa.
- Antes del análisis final, una auditoría exige igualdad de resultados científicos, candidatos,
  promociones y campeones de los 209 linajes originales completos, además de verificar que sus
  archivos originales no cambiaron. Los hashes nuevos de procedencia no se confunden con cambios
  de resultados.

Se conserva la matriz de 288 linajes, semillas, datos, optimizador, arquitectura, presupuestos,
controles y contrastes. `configs/discovery_r1_3_p1.json` sólo añade metadatos de recuperación;
P1 hace explícita una política de fallo que faltaba en las etapas superiores. La campaña es la
recuperación de la misma muestra, no una réplica independiente, y conserva su carácter exploratorio:
ya se habían observado resultados parciales antes de esta enmienda.

## Reanudar P1

Usar el entorno Mamba `ml-repro-pytorch`, la configuración P1 y los manifiestos de la carpeta P1:

```bash
CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl:src \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mamba run -n ml-repro-pytorch python tools/discovery_pipeline.py \
  --config configs/discovery_r1_3_p1.json \
  --snapshot artifacts/r1_3_discovery_p1/source_freeze.json \
  --analysis-freeze artifacts/r1_3_discovery_p1/analysis_freeze.json \
  --output artifacts/r1_3_discovery_p1 \
  --workers 12 --device cpu --max-seconds 21600
```

El servicio de continuación es `galaxy2-r13-p1-discovery-20261015.service`. No se habilita
autoarranque. El número de linajes reconstruidos en P1 puede empezar bajo aunque los entrenamientos
originales sigan disponibles. Terminar la recuperación no concede un pase científico a GALAXY.3.
