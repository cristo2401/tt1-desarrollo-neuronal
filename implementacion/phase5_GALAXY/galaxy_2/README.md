# Phase 5-GALAXY.2 — fábrica causal y atlas de programas

Estado: **R1.3-P1 y revisión focalizada R1.4-R2 completados e interpretados; sin pase automático a GALAXY.3**.
La tanda cerró 288/288 linajes, 72 diagnósticos de estado y 144 pares contextuales anidados en
48 linajes. La [interpretación conjunta](./docs/R1_3_P1_SCIENTIFIC_REVIEW.md) encuentra utilidad
de programas y casos de memoria episódica, pero no superioridad de MAP-Elites ni mejora robusta
de retención y recuperación. No queda entrenamiento pendiente de esta tanda.

Extensión completada: [R1.4-R2](./revisions/r1_4_r2/README.md) fortalece controles estáticos,
anclas aprendidas, lesiones verificadas y el atlas contextual de tres buscadores y no campeones.
Es una revisión de medición, no un requisito de resolver ya la homeostasis o el organismo continuo.
La calibración se mantiene separada de la evaluación principal y los resultados anteriores no cambian.
Completó 864 contextos sin rechazos numéricos, con 144/144 anclas aprendidas y lesiones informativas.
El [informe nuevo](./docs/R1_4_R2_RESULTS.md) separa la utilidad de las piezas —con una señal favorable
de caminata frente a los nuevos estáticos— del olvido, la memoria episódica y la reparación.

R1.2 se detuvo el 15 de octubre de 2026 después de
encontrar un control NOOP con interferencia de gradientes, limitaciones de la gramática y métricas
de memoria que no correspondían a las intervenciones realizadas. Los artefactos históricos se
conservan, pero no se mezclan con R1.3. Véase
[`docs/R1_3_PROTOCOL.md`](./docs/R1_3_PROTOCOL.md).

El piloto R1.3 completó 72 linajes de búsqueda y 36 pares contextuales, con 48 pruebas técnicas aprobadas.
Los resultados son exploratorios y mixtos; no autorizan todavía GALAXY.3. Véase el
[informe de validación](./docs/R1_3_VALIDATION_REPORT.md).

La campaña posterior utilizó una [matriz independiente fija de 288 linajes](./docs/R1_3_DISCOVERY_PROTOCOL.md),
con el embudo completo, nuevas semillas y análisis sin parada por eficacia. Incluye diagnóstico
de estado y 144 pares contextuales posteriores. El [protocolo de presupuesto](./docs/R1_3_BUDGET_PROTOCOL.md)
separa la calibración de la evidencia; la [guía de operación](./docs/R1_3_OPERATION.md) explica las
sesiones reanudables. Véase también el [diagnóstico de memoria](./docs/R1_3_MEMORY_DIAGNOSTIC.md).
La [calibración completa](./docs/R1_3_BUDGET_RESULTS.md) eligió CPU y estima 2–4,5 h para la búsqueda,
no para cerrar toda GALAXY.2. La sesión final utilizó checkpoints y un límite de seguridad
de seis horas, según la [enmienda operativa](./docs/R1_3_OPERATIONAL_AMENDMENT.md).

Tras el fallo de gradientes del linaje 207, la continuación usa la
[recuperación numérica P1](./docs/R1_3_P1_NUMERICAL_RECOVERY.md). La ejecución original queda
conservada; la revisión reconstruye el atlas reutilizando sus entrenamientos válidos y exige una
auditoría de igualdad de los resultados previos antes del análisis. No añade nuevas arquitecturas
ni convierte la misma muestra en una réplica independiente.
Pasaron [70 pruebas y la recuperación del linaje que fallaba](./docs/R1_3_P1_VALIDATION.md).

GALAXY.2 pregunta dos cosas por separado:

1. **Gate S:** si búsqueda no neuronal sobre programas estructurales tipados descubre mecanismos
   forward/estado mejores que NOOP y que los controles de búsqueda.
2. **Gate U:** si una física distinta, `OptimizerUpdateIR`, puede descubrir reglas de actualización
   mejores que optimizadores ajustados sin buscar simultáneamente la arquitectura.

No existe todavía generador neuronal ni modelo aprendido de compatibilidad. Esa decisión se aplaza
hasta que ambos gates, sus replicaciones externas y el factorial estructura×update hayan pasado.

## Qué quedó construido

- generación por enumeración, random tipado, caminata de mutaciones, evolución regularizada,
  MAP-Elites y control de descriptor aleatorio;
- programas físicos R2 sin macros, typecheck/verificación y presupuestos antes de ejecución;
- atlas append-only con append O(1), programas content-addressed, eventos encadenados y snapshots reproducibles;
- embudo short→medium→long con auditorías aleatorias de candidatos seguros rechazados y
  propensiones registradas;
- evaluación candidate-vs-NOOP desde el mismo padre, inicialización, stream y RNG;
- arenas procedurales balanceadas SET/SEQUENCE/GRID, estado entre llamadas y splits internos/frozen;
- controles estáticos realmente entrenados y separados por parámetros/cómputo, con fallo explícito
  si no hay match;
- `OptimizerUpdateIR` independiente, intérprete y backend separados, dos slots como máximo,
  step-shield, rollback exacto y certificación CPU/CUDA;
- buscador Gate U sobre familias de optimización sin IDs de tarea, ejemplos o activaciones;
- matrices exactas de 288 linajes S y 144 linajes U derivadas de una única preregistración;
- analizadores por linaje y un gate final que deriva la evidencia externa desde artefactos crudos;
- wheel R2 core-only y launcher aislado: el buscador no puede importar plantillas humanas selladas.

## Frontera científica

Los programas humanos de residual, convolución, memoria y atención permanecen en la certificación
sellada de GALAXY.1-R2. No se incluyen como vocabulario, semillas, padres, datos de entrenamiento ni
oráculos del buscador. Sólo pueden abrirse después del freeze correspondiente para pruebas de
expresividad.

R1.3 utiliza un NOOP funcional sin gradientes sombra. Su trayectoria debe ser independiente del
programa acompañante. No pretende igualar el trabajo físico; los controles estáticos por parámetros
y por MAC siguen siendo brazos separados. Retención, daño y recuperación requieren pruebas
contextuales independientes y nunca se deducen de la precisión stationary/frozen.

## Operación segura

El entorno esperado es `mamba`/`ml-repro-pytorch`.

```bash
cd implementacion/phase5_GALAXY/galaxy_2
./scripts/verify_search_isolation.sh
./scripts/run_smoke.sh
```

Los comandos de ejecución canónica R1.1/R1.2 están retirados. Para reanudar el piloto R1.3 con el
entorno Mamba existente y su snapshot, desde esta carpeta:

```bash
CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl:src \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mamba run -n ml-repro-pytorch python -m neurodev_galaxy2.revision13 campaign \
  --config configs/gate_s_pilot_r1_3.json \
  --snapshot artifacts/r1_3_pilot_cpu/source_freeze.json \
  --output artifacts/r1_3_pilot_cpu --workers 12 --device cpu
```

Gate U permanece bloqueado hasta que la certificación completa y Gate S lo permitan. El veredicto
final se calcula con `neurodev-galaxy2 evaluate-gate`; con evidencia incompleta devuelve
`GALAXY2_EVIDENCE_INCOMPLETE_DO_NOT_ADVANCE`.

Cada resultado completo se valida antes de omitirlo. Los trabajos parciales R1.3 se reanudan mediante
checkpoints del optimizador y replay determinista de decisiones; no se reinicia el linaje completo.
El piloto no inicia automáticamente una campaña completa ni autoriza GALAXY.3.

Véanse [ARCHITECTURE.md](./docs/ARCHITECTURE.md), [PROTOCOL.md](./docs/PROTOCOL.md),
[THREATS_TO_VALIDITY.md](./docs/THREATS_TO_VALIDITY.md) e
[IMPLEMENTATION_STATUS.md](./docs/IMPLEMENTATION_STATUS.md).
