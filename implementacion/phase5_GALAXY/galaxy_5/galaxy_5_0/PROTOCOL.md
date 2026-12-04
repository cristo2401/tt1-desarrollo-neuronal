# GALAXY.5.0 — Piloto de organismo persistente

## Estado y pregunta

Protocolo previo a resultados, versión 1. Namespace nuevo `GALAXY50_PERSISTENT_20261023_V1`. Piloto acotado, no confirmación de toda GALAXY.5.

Hipótesis primaria: con igual fábrica y regla de selección, replay acotado reduce el olvido respecto al desarrollo sin protección, sin sacrificar excesivamente la adquisición. Se distingue esta pregunta de si el crecimiento supera capacidad fija y de si existe memoria causal dentro de una tarea.

## Diseño fijado

- 32 contextos independientes: 16 SET y 16 GRID; ocho por cada orden de tareas dentro de cada familia. A es una ancla lineal nueva. Las dos tareas siguientes son SET_EPISODIC/SET_COMPOSITION o GRID_MULTISCALE/GRID_EPISODIC, alternando su orden. No se escogen órdenes por resultados.
- A: 256 actualizaciones; calificación inner ≥85%. Se informan los contextos no calificados y no se reemplazan. Cobertura mínima para interpretar: 90% por familia.
- Entrenamiento A 2048 ejemplos; otras tareas 4096; paneles inner y outer independientes de 1024. Recuperación usa otro stream independiente. El auditor crea y usa outer solamente tras sellar las decisiones del primer recorrido y las curvas de recuperación.
- Identidad de tarea proporcionada a TODOS los métodos: cabezas y gates por tarea. No se afirma resolver continual learning task-agnostic ni detectar cambios de tarea. Datos sintéticos, dimensión común 8×48: no se afirma generalización a texto natural o RL.
- Organismo: cuerpo residual pequeño heredado, P de 768 parámetros y hasta dos ramas adicionales de ≤3072 parámetros, gates residuales neutrales y estados privados explícitos por episodio/rama. Las ramas comparten entrada PRE_BODY. Se reutilizan pesos y estructura; no se reinicia el organismo entre tareas.
- Al abrir una tarea se copia la cabeza y gates de la anterior. Las cabezas previas no se actualizan por accidente. Una nueva rama empieza con gate cero en todas las tareas. Hay límite físico de 9200 parámetros, incluyendo cabezas y gates.

## Cinco políticas pareadas

| Política | Anatomía | Conservación | Presupuesto por tarea nueva |
|---|---|---|---|
| DYNAMIC_FREE | Primitivas, hasta 2 adiciones | Sin replay | 9 probes×256 + commit 1024 |
| DYNAMIC_REPLAY | Misma fábrica y menú | 24 unidades actuales + 8 de replay | Mismo presupuesto |
| DYNAMIC_ISOLATE | Misma fábrica y menú | Cuerpo/ramas anteriores congelados; aprende cabeza/rutas actuales y rama nueva | Mismo presupuesto |
| FIXED_REPLAY | Dos bloques estáticos de 3072, preasignados neutrales tras A | Replay | 3328 actualizaciones útiles |
| NO_GROW_REPLAY | Sin ramas adicionales | Replay | 3328 actualizaciones útiles |

Una unidad es un ejemplo o un episodio completo de dos llamadas. Los controles fijos reciben tantas actualizaciones como búsqueda+commit del dinámico, pero NO se llama a esto igualdad de FLOPs: cambian anatomía, ejemplos y costo. Se informan actualizaciones, ejemplos, tiempo, parámetros, memoria y búsqueda desperdiciada. La comparación primaria es entre dos políticas dinámicas, no entre métricas elegidas a posteriori.

Replay: máximo 128 unidades por tarea pasada, muestreo fijo sin reemplazo de SEARCH_TRAIN, nunca inner/outer; presupuesto total 384 unidades, se cuentan también bytes y ejemplos. En cada paso se rota la tarea pasada. No se almacena estado neuronal entre episodios. FREE usa 32 unidades actuales. El efecto medido incluye esta sustitución de datos actuales por pasados.

## Fábrica y decisiones

Reutilizar código sellado de construcción G1/M1 y descriptores funcionales/espaciales de R2/R3, con namespace y bancos nuevos. Por tarea/contexto, 512 programas válidos únicos; 8 del archivo FUNCTIONAL en SET o SPATIAL en GRID + NOOP. Menú idéntico entre políticas. Sin generador neuronal ni acceso a fixtures humanos de atención/convolución/memoria.

Cada propuesta parte de un twin del mismo checkpoint, inicialización por hash, stream y RNG pareados. Entrenar 256 actualizaciones y comparar accuracy inner de la tarea actual. Empates favorecen NOOP; crecer sólo si la ventaja sobre NOOP es al menos 0,5 puntos porcentuales. Reentrenar el ganador desde el checkpoint previo durante 1024 actualizaciones; no reutilizar el mejor probe como commit. NOOP permite aprender rutas/cabeza y reutilizar las ramas presentes.

**Selector:** SHORT como fallback explícito en este nuevo dominio multi-head/multi-branch. R3 permanece congelado y no se fuerza su predictor de inserción única a características fuera de distribución. 5.0 no prueba ni mejora RL/ADN. Su registro longitudinal prepara una evaluación posterior de esos controladores.

Tras cada tarea, ensayar cerrar cada rama añadida en todas las tareas vistas: podar físicamente sólo si ninguna pierde >0,5 pp inner y ninguna loss aumenta >0,02. Evaluación por ablation transaccional, luego commit secuencial; no se poda P. Archivo recuperable con pesos y gates antes de eliminar; probar reactivación en tests. Si no hay poda natural, informarlo, no fabricar un éxito con ramas útiles retiradas. No usar outer para aceptar una poda. ISOLATE es un límite de retención por construcción, no evidencia de aprender a recordar.

## Tres recorridos

1. Aprender A→B→C, con snapshots antes/después de cada tarea y poda; misma identidad y pesos persistentes.
2. Inferencia frozen en A/B/C desde el MISMO checkpoint final, sin gradientes, optimizer, replay ni actualización de estadísticas. Auditor verifica invariancia de pesos/estructura y estado episodio-local. Medir adquisición, olvido, accuracy final y memoria causal mediante reset/permutación de estado; memoria en B no equivale a conservación de A.
3. Reaprendizaje A→B→C, anatomía final fija y todas las partes elegibles para aprender, sin replay para ningún método. 512 actualizaciones por tarea, curvas 0/32/64/128/256/512. Comparar con inicialización desde cero de la misma anatomía final para cada tarea, mismo stream y presupuesto. Conservar arquitectura/routing disponible es transferencia estructural; scratch no conserva pesos ni gates entrenados. Umbral personal = accuracy inner al adquirir la tarea −1 pp; agregar umbral común 80% y reportar el nivel adquirido para no premiar techos bajos. Tiempo a recuperar censurado si no se alcanza: nunca convertir un fallo en éxito a 512 pasos. Los checkpoints se guardan en todos los horizontes y el auditor mide outer, sin usarlo para detener o escoger.

## Análisis y reglas de interpretación

Unidad estadística: contexto, no candidato/ejemplo. Bootstrap pareado estratificado por familia y orden, 10000 réplicas, IC95%. Primario: diferencia DYNAMIC_REPLAY−DYNAMIC_FREE en accuracy outer de A y la primera tarea nueva, después de C (promedio de ambas). Señal útil preregistrada: diferencia ≥5 pp e IC inferior >0, junto con adquisición media de las tres tareas no inferior por más de 2 pp (límite inferior del IC ≥−2 pp). Los demás contrastes son secundarios y se etiquetan exploratorios, sin seleccionar al ganador mediante outer.

No avanzar a un controlador más complejo por un promedio aislado: inspeccionar cobertura, fallos, adquisición por familia, olvido, costo, discrepancia inner/outer y controles fijos. Si replay funciona pero crecimiento no supera al fijo, concluir exactamente eso. Si isolation retiene pero no adquiere, no declarar éxito. Piloto suficiente para 5.1 sólo con instrumentación íntegra; superioridad científica requiere su propio criterio.

## Operación y seguridad experimental

Mamba `ml-repro-pytorch`; CPU o CUDA según benchmark técnico previo, 12 procesos como máximo. Tope de sesión 2 h con continuación explícita; checkpoints atómicos cada 16 actualizaciones (pérdida máxima 15 actualizaciones del segmento activo), estructura, pesos, optimizer, RNG y posición del stream incluidos; episodios nunca partidos. Optimizer se reinicia por segmento, no entre actualizaciones del segmento: decisión declarada, no memoria del optimizer entre tareas.

Workers aislados con bubblewrap: sólo fuentes autorizadas/core certificado y carpeta nueva; sin resultados históricos, auditor, fixtures sellados ni red. Protocolo, fuentes y dependencias se hashean antes de ciencia. Las reservas históricas permanecen cerradas. El auditor se ejecuta separado después del sello de decisiones. Guardar fallos sin reemplazar semillas. Tests técnicos cubren neutralidad, rollback exacto, checkpoints/resume, episodios, aislamiento, conservación por congelación y poda/reactivación. La GPU no se llena artificialmente si las redes pequeñas ejecutan más rápido en CPU. vLLM permanece detenido.

## Inspiración, no equivalencia

Replay acotado se inspira en [Experience Replay for Continual Learning](https://arxiv.org/abs/1811.11682); aislamiento estructural en [Progressive Neural Networks](https://arxiv.org/abs/1606.04671). Este piloto no reproduce íntegramente esos métodos y no sustituye comparaciones futuras con implementaciones dedicadas.
