# Protocolo científico Phase 5-SOL.1

## Estado del protocolo

`LOCKED_COMPONENT_PROTOCOLS_BEFORE_MULTI_SEED_EXECUTION`. No se ha ejecutado ninguna
campaña multisemilla SOL.1. Una única semilla técnica de memoria (`59203`) se usó para
comprobar y simplificar el mecanismo; se declara contaminada y queda fuera de la réplica
`59301`–`59312`. Todas las arenas y
familias históricas ya observadas se usarán sólo como
`RETROSPECTIVE_CONTAMINATED_DISCOVERY`. La suite externa confirmatoria no se descarga,
genera ni inspecciona antes de un freeze posterior.

## Pregunta primaria

¿La herencia conjunta de programa, pesos/prototipos de skills y política regulatoria mejora
el AUC de recuperación de un cuerpo fresco respecto de un genoma reset, sin empeorar
retención ni exceder parámetros residentes, MACs totales de entrenamiento, interacciones y
coste de búsqueda pareados?

## Hipótesis jerárquicas

1. `FULL_INHERITED > FULL_RESET` en recovery AUC macro.
2. `LIFECYCLE_RL > FIXED_HEURISTIC` sólo si el límite inferior pareado es positivo y no
   aumenta daño máximo.
3. `FULL > NO_PRIMITIVES_RESOURCE_SHAM` con recursos totales pareados.
4. Al menos dos skills tienen utilidad causal positiva al ablacionarse y reintroducirse.
5. La política congelada mantiene beneficio en una familia/layout y un orden no usados para
   seleccionar el controlador.

Las hipótesis se prueban en ese orden; una secundaria no rescata un fallo primario.

## Unidad experimental

La unidad estadística es el donante 5.89 (`9001`–`9008`). Child seeds, etapas, episodios y
checkpoints de un donante son medidas anidadas, no réplicas independientes.

## Condiciones primarias

- `FULL_INHERITED`
- `FULL_RESET`
- `SENSOR_ONLY`
- `PRIMITIVES_ONLY`
- `BLUEPRINT_ONLY`
- `WEIGHTS_ONLY`
- `MOMENT_MATCHED_PER_TENSOR`
- `SHUFFLED_PER_TENSOR`
- `CROSSED_DONOR`
- `NO_PRIMITIVES_RESOURCE_SHAM`
- `P589_GATED_MODAL_STAGED_ORIGINAL`
- `SOL_V12_PC_PORTED`
- `STATIC_PARAM_MATCHED`
- `STATIC_TRAIN_MAC_MATCHED`

El baseline 5.89 original se ejecuta en su propio paquete/proceso. El bridge sensorial no se
presenta como equivalente al organismo histórico.

## Controladores

- `NOOP_SAFE`
- `HEURISTIC_PHASE5_PORTED`
- `RANDOM_SAFE`
- `BANDIT_ONLY`
- `LIFECYCLE_CQL`
- `MASKED_RECURRENT_PPO` para regulación entre vidas
- `TASK_ID_ORACLE` sólo como techo diagnóstico

El controlador observa únicamente telemetría detached. No ve IDs, nombres de familia,
targets, metadata causal de arenas ni evaluaciones retenidas. Toda acción registra máscara,
propensión, soporte, incertidumbre, fallback, candidato y recompensa factual/pareada.

En la ecología de seis familias no se fabrican gemelos candidate/NOOP para el bandit. Por
eso el brazo `CAUSAL_BANDIT` queda congelado (`updated=false`) y funciona como control de
seguridad/ausencia de evidencia, no como una prueba de aprendizaje o herencia del bandit.
Bandit causal aprendido sólo se interpreta donde el runner produce outcomes pareados.

## Tres corridas

### 1. Adquisición

Curriculum `A→B→C→D→A`, con revisita y cambio de layout/interfaz. Aprende fenotipo rápido,
bandit por probes contrafactuales y genoma/controlador en escala lenta. Evaluaciones META
internas se consumen según un calendario fijo.

### 2. Inferencia congelada

Sin optimizador, BN updates, escrituras heredables ni mutación. Routing determinista sí está
permitido. Se ejecutan modos stateless y episódico por separado; hashes pre/post deben ser
idénticos salvo estado episódico explícitamente reseteado.

### 3. Recuperación

Cuerpos, adapters y heads frescos idénticos por par. Se aíslan estructura, pesos, regulador,
sensor y genoma completo. Se mide AUC, pasos al 90/95 %, nuevo máximo, retención posterior y
coste total.

## Capacidades mecanísticas

- conservación/copy;
- patrón local 1D y 2D con traslación/oclusión;
- binding distante y permutación;
- delayed copy con distractores;
- composición profunda/residual;
- cambios de escala/normalización;
- necesidades mezcladas dentro de un batch;
- interferencia, imbalance y revisita;
- control/RL parcialmente observable.

Cada capacidad tiene un control matched y una ablación. Una atención interna del regulador
no cuenta como atención adquirida por el fenotipo. Elegir un macro tampoco demuestra haberlo
compuesto a partir de átomos.

## Reward y restricciones

El bandit de expresión inmediata sí recibe el efecto potencial pareado de un candidato
contra un gemelo `NOOP` desde el mismo estado/RNG. CQL y PPO, en cambio, aprenden sólo de la
rama que fue realmente desplegada: estado siguiente real, duración real y reward factual.
Introducir el resultado de la rama contrafactual en su replay fingiría una transición que el
organismo nunca vivió.

La forma auditada del reward es:

`Δadaptation_AUC + 0.35·Δretention − 0.25·shock − 0.10·edit_distance`.

En el piloto RL online, la recompensa estructural es distinta y queda separada del reward
por paso: retorno de episodio completado dividido por el horizonte máximo, emitido una sola
vez al terminar o truncar y propagado por GAE sensible a duración. Episodios parciales no se
imputan y TD-error es telemetría, no objetivo del PPO estructural.

Parámetros, MACs, VRAM, interacciones y daño máximo son restricciones separadas. No pueden
compensarse mediante más accuracy. Las familias pesan igual y no se imputan valores
ausentes.

## Recursos y determinismo

- Piloto técnico CPU antes de GPU.
- Perfil de memoria antes de fijar workers.
- Máximo operacional inicial: 12 jobs, sólo después de comprobar VRAM/RAM.
- Seeds, generadores, orden de índices, ambiente, código y upstream checkpoints se hashean.
- `deterministic_algorithms` es obligatorio, cuDNN benchmark queda desactivado y CUBLAS usa
  workspace determinista; cualquier imposibilidad detiene la corrida.
- Se reportan parámetros residentes/activos, forward/backward MACs, parameter-steps,
  probes, sandboxes, controller updates, GPU-seconds, wall time y peak VRAM.

## Análisis

Contrastes pareados por donante con valores individuales, media/mediana/desviación,
bootstrap jerárquico del 95 % y fracción positiva. Se reportan endpoint, AUC, retención,
recovery, daño máximo y recursos. Las curvas y fallos por familia no se esconden en un macro.

Discovery no admite afirmaciones confirmatorias. El freeze confirmatorio sólo se crea si
el mecanismo pasa tests, los controles de recursos son factibles y los endpoints no cambian
después de observar resultados.
