# Contrato arquitectónico de Phase 5-SOL

Estado: `IMPLEMENTED_DISCOVERY_REVISION_V12`; no congelado para confirmación.

Este documento distingue la arquitectura que ejecutan hoy los pilotos de las extensiones que sólo
existen como infraestructura aislada. La autoridad final de shapes, inicialización y telemetría es el
código bajo `src/neurodev_phase5sol/`.

## 1. Alcance y revisiones

SOL toma de arquitecturas de reciclaje modernas una idea general: mantener representaciones
complementarias y refinarlas con pesos compartidos. No copia el problema, las representaciones ni el
procedimiento de AlphaFold. Sus restricciones son tipos tensoriales, layout, source, máscara de
compatibilidad, coste y preservación funcional.

| Revisión | Cambio material | Evidencia disponible |
|---|---|---|
| V8 `TRI_AUX_POSITIONAL_RECYCLER_V8` | Cabezas auxiliares frescas C/A, readouts posicionales y fusión de logits por interfaz | Pilotos técnicos algebra y modal, seed 50999 |
| V9 `ADAPTIVE_BOUNDED_RECYCLER_V9` | Controlador que escala cada continuación posterior a la primera | Pilotos técnicos algebra y modal, seed 50999 |
| V10 `COORDINATE_CAUSAL_RECYCLER_V10` | Coordenadas explícitas y máscara causal para secuencias | Pilotos técnicos algebra y modal, seed 50999 |
| V11 `RESIDUAL_CORRECTION_RECYCLER_V11` | A pasa de mezcla sustitutiva a corrección residual | Intermedio técnico, seed 50999; aislamiento incompleto |
| V12 `CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12` | Banco P/C detached, base P+C limpia y corrección conservadora bias-free | Campaña canónica de 6 seeds y controles estáticos R2 |

Las revisiones V1–V11 son historia de ingeniería. No son réplicas estadísticas y no se combinan con
las seis seeds V12 para aumentar `n`.

## 2. Interfaces y representaciones P/C/A/K

Cada `InterfaceSpec` declara `input_features`, outputs, layout, source y geometría. No incluye el
nombre del dataset ni una señal de etapa curricular. Para un batch, P y C producen ocho tokens de
dimensión 48:

```text
P_m(x) ∈ R^(B×8×48)   fenotipo rápido
C_m(x) ∈ R^(B×8×48)   patrón sensible al layout
```

- **P — fenotipo rápido.** Adapter y cabeza frescos por interfaz.
- **C — patrón.** Conv2d para GRID, Conv1d para SEQUENCE y vía compatible con SET/vector; conserva
  posición antes de su cabeza auxiliar.
- **A — recycler.** Atención multi-head, compatibilidad dura/blanda y programa algebraico tipado.
- **K — memoria residual.** Ocho prototipos con lectura coseno y escritura EMA opt-in.

Los tokens portan `value`, `valid`, `role`, `layout`, coordenadas, `source_type` y confiabilidad. V10
asigna posiciones normalizadas a SEQUENCE y un layout canónico 2×4 a los ocho tokens GRID. La
compatibilidad dura bloquea padding, relaciones tensorialmente inválidas y, entre tokens SEQUENCE no
memory, toda key futura. El gate blando de atención es una utilidad aprendida y no una prueba causal.

Desde V8 hay cabezas auxiliares frescas y no heredables para C y A. V12 mezcla logits P/C como base y
añade la contribución A como corrección residual; ya no permite que A reemplace directamente una
predicción P+C competente. Las cabezas no se consideran genoma.

## 3. Programa algebraico tipado

La DSL admite actualmente:

```text
unarias:  IDENTITY, PROJECT, SIGMOID, TANH, SOFTMAX, NORM
binarias: ADD, MULTIPLY, GATED_ADD
```

Un `AlgebraProgram` serializa inputs, nodos, aristas, firmas, límites y outputs. El compilador rechaza
ciclos, aridad incorrecta, shapes incompatibles, nodos inalcanzables y presupuestos excedidos. El
programa de referencia del recycler es un residual neutral `PROJECT(residual)` + `GATED_ADD(base, …)`;
su JSON y SHA-256 aparecen en cada artefacto.

La presencia de operadores en la DSL no demuestra que el organismo haya descubierto o reutilizado
programas. Esa afirmación necesita ablaciones y una arena confirmatoria nueva.

## 4. Recycler V9–V12: continuación adaptativa pero acotada

El recycler recibe la concatenación de tokens P, C y, si están ocupados, K. Desde V12 los values P/C
entran detached: A puede observarlos, pero su objetivo correctivo no puede reescribir P/C a través del
banco. En cada iteración calcula
atención compatible, un error de reconstrucción y un estado candidato con el mismo conjunto de
pesos. V9 conserva un máximo fijo de iteraciones; en los pilotos Full ese máximo es dos.

Para cada muestra:

```text
Z_0 = B
Z_1 = Candidate(Z_0)                         # siempre aplicado

e_t = RMS(B - W_rec Z_(t-1))
s_t = RMS(Candidate(Z_(t-1)) - Z_(t-1))
q_t = sigmoid(Linear(stopgrad([e_t, s_t])))
Z_t = Z_(t-1) + q_t · (Candidate(Z_(t-1)) - Z_(t-1))
```

El controlador nace con pesos cero y bias `logit(0.2)`. Sus sensores están detached para que las
ramas no los deformen con el único propósito de manipular el gate, pero el controlador sí recibe
gradiente a través de la mezcla del candidato. No recibe interface-key ni task-ID. El registro de
herencia del recycler incluye explícitamente `continue_controller`.

Interpretación exacta:

- la primera iteración es incondicional;
- sólo las iteraciones posteriores tienen continuación adaptativa;
- `q_t` escala suavemente el paso: no hay decisión discreta ni early exit;
- el candidato se calcula antes del gate, por lo que V9–V12 no ahorran MACs forward;
- el máximo sigue fijo (`T=2` en Full; la clase permite 1, 2 o 4);
- esto es reciclaje **representacional**, no reutilización estructural de slots.

V8 aplicaba la segunda iteración sin este gate adaptativo. La campaña V12 encontró T2≈T1 en la
mayoría de métricas y una pequeña desventaja de T2 en AUC de composición algebraica; por tanto la
continuación funciona técnicamente, pero no tiene evidencia de superioridad.

## 5. Salida conservadora y aislamiento causal V12

V11 introdujo una corrección residual, pero su “pre-recycler” todavía podía contener una ruta
derivada de A/memory y el auxiliar podía influir P/C. V12 corrige ambos problemas:

```text
base_logits = mix_gate(P_logits, C_logits)                 # sólo P+C
A_input      = concat(stopgrad(P_tokens), stopgrad(C_tokens), K)
A_delta      = Recycler(A_input)
attention_correction = Linear_no_bias(flatten(A_delta))
memory_correction    = Linear(residual_hidden, stopgrad(W_main), bias=None)
correction   = attention_correction + memory_correction
logits       = base_logits + sigmoid(g_A) · correction
```

La correction head nace funcionalmente neutra, no tiene bias y pertenece al grupo de optimización
`recycler`. El auxiliar de A entrena `stopgrad(base_logits)+correction` con peso 0.25; una penalización
L2 de peso 0.01 limita el cambio desplegado `logits-base_logits`. La base reportada por
`pre_recycler_logits` excluye A y memoria.

Este aislamiento hace interpretable la sonda de corrección dentro de un checkpoint, pero no la vuelve
confirmatoria: la propia revisión se diseñó mirando held-outs y el control T1 sigue sin equal-MAC.

## 6. Semántica real de las condiciones actuales

| Condición | Qué ejecuta | Limitación causal |
|---|---|---|
| `SOL_FULL_T2` | Dos candidatos; el primero completo y el segundo escalado adaptativamente; corrección V12 | Referencia de discovery, no confirmación |
| `SOL_T1` | Una sola iteración | Menos forward y backward; no equal-MAC |
| `SOL_NO_PATTERN_SHAM` | Forward de C bajo `no_grad`, salida descartada y tokens C reemplazados por cero | Forward aproximado sí; backward no igualado |

`T1ShamRecycler` existe como instrumento de perfilado: añade un segundo forward sin gradiente. Puede
igualar MACs forward del recycler, pero no MACs diferenciables ni coste completo de entrenamiento.
No debe renombrarse como equal-MAC hasta validar ambos sentidos.

## 7. Memoria residual EMA integrada

`ResidualPrototypeMemory(capacity=8, dimension=48)` implementa lectura por similitud coseno. La
escritura requiere `allow_memory_write=True`, modo training y una máscara explícita de elegibilidad;
actualiza prototipos mediante EMA. Evaluación/inference no puede escribir.

En todos los pilotos V8–V12 registrados:

- escrituras de entrenamiento: 0;
- escrituras de evaluación: 0;
- ocupación modal final: 0;
- hashes pre/post evaluación congelada: idénticos.

Por tanto K está integrado y su seguridad básica fue ejercitada, pero su utilidad, retención,
reemplazo y herencia no fueron probados.

## 8. Banco estructural transaccional: infraestructura aislada

`FixedSlotBank` y `StructuralTransactionEngine` implementan capacidad fija y estados `EMPTY`,
`IMMATURE`, `MATURE`, `DORMANT` y `ARCHIVED`, junto con ownership tipado, snapshots, comprobaciones,
commit y rollback. Sus tests ejercitan transiciones y restauración exacta.

El banco no está conectado a `ThreeBranchPrimitiveOrganism`, a los pilotos ni al protocolo
confirmatorio. Ningún resultado actual demuestra `BIRTH`, poda, merge, reactivación o reciclaje de
estructura durante aprendizaje. Integrarlo exigirá, en orden:

1. definir qué módulo/slot afecta al forward del organismo;
2. sincronizar pesos, buffers, optimizador y RNG en la transacción;
3. medir preservación funcional y daño sobre anchors;
4. crear shams de eventos y recursos;
5. congelar un protocolo causal nuevo antes de evaluar.

No se debe confundir este banco con la memoria residual EMA K.

## 9. Herencia implementada y fronteras

El registro explícito admite `SENSOR_PACKAGE`, `RECYCLER`, `ALGEBRA_BLUEPRINT` y
`RESIDUAL_MEMORY`. Para el recycler se registran sus módulos y parámetros concretos, incluido el
controlador de continuación V9+; el blueprint debe coincidir antes de cargar pesos.

Siempre frescos/no heredables:

- adapters de P, heads principales y auxiliares;
- gates de fusión por interfaz si el contrato experimental no los registra por separado;
- optimizador, replay, batches, RNG vivo y estado transitorio `Z_t`;
- etiquetas, Q-values y cualquier salida específica de tarea.

Que un componente sea serializable y transferible no prueba herencia útil. La comparación causal
`heredado vs reiniciado` todavía no se ejecutó bajo un protocolo válido de SOL.

## 10. Arenas y geometría

`PrimitiveArena` separa grafos algebraicos completos entre discovery, composición retenida y
profundidad retenida. `ModalPrimitiveArena` separa plantillas completas en GRID, SEQUENCE y SET,
incluye distractores incompatibles y un schedule A→B→C→A. Ambas registran hashes, blueprints y
auditoría de no-solapamiento.

Esa separación estructural sigue siendo útil para medir extrapolación de desarrollo, pero ya no
constituye sellado: los held-outs fueron observados durante V1–V12.

## 11. Controles estáticos R2

El grid v1 no encontró un control conjunto. La enmienda retrospectiva R2, congelada sin mirar
performance, añadió únicamente `static_width=120` y conservó el resto del grid. Para batch 64:

| Perfil | Parámetros | MACs de entrenamiento | Match relevante |
|---|---:|---:|---|
| SOL V12 | 73.789 | 179.466.624 | target |
| estático d4/w120 | 73.682 | 14.054.400 | parámetros: 0,145% |
| estático d4/w512 | 916.482 | 175.570.944 | cómputo: 2,171% |

Son dos estimandos separados: el param-matched usa mucho menos cómputo y el compute-matched muchos
más parámetros. Ninguno es un control conjunto de ambas variables. La campaña posterior al freeze
R2 se registra en artefactos separados y no reescribe el status histórico `NOT_EXECUTED` del freeze.

## 12. Telemetría mínima

- revisión, condición, seed, configuración y hashes de specs/blueprints;
- parámetros asignados, entrenables y por grupo;
- MACs forward y diferenciables, parámetros-paso, wall time y memoria;
- contribución/logits de P, C y A;
- entropía, gates, fracción bloqueada, delta RMS y residual RMS por iteración;
- probabilidad de continuación V9+ después de la primera iteración;
- ocupación, lecturas y escrituras EMA;
- hashes del modelo antes/después de toda evaluación congelada;
- si algún día se integra el banco: evento, snapshot, daño, commit/rollback y estado de slots.

Sin controles válidos y sin esta telemetría sólo puede afirmarse que una red recurrente obtuvo un
score de desarrollo, no que aprendió primitivas, memoria o plasticidad estructural.
