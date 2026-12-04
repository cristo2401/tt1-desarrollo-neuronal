# Phase 5-SOL — protocolo y registro de estado

Estado: **DISCOVERY TÉCNICO V12 EJECUTADO; NO PREREGISTRADO; NO CONFIRMATORIO**.

Este documento separa implementación, observación y validación. La implementación V12 ejecuta; sus
seis seeds entregan evidencia interna; ningún mecanismo está validado porque los held-outs fueron
abiertos durante el desarrollo y varios controles causales siguen incompletos.
`configs/confirmatory_template.json` permanece `NOT_PREREGISTERED` con
`results_observed=false`.

## 1. Pregunta científica

> ¿Un organismo con primitivas perceptuales tipadas, compatibilidad atencional, reciclaje
> representacional acotado y memoria residual se adapta, retiene o recupera mejor que controles
> causalmente válidos e igualados en recursos?

La pregunta se divide por mecanismo: patrón C, recycler A, continuación T2, programa algebraico,
memoria K, herencia y, en un protocolo posterior, plasticidad estructural. Un score del sistema
completo no valida automáticamente sus partes.

## 2. Ledger de acceso y evidencia

| Fuente | Acceso actual | Uso permitido |
|---|---|---|
| Seis familias históricas (`text20`, `har`, `k49lt`, `cifar100`, `cartpole`, `acrobot`) | Tests abiertos en fases previas | Réplica ecológica/desarrollo |
| `PrimitiveArena/train_discovery` | Abierto | Entrenamiento y discovery |
| Held-outs algebra composition/depth | Abiertos durante V1–V12 | Desarrollo contaminado |
| `ModalPrimitiveArena/train_discovery` | Abierto | Entrenamiento y discovery |
| Held-outs modal composition/depth | Abiertos durante V1–V12 | Desarrollo contaminado |
| Arena confirmatoria futura | No creada | Congelar generador/templates/seeds antes de acceso |
| Suite externa futura | `NEW_EXTERNAL_SUITE_REQUIRED` | Definir antes de descargar |
| Test externo futuro | `SEALED_NOT_ACCESSED` | Prohibido hasta preregistro separado |

No existe hoy un `ARENA_EVAL` virgen. Renombrar un held-out actual no recuperaría independencia.

## 3. Arenas de discovery

### 3.1 Arena algebraica

`PrimitiveArena` es procedural, determinista y balanceada. Codifica datos más instrucciones
estructurales —no un ID opaco— para programas escalares/vectoriales con `ADD`, `MULTIPLY`,
`SIGMOID`, `TANH` y sus composiciones.

- 10 grafos en `train_discovery`;
- 6 grafos en `held_out_composition`;
- 4 grafos en `held_out_depth`;
- 640 ejemplos por defecto;
- blueprints/hashes y auditoría de no-solapamiento de grafos.

### 3.2 Arena modal

`ModalPrimitiveArena` contiene tres familias contrabalanceadas:

- `GRID [2,12,12]`: relación entre motivos locales;
- `SEQUENCE [32,3]`: orden/conjunción temporal diferida;
- `SET [16,6]`: binding distante con distractores incompatibles.

Cada familia usa 4 templates discovery, 3 held composition y 2 held depth; 864 ejemplos por defecto.
Los pares controlan shortcuts simples de media/norma. El runner continuo usa
A(grid)→B(temporal)→C(binding)→A y mide adaptación, retención y recovery.

## 4. Cronología V8→V12

| Revisión | Cambio | Observación que motivó el siguiente paso |
|---|---|---|
| V8 | Cabezas C/A, readout posicional y fusión de logits | C cambiaba logits, pero T2 rara vez decisiones |
| V9 | Gate de continuación tras primera iteración | T2 no superó consistentemente T1 |
| V10 | Coordenadas explícitas y máscara temporal no-futuro | Corrigió contrato geométrico; T2 siguió casi neutro |
| V11 | A como corrección residual de logits | La base todavía contenía ruta A/memory y el auxiliar no aislaba P/C |
| V12 | Banco P/C detached, base P+C limpia, correction head bias-free | C presenta señal composicional; A/T2 aún no |

V8–V11 son trazas de selección arquitectónica, no réplicas. V12
`CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12` es el candidato técnico actual, no un freeze
confirmatorio.

## 5. Contrato V12 ejecutado

- ocho tokens de dimensión 48 por rama P/C;
- coordenadas normalizadas para SEQUENCE y grid canónico 2×4 para GRID;
- máscara dura temporal `CAUSAL_NO_FUTURE_KEYS`;
- iteración 1 siempre activa; iteración 2 escalada por gate desde error RMS y candidate-step RMS;
- banco de A recibe values P/C detached;
- `pre_recycler_logits` contiene sólo P+C, sin A ni memoria;
- A entrega una corrección residual bias-free, inicialmente neutra;
- objetivo auxiliar recycler sobre base detached, peso 0.25;
- penalización L2 del cambio desplegado, peso 0.01;
- K=8 integrado, pero writes desactivados en esta campaña.

Presupuesto canónico: seis seeds pareadas 50901–50906, 240 updates algebraicos y 80 por etapa modal.

## 6. Resultado canónico V12: patrón C

Comparación entrenada `SOL_FULL_T2 − SOL_NO_PATTERN_SHAM`, bootstrap pareado descriptivo de seis
seeds:

| Endpoint | Delta medio | IC95% descriptivo | Lectura |
|---|---:|---:|---|
| Algebra composition AUC | +0.014431 | [0.005968, 0.024631] | señal positiva |
| Algebra composition endpoint | +0.026042 | [0.003472, 0.052951] | señal positiva |
| Algebra depth AUC | −0.001953 | [−0.008626, 0.008138] | inconcluso |
| Modal A-initial composition AUC | +0.073134 | [0.052951, 0.098535] | señal positiva |
| Modal A-initial depth AUC | +0.102214 | [0.089844, 0.116211] | señal positiva |
| Modal A-return composition AUC | +0.022135 | [0.013021, 0.030382] | señal positiva |
| Modal A-return depth AUC | +0.030273 | [0.007487, 0.052409] | señal positiva |

Sondas within-checkpoint Full:

- ablar C redujo grid held-composition en promedio 0.032986, IC [0.027778, 0.038194];
- ablar C redujo temporal held-depth en promedio 0.062500, IC [0.036458, 0.093750].

Interpretación limitada: V12 aporta evidencia interna reproducida de que C influye funcionalmente en
composición y en dos geometrías. No prueba superioridad causal confirmatoria: el sham ejecuta forward
sin backward equivalente y todos esos held-outs participaron en el desarrollo V1–V12.

## 7. Resultado canónico V12: recycler A/T2

Comparación entrenada `SOL_FULL_T2 − SOL_T1`:

- algebra composition AUC: −0.000868, IC [−0.001736, −0.000217];
- algebra depth AUC: +0.000163, IC [−0.002604, 0.002604];
- train discovery AUC: −0.000130, IC [−0.000781, 0.000521];
- resultados modales: cercanos a cero o mixtos;
- sonda de corrección unitaria grid-composition: −0.045139,
  IC [−0.048611, −0.041667].

La segunda iteración adaptativa no supera consistentemente T1 y en composición algebraica muestra
una pequeña desventaja descriptiva. No se atribuye superioridad a A/T2. `SOL_T1` además usa menos
cómputo de entrenamiento, por lo que no es un control equal-MAC.

## 8. Retención, recovery, K y estructura

Los endpoints de retención/recovery en `train_discovery` saturaron en 1.0. Sin gap que recuperar, no
son evidencia de memoria o resistencia a interferencia.

En todos los pilotos V8–V12:

- escrituras K de entrenamiento: 0;
- escrituras K de evaluación: 0;
- ocupación residual final: 0;
- hashes antes/después de evaluación congelada: idénticos.

K está integrado y es seguro bajo lectura/eval, pero su eficacia no fue probada. `FixedSlotBank` y el
motor transaccional tienen tests aislados; no están conectados al organismo. No existe evidencia de
crecimiento, poda, reactivación o reciclaje estructural.

## 9. Controles estáticos R2

El grid v1 produjo `NO_FEASIBLE_MATCH_IN_FIXED_GRID`. Después de perfilar V12 se congeló una enmienda
R2 retrospectiva, explícitamente post-hoc y ciega a performance. R2 añadió sólo `static_width=120` y
conservó el grid v1. Su archivo congelado mantiene `NOT_EXECUTED`; la ejecución posterior vive en
artefactos separados y no reescribe ese freeze.

### 9.1 Matching de recursos, batch 64

| Condición | Arquitectura | Parámetros | MACs train | Mismatch relevante |
|---|---|---:|---:|---:|
| SOL V12 | P/C/A/K | 73.789 | 179.466.624 | target |
| `STATIC_PARAM_MATCHED` | depth 4, width 120 | 73.682 | 14.054.400 | params 0,145% |
| `STATIC_COMPUTE_MATCHED` | depth 4, width 512 | 916.482 | 175.570.944 | MACs 2,171% |

El primero estima comparación a parámetros, pero no cómputo. El segundo estima comparación a
cómputo, pero no parámetros. No existe un único estático conjuntamente pareado.

### 9.2 Ejecución pareada de seis seeds

Los seis reruns SOL fueron byte-exactos respecto de los checkpoints canónicos V12 y sus payloads
científicos coincidieron al excluir sólo runtime/wall-time. No hubo errores.

| Contraste SOL−control | Endpoint composition | Endpoint depth | AUC composition | AUC depth |
|---|---:|---:|---:|---:|
| vs PARAM | +0.008681 [0.001736, 0.015625] | −0.032552 [−0.042969, −0.019531] | +0.003472 [−0.001845, 0.007161] | −0.009277 [−0.015951, −0.000977] |
| vs COMPUTE | +0.017361 [0.006944, 0.028646] | −0.023438 [−0.039063, −0.009115] | +0.006727 [−0.004991, 0.017144] | +0.004557 [−0.001465, 0.011230] |

En train AUC, SOL≈PARAM (+0.000065, IC cruza cero) y SOL fue peor que COMPUTE
(−0.045378, IC [−0.054036, −0.038021]). Conclusión: hay una señal específica de endpoint
composicional, pero un fallo consistente de profundidad y ninguna superioridad global frente a redes
estáticas.

## 10. Semántica de condiciones y límites

- `SOL_FULL_T2`: referencia V12 con dos candidatos, segunda continuación adaptativa;
- `SOL_T1`: una iteración; **no equal-MAC**;
- `SOL_NO_PATTERN_SHAM`: forward C bajo `no_grad`, salida descartada; backward no igualado;
- `STATIC_PARAM_MATCHED`: match válido de parámetros R2, cómputo muy inferior;
- `STATIC_COMPUTE_MATCHED`: match válido de MACs R2, parámetros muy superiores.

`T1ShamRecycler` iguala forward del recycler, pero no backward. Los nombres históricos
`SOL_T1_SHAM_EQUAL_MAC` y `SOL_NO_PATTERN_MATCHED` no describen los artefactos ejecutados.

## 11. Integridad observada

- status de runs `TECHNICAL_DISCOVERY_ONLY`;
- seis seeds completas por condición canónica/R2;
- evaluaciones frozen sin cambio de hashes ni writes;
- cero datos legacy o externos cargados;
- análisis pareado determinista con hashes, manifests y sidecars auditados;
- secuencia de índices de entrenamiento certificada con su limitación explícita;
- ninguna Arena confirmatoria fue creada.

Integridad técnica y reproducibilidad no equivalen a eficacia ni confirmación.

## 12. Próximo discovery permitido

1. diseñar un T1 con forward/backward pareados o abandonar el estimando equal-MAC;
2. diseñar un sham C que iguale entrenamiento, no sólo forward;
3. investigar el fallo de profundidad sin volver a etiquetar esos held-outs como test;
4. decidir si T2 se elimina, simplifica o recibe un objetivo causal mejor;
5. activar K en un protocolo separado con elegibilidad, writes y control no-memory;
6. mantener `FixedSlotBank` fuera de claims hasta integración y ablations de eventos;
7. congelar arquitectura/controles/análisis antes de generar una Arena nueva;
8. definir suite externa y licencia antes de cualquier descarga.

## 13. Requisitos de confirmación futura

- source tree, presupuesto y condiciones congelados;
- controles causales válidos o declarados inválidos de antemano;
- Arena **nueva**, con generador/templates/seeds/hashes congelados antes del primer acceso;
- suite externa definida antes de descarga y test aún `SEALED_NOT_ACCESSED`;
- endpoints, multiplicidad, seeds, reglas de exclusión y análisis preregistrados;
- `results_observed=false` hasta el freeze formal.

Las familias históricas sólo pueden ser réplica ecológica. No reemplazan una suite externa untouched.

## 14. Veredictos permitidos

Hoy sólo se permiten:

- `TECHNICAL_DISCOVERY_ONLY`;
- `PATTERN_SIGNAL_IN_CONTAMINATED_DEVELOPMENT`;
- `NO_CONSISTENT_T2_ADVANTAGE`;
- `DEPTH_GENERALIZATION_FAILURE`;
- `MECHANISM_NOT_TESTED` para K y estructura;
- `INVALID_RESOURCE_CONTROL` para shams no pareados.

`VALIDATED` y todos los veredictos `SOL_GO_*` están prohibidos hasta una nueva Arena confirmatoria,
suite externa untouched y controles preregistrados válidos.
