# Phase 5.5 — informe científico

Estado: `P55_MIXED_JOINT_CONTROL_EVIDENCE`.

## Pregunta y diseño

Se evaluó un controlador PPO que modifica simultáneamente el fenotipo (elección/adición de módulo) y
un vector genotípico de siete sesgos heredables. La gramática incluyó MLP, CONV1D, convolución
dilatada residual, GRU, atención, residual MLP y residual gated-MLP. El controlador nunca recibió
task-ID. `T_EVO_P5`, `T_META_P5` y `T_TEST_P5` permanecieron separados; los tests oficiales no se
cargaron.

La campaña preregistrada contiene 12 semillas, 12 tareas por vida y siete condiciones. Las tres
pasadas fueron adquisición, inferencia totalmente congelada y recuperación por fine-tuning. Hay 84
vidas, 336 archivos de recuperación y 1.344 curvas familia-condición. Los 84 hashes de pesos quedaron
idénticos antes/después de inferencia y hubo cero actualizaciones del controlador canónico.

## Resultados de las vidas

| Condición | Adquisición | Retención congelada | Olvido | Parámetros finales |
|---|---:|---:|---:|---:|
| Joint RL | 0.92640 | **0.97538** | **0.00353** | 32.008 |
| Mismo RL, genoma congelado | 0.95034 | 0.97097 | 0.00717 | 32.008 |
| RL solo fenotípico | **0.95047** | 0.97179 | 0.00751 | 28.456 |
| Miope, 7 módulos | 0.93024 | 0.94583 | 0.02614 | 35.168 |
| Miope, gramática antigua | 0.93018 | 0.94617 | 0.02612 | 35.168 |
| Aleatorio seguro | 0.89876 | 0.81454 | 0.09481 | 80.065 |
| MLP estático | 0.90894 | 0.94042 | 0.01648 | 20.216 |

Contrastes pareados de retención, bootstrap por vida:

- Joint − genoma congelado: `+0.00441`, CI95 `[+0.00007,+0.00907]`.
- Joint − solo fenotipo: `+0.00359`, CI95 `[−0.00033,+0.00821]`.
- Solo fenotipo − gramática antigua: `+0.02562`, CI95 `[+0.00830,+0.04564]`.
- Joint − aleatorio: `+0.16083`, CI95 `[+0.10755,+0.21560]`.
- Joint − MLP: `+0.03496`, CI95 `[+0.00990,+0.07373]`.

La ventaja genotípica de retención tuvo un costo claro: Joint − genoma congelado en adquisición fue
`−0.02395`, CI95 `[−0.04485,−0.00610]`. Por historia fue `+0.01347` en relacional,
`+0.00035` en temporal y `−0.00060` en local. El actor genotípico saturó genes MLP/CONV, por lo que
el efecto medio esconde una especialización útil pero frágil.

## Recuperación

Los pesos heredados Joint superaron a la misma anatomía reinicializada en AUC de recuperación por
`+0.17398`, CI95 `[+0.16126,+0.18770]`. Sin embargo, conservar el genoma frente a ponerlo en cero
produjo `−0.00102`, CI95 `[−0.01617,+0.01504]`. La memoria de recuperación está en los pesos y la
anatomía, no está demostrada en el vector genético.

## Residuales y gramática

En el banco de ensayos los ganadores fueron principalmente CONV1D, GRU, MLP y atención. Las
condiciones aprendidas no eligieron los residuales nuevos; solo el control aleatorio los exploró. El
selector miope con siete módulos no mejoró al de cuatro (`−0.00034` de retención, CI cruzando cero).
Esto refuta que ampliar la biblioteca, sin mejorar el crédito estructural, sea suficiente.

## Conclusión

Sí hay aprendizaje estructural superior a azar, MLP y heurística miope, y hay una pequeña señal de que
el genoma puede favorecer retención relacional. No hay evidencia de que el genoma mejore recuperación
ni de que el controlador conjunto domine al fenotípico: intercambia adquisición por estabilidad. Esa
conclusión motivó prospectivamente Phase 5.6.

