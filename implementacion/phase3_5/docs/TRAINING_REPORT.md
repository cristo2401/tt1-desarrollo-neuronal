# Informe científico final — Phase 3.5

Fecha de cierre: 20 de agosto de 2026. Tarea: CIFAR-10 estacionario. Todas las cifras son medias de
cinco semillas pareadas; los intervalos son IC95% t de Student. El test oficial se abrió una sola vez
después de congelar protocolo, selección de runs y análisis de validation.

## Pregunta y diseño

El experimento pregunta si un organismo que nace deliberadamente pequeño puede detectar falta de
capacidad, crecer con mutaciones que preservan su función y usar mejor sus recursos que controles
sin diagnóstico. La red base fue un MLP `3072 → 16 → 10` de 49.338 parámetros. El controlador podía
duplicar su ancho y posteriormente añadir bloques, bajo un límite duro de ocho millones de
parámetros. Cada vida recibió 12.000 actualizaciones AdamW con batch 512.

Se separaron 40.000 ejemplos para actualizar pesos, 5.000 para diagnóstico estructural y 5.000 para
validation. El test oficial de 10.000 imágenes no participó en decisiones. Las cinco condiciones
fueron `ADAPTIVE`, red inicial pequeña, red final desde el paso cero, red estática igualada por MACs y
la trayectoria anatómica del adaptativo con momentos de crecimiento no diagnósticos.

## Lo que hizo el organismo

Las cinco vidas adaptativas crecieron exactamente cinco veces, siempre por `WIDEN`, desde 49.338
hasta 1.578.506 parámetros (32,0 veces el tamaño inicial):

| Semilla | Pasos de crecimiento |
|---:|---|
| 3801 | 1.900, 3.700, 4.500, 5.700, 6.200 |
| 3802 | 1.100, 2.800, 4.200, 4.700, 5.300 |
| 3803 | 4.400, 6.300, 7.000, 7.600, 8.400 |
| 3804 | 2.400, 3.900, 4.600, 5.700, 6.200 |
| 3805 | 1.600, 3.700, 5.600, 6.200, 6.700 |

La variación entre semillas muestra que no fue un temporizador fijo. El controlador se detuvo en
ancho 512 y no añadió bloques: al final ya no coexistían plateau, subcapacidad y brecha de
generalización segura. De los 25 créditos medidos 500 pasos después de crecer, 15 fueron útiles
(60%); la ganancia relativa mediana de loss fue 0,93% y la media 0,35%. Esto demuestra que el motor
puede crecer, pero también que la política todavía concede capacidad en momentos localmente
improductivos.

## Resultados de validation congelados

| Condición | Accuracy final | AUC de aprendizaje | Parámetros finales | MACs acumulados |
|---|---:|---:|---:|---:|
| `ADAPTIVE` | 50,15% | 47,30% | 1.578.506 | 15,15 billones |
| `STATIC_SMALL` | 43,01% | 42,54% | 49.338 | 0,91 billones |
| `STATIC_FINAL` | 52,74% | 51,64% | 1.578.506 | 29,09 billones |
| `STATIC_COMPUTE` | 49,67% | 50,11% | 822.554 promedio | 15,16 billones |
| `YOKED_COMPUTE` | 48,80% | 48,43% | 1.578.506 | 15,15 billones |

Diferencias pareadas de `ADAPTIVE`:

| Control | Endpoint (pp) | IC95% | AUC (pp) | IC95% |
|---|---:|---:|---:|---:|
| `STATIC_SMALL` | +7,14 | [+6,36, +7,92] | +4,75 | [+3,73, +5,77] |
| `STATIC_FINAL` | −2,60 | [−3,08, −2,11] | −4,34 | [−5,39, −3,30] |
| `STATIC_COMPUTE` | +0,48 | [−0,99, +1,94] | −2,81 | [−3,51, −2,11] |
| `YOKED_COMPUTE` | +1,34 | [+0,92, +1,76] | −1,13 | [−1,62, −0,64] |

## Confirmación única en test

| Condición | Accuracy test | IC95% |
|---|---:|---:|
| `ADAPTIVE` | 49,62% | [49,14%, 50,10%] |
| `STATIC_SMALL` | 43,42% | [42,64%, 44,20%] |
| `STATIC_FINAL` | 52,06% | [51,83%, 52,29%] |
| `STATIC_COMPUTE` | 49,21% | [48,17%, 50,25%] |
| `YOKED_COMPUTE` | 48,31% | [47,80%, 48,81%] |

En test, `ADAPTIVE − STATIC_SMALL` fue +6,20 pp, IC95% [+5,41, +6,99]; frente a
`YOKED_COMPUTE`, +1,31 pp, IC95% [+0,62, +2,01]. Frente a `STATIC_COMPUTE` fue +0,41 pp, IC95%
[−0,71, +1,54], sin diferencia concluyente. Frente a `STATIC_FINAL` fue −2,44 pp, IC95%
[−3,10, −1,78]. El patrón replicó la lectura pretest y no cambió la conclusión seleccionada.

## Seguridad, recursos y reproducibilidad

- 25/25 vidas canónicas y 300.000 optimizer steps totales;
- cero NaN/Inf, rollbacks, rechazos por recursos y violaciones de presupuesto;
- predicción 100% concordante inmediatamente después de cada mutación y optimizer migrado;
- checkpoints finales restaurados y verificados;
- hashes de split, protocolo, configuración y código consistentes entre las 25 vidas;
- error máximo de igualdad de MACs: 0% para `YOKED_COMPUTE` y 0,165% para `STATIC_COMPUTE`;
- pico de VRAM primaria: 0,138 GiB; el límite de ocho millones nunca fue necesario;
- test con hash `8e2eb146…f65b`, contador de apertura final igual a uno.

El tiempo GPU medido por vida fue aproximadamente 14,5–14,9 segundos en esta RTX 5090. Es una
medición útil para reproducibilidad local, no una medida portátil de costo entre equipos.

## Conclusión y siguiente paso

Phase 3.5 sí demuestra que el sistema detecta presión de capacidad, crece de forma transaccional y
rescata una red subdimensionada. También proporciona evidencia reproducida en test de que decidir
cuándo crecer mejora el resultado final frente a usar exactamente las mismas mutaciones y MACs en
otro calendario.

No demuestra que sea mejor que toda asignación estática del mismo cómputo: allí la diferencia final
es incierta y la AUC favorece al estático. Tampoco demuestra que cada crecimiento sea útil. La
conclusión correcta es una ventaja calificada de timing en el endpoint con un costo en velocidad de
aprendizaje.

Esto basta para pasar a Phase 4 sin confundir capacidad con evolución. La mejora prioritaria del
controlador es anticipar crecimientos útiles y rechazar los de crédito negativo. Una réplica futura
debería usar un tronco convolucional/modular y más tareas, manteniendo los mismos controles pareados.
