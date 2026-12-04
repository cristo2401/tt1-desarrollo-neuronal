# Phase 5.7 — informe científico de opciones genéticas temporales

Estado: `P57_OPTIONS_ACTIVE_NO_VALIDATED_GENETIC_MEMORY`.

## Pregunta

Phase 5.7 probó la última explicación plausible del fallo genético de 5.5/5.6: crédito temporal
insuficiente. El actor fenotípico rápido quedó congelado y un GRU lento aprendió cinco opciones
auditables: mantener, comprometer el experto elegido, debilitar el gen dominante, borrar y consolidar.
PPO fue entrenado con resultados reales de organismos, no solo utilidades del banco: adquisición,
retención, olvido, coste estructural y coste de escritura.

Tres semillas de controlador ejecutaron en total 6.912 transiciones meta-RL y 69.120 updates de
organismos en `T_EVO_P5`. Se congeló la semilla mediana 8102 antes de la campaña. Un piloto detectó
que evaluar greedy descartaba la política categórica aprendida; una enmienda prospectiva congelada
estableció muestreo reproducible durante adquisición y argmax en inferencia/recuperación.

## Campaña canónica

Se ejecutaron 12 semillas nuevas, 12 tareas y ocho condiciones: 96 vidas, 384 archivos de recuperación
y 1.536 curvas. Los tests oficiales permanecieron sellados, los 96 hashes de pesos no cambiaron durante
inferencia y el controlador recibió cero updates canónicos.

| Condición | Adquisición | Retención congelada | Olvido | Parámetros finales |
|---|---:|---:|---:|---:|
| Option Joint | 0.94512 | 0.96621 | 0.01257 | 32.008 |
| Option, genoma congelado | 0.94513 | 0.96618 | 0.01282 | 32.008 |
| Option, GRU reiniciado | 0.94523 | 0.96579 | 0.01263 | 32.008 |
| Genoma seguro v2 | **0.95151** | **0.96974** | 0.00846 | 32.008 |
| Genoma conjunto v1 | 0.93397 | 0.96195 | **0.00576** | 32.008 |
| RL solo fenotípico | 0.94532 | 0.96818 | 0.01082 | 32.008 |
| Aleatorio seguro | 0.90508 | 0.84783 | 0.07789 | 87.013 |
| MLP estático | 0.93561 | 0.95789 | 0.01329 | 20.216 |

## Contrastes preregistrados

- Option Joint − genoma congelado, retención: `+0.000027`, CI95
  `[−0.000936,+0.001370]`.
- Option Joint − memoria GRU reiniciada: `+0.000416`, CI95
  `[−0.000407,+0.001542]`.
- Option Joint − v1: `+0.004254`, CI95 `[−0.017791,+0.035632]`.
- Option Joint − fenotipo puro, retención: `−0.001976`, CI95
  `[−0.009942,+0.003649]`.
- Option Joint − fenotipo puro, adquisición: `−0.000197`, CI95
  `[−0.012621,+0.011020]`.

El margen de no-inferioridad era `−0.01`; el límite inferior `−0.012621` no lo supera. Por historia,
el genoma aportó `+0.00104` en relacional, `−0.00088` en temporal y `−0.00008` en local. La memoria
GRU aportó `+0.00187` en relacional, pero no un efecto global concluyente.

Las opciones sí estuvieron activas en Option Joint: 40 KEEP, 18 COMMIT, 37 DECAY, 39 ERASE y 10
CONSOLIDATE. Joint y genoma congelado recibieron exactamente los mismos conteos, confirmando un
comparador pareado. La magnitud L1 media del genoma final fue solo `0.125`: PPO aprendió a borrar o
debilitar con más frecuencia de la que consolidó.

## Recuperación

Genoma heredado − genoma cero produjo exactamente `0.000000` de AUC en las 12 vidas. En cambio,
pesos/anatomía heredados − anatomía igualada reinicializada produjo `+0.18647`, CI95
`[+0.17262,+0.20069]`. La memoria reutilizable está demostrada en pesos y estructura; no en estos
siete sesgos genéticos.

## Conclusión y decisión

La explicación “faltaba RL temporal” queda probada operacionalmente y refutada como solución: el GRU,
las opciones y la recompensa real funcionan, pero no vuelven causalmente útil al genoma escalar. No es
científicamente razonable añadir más semillas, residuales o ajustes a la misma representación.

Phase 5 queda fuerte en control fenotípico, crecimiento modular, retención estructural y recuperación
de pesos. La rama de genoma como sesgos de logits se congela como hipótesis no validada. Si una fase
futura reabre herencia genética, debe cambiar el objeto almacenado —por ejemplo adaptadores de bajo
rango, máscaras de rutas o fast weights consolidados— y no presentar otra variante de estos escalares.

