# Phase 5.6 — informe científico del genoma residual seguro

Estado: `P56_TINY_RETENTION_GAIN_NONINFERIORITY_NOT_MET_NO_GENOME_RECOVERY`.

## Intervención prospectiva

Phase 5.6 no reanalizó las semillas de 5.5. Congeló el actor fenotípico fuerte, corrigió la aplicación
del genoma para usar valores crudos, añadió una compuerta contextual y penalizó escrituras, magnitud
genética y apertura de compuerta. Solo actor genotípico, compuerta y crítico recibieron gradientes PPO.
Se preregistraron 12 semillas nuevas y el controlador mediano de tres entrenamientos.

Se repitieron las tres pasadas completas: 84 vidas, 336 archivos y 1.344 curvas. Todas las inferencias
preservaron exactamente los pesos, el controlador recibió cero updates y no se cargaron tests oficiales.

## Resultados

| Condición | Adquisición | Retención congelada | Olvido | Parámetros finales |
|---|---:|---:|---:|---:|
| Genoma seguro conjunto | 0.94626 | 0.96915 | 0.00979 | 32.008 |
| Seguro, genoma congelado | 0.94615 | 0.96877 | 0.00992 | 32.008 |
| Controlador conjunto v1 | 0.94191 | **0.97695** | **0.00370** | 32.008 |
| RL solo fenotípico | **0.95283** | 0.97289 | 0.00657 | 32.008 |
| Miope, 7 módulos | 0.93182 | 0.95045 | 0.02457 | 39.908 |
| Aleatorio seguro | 0.89868 | 0.83455 | 0.08468 | 88.573 |
| MLP estático | 0.91298 | 0.93929 | 0.01693 | 20.216 |

Contrastes pareados:

- Seguro conjunto − seguro congelado, retención: `+0.000380`, CI95
  `[+0.000086,+0.000714]`.
- Seguro conjunto − seguro congelado, adquisición: `+0.000109`, CI95
  `[−0.000014,+0.000237]`.
- Seguro conjunto − v1, retención: `−0.00780`, CI95 `[−0.01516,−0.00174]`.
- Seguro conjunto − v1, adquisición: `+0.00434`, CI95 `[−0.00228,+0.01175]`.
- Seguro conjunto − solo fenotipo, adquisición: `−0.00657`, CI95
  `[−0.01300,−0.00150]`.
- V1 − solo fenotipo: `+0.00406` de retención, CI95 `[+0.00042,+0.00838]`, pero
  `−0.01091` de adquisición, CI95 `[−0.02079,−0.00271]`.

El margen preregistrado de no-inferioridad era `−0.01` contra RL fenotípico. Aunque la media segura
quedó dentro, el límite inferior fue `−0.01300`; por tanto el criterio no se cumple.

## Recuperación

Genoma seguro heredado − genoma puesto en cero: `+0.000002` de AUC, CI95
`[−0.000006,+0.000012]`. No hay efecto. Los pesos heredados sí superan con amplitud a la anatomía
igualada reinicializada: `+0.18488`, CI95 `[+0.17174,+0.19697]`.

## Conclusión

La compuerta hizo lo esperado operacionalmente: redujo drásticamente el daño y conservó una ganancia
de retención diminuta. No demostró no-inferioridad frente al mejor fenotipo, no superó al controlador
v1 en retención y no hizo que el genoma acelerara el fine-tuning. La evidencia favorece un controlador
fenotípico aprendido con pesos/anatomía heredables; el vector genético actual debe considerarse una
hipótesis prometedora pero no validada. El siguiente avance debería cambiar la semántica de crédito
genético —por ejemplo opciones temporales/recurrentes que escriban y borren genes seleccionados—, no
simplemente añadir más módulos o más semillas al mismo controlador.

