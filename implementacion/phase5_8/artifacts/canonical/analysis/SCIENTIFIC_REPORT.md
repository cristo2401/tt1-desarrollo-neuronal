# Phase 5.8 — informe científico del genoma neural heredable

Estado: `P58_VALIDATED_NEURAL_GENOME`.

## Cambio experimental

Phase 5.7 dejó congelado el control fenotípico y falsó el genoma de siete sesgos escalares. Phase 5.8
separó un sustrato genético neural del cuerpo: cabeza rápida, adaptador low-rank, memoria atencional y
bloque residual gated. La rama se serializa y puede reiniciarse o transferirse sin tocar pesos ni
anatomía del organismo. El task-ID y la familia no fueron entradas.

El descubrimiento comparó 16 configuraciones en 48 vidas `T_EVO_P5`. La regla preregistrada eligió
atención–residual, rank 8, ocho slots y escala 0.6, con 21.316 parámetros; atención sola con cuatro
slots fue la alternativa congelada. La selección ocurrió antes de las semillas canónicas.

## Campaña canónica

Se ejecutaron 108 vidas, 480 archivos de recuperación y 1.920 curvas. Cada vida tuvo doce tareas,
inferencia cronológica congelada y fine-tuning en cuatro familias. Los tests oficiales permanecieron
sellados y el controlador recibió cero actualizaciones.

| Condición | Adquisición | Retención congelada | Olvido | Parámetros totales | Genoma |
|---|---:|---:|---:|---:|---:|
| AR consolidated | 0.96794 | 0.98010 | 0.00673 | 53324 | 21316 |
| AR dual | 0.96779 | 0.97990 | 0.00674 | 53324 | 21316 |
| AR joint | 0.96994 | 0.97955 | 0.00570 | 53324 | 21316 |
| Reset/task | 0.95563 | 0.95979 | 0.02506 | 53324 | 21316 |
| Genome frozen | 0.95114 | 0.96857 | 0.01335 | 53324 | 21316 |
| Attention | 0.96949 | 0.98047 | 0.00515 | 42811 | 10803 |
| Fast head | 0.94838 | 0.96862 | 0.01255 | 33210 | 1202 |
| No genome | 0.94874 | 0.96943 | 0.01126 | 32008 | 0 |
| Capacity body | 0.96796 | 0.97984 | 0.00677 | 53324 | 21316 |

El genoma atención–residual consolidado mejoró adquisición en
`+0.01919` y retención en
`+0.01067` frente a no usar genoma.
Reiniciarlo en cada tarea redujo retención a
`0.95979` y casi cuadruplicó el
olvido, evidencia de que la acumulación entre tareas —no solo la capacidad instantánea— importa.

## Hipótesis preregistradas

- H1, adquisición no inferior: `+0.019192, CI95 [+0.006219, +0.034370]`;
  resultado `True`.
- H2, efecto causal del genoma con mismo cuerpo: `+0.045445, CI95 [+0.028685, +0.064275]`;
  resultado `True`.
- H3, genoma transferido a cuerpo nuevo: `+0.177413, CI95 [+0.166814, +0.188417]`;
  resultado `True`.
- H4, consolidación sobre dual: `+0.000194, CI95 [-0.000185, +0.000552]`;
  resultado `False`.
- H5, genoma completo sobre cada componente: resultado
  `True`.
- H6, transferencia sobre el control de capacidad: `+0.177413, CI95 [+0.166748, +0.188213]`;
  resultado `True`.

## Evidencia causal y recuperación

Con el cuerpo fijo, retirar el genoma antes de inferencia redujo exactitud en
`+0.11774`
(CI95 `+0.05510` a
`+0.18368`). Al usar exactamente el mismo cuerpo nuevo,
el genoma heredado aportó `+0.46542` antes de entrenar.

En las curvas de 48 updates, los AUC fueron:

- Todo heredado: `0.87174`; mismo cuerpo con genoma cero: `0.82630`.
- Cuerpo nuevo con genoma: `0.86870`; todo nuevo: `0.69128`.
- Atención solamente: `0.86239`; residual: `0.79178`;
  cabeza: `0.83176`.
- Genoma intercambiado entre otra vida: `0.89653`.

Atención transporta la mayor parte de la memoria, pero H5 pasa: dentro del genoma seleccionado,
retirar residual y conservar solo atención redujo AUC en
`+0.00935` (CI95
`+0.00595` a
`+0.01322`). Residual o cabeza aislados son todavía menos
suficientes. A la vez, una arquitectura de atención entrenada desde cero obtuvo la mayor retención
canónica con cerca de la mitad de parámetros; esto distingue “cada componente aporta al modelo
completo” de “el modelo completo es la solución más eficiente”.

El genoma intercambiado no sufrió incompatibilidad y fue incluso mejor en promedio. Esto apoya
transferencia amplia entre historias, aunque no demuestra que un donante cualquiera sea superior:
el intercambio cíclico también cambia la calidad de la semilla donante.

La alternativa de atención sola replica la causalidad: cuerpo fijo más genoma produjo
`+0.054302, CI95 [+0.028902, +0.081950]` y trasplante a cuerpo nuevo
`+0.182596, CI95 [+0.168589, +0.197219]`. La ganancia de retención del genoma
completo frente a no-genoma fue `+0.00541` en historia local,
`+0.00134` en temporal y `+0.02525` en
relacional; el efecto fue positivo en las tres y especialmente grande en relacional.

## Interpretación y decisión

H1, H2 y H3 pasan: esta es la primera evidencia confirmatoria del proyecto de un objeto genético
separado que mejora aprendizaje, cambia inferencia causalmente y conserva utilidad al implantarse en
un organismo nuevo. El control de capacidad descarta que el resultado sea solamente “más parámetros”.
El estatus queda `P58_VALIDATED_NEURAL_GENOME`.

H4 no demuestra que la penalización diagonal de consolidación sea superior a la pérdida dual; sus
resultados son prácticamente equivalentes. Sí importa entrenar explícitamente el sustrato genético:
dual/consolidado produjo una brecha de trasplante de aproximadamente 0.465, frente a 0.380 con pérdida
conjunta solamente. H5 confirma sinergia interna en el genoma completo, pero la comparación de
arquitecturas recomienda mantener atención sola como alternativa parsimoniosa en la siguiente fase.

La palabra “genoma” es operacional: este módulo fue optimizado de forma supervisada y no constituye
una analogía biológica completa. Las tareas canónicas son sintéticas y comparten dimensionalidad de
entrada/salida; la siguiente validación deberá probar trasplantes entre familias más heterogéneas sin
reseleccionar hiperparámetros.
