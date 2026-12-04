# GALAXY.4.6-R3 — El selector aprende a aprovechar mejor la fábrica

**La revisión pasa su hipótesis principal:** la política fijada en calibración mejora **+1,87 puntos porcentuales** frente al ensayo corto, con **IC95% [1,06; 2,78]**, sobre 94 contextos nuevos. La dirección es positiva en memoria y espacio. No resuelve la conservación de A ni demuestra que una red más compleja sea necesaria.

Campaña completada el 23-10-2026. [Plan](PLAN.md), [protocolo preregistrado](PROTOCOL.md), sello previo (`artifacts/freeze.json`, archivo histórico), [análisis exterior](auditor_artifacts/analysis.json) y [validación de integridad](auditor_artifacts/validation.json). R2 y las campañas anteriores se conservan; GALAXY.5 no se ejecutó.

## 1. Qué cambió

La fábrica conserva el constructor, las primitivas y los descriptores de R2. Los cambios se concentran en aprender con su distribución nueva y en predecir **cuánto puede mejorar una propuesta después de la prueba corta**.

Se entrenaron MSE y RANK con la misma arquitectura anterior, para separar el efecto de nuevos datos. También se añadieron dos predictores de ganancia posterior:

- **RESIDUAL:** usa las señales anteriores, seis descriptores espaciales y cinco medidas relativas del menú. Predice la diferencia entre la precisión a 1.024 y a 256 pasos. Es una MLP con una cabeza por layout; no una ResNet añadida al organismo.
- **RIDGE:** regresión regularizada sobre señales funcionales, contexto y pruebas cortas; no usa la secuencia genética completa. Es una referencia de baja complejidad.

Se probaron reglas fijas de abstención y mezcla. La calibración escogió RESIDUAL para SET y BLEND_RESIDUAL para GRID. Esta última equivale a `precisión_256 + 0,5 × ganancia_predicha`. No hubo reajustes después de abrir la evaluación.

Esto sigue siendo selección supervisada de propuestas de la fábrica, **no un generador neuronal nuevo, RL completo ni crecimiento fenotípico continuo**.

## 2. Evaluación nueva y separación

128 contextos de entrenamiento, 64 de calibración y 96 previstos para evaluación; mitades SET_EPISODIC y GRID_MULTISCALE. Todos los de entrenamiento y calibración cualificaron en A. En evaluación cualificaron **47/48 por familia**, cobertura 97,92%. Los otros dos lograron 50,49% y 57,13% en A_inner y se excluyeron por el criterio previo ≥85%, sin sustituirlos. La evidencia se refiere a padres cualificados, no a todos los posibles arranques.

Los candidatos Q se separaron por grupos de **grafos físicos tipados**, incluyendo layout, operaciones y conexiones, pero ignorando atributos numéricos. Así no se repiten hashes exactos ni esos grupos entre train/calibration/evaluation. NOOP es la excepción explícita. No significa que sean inéditas todas las primitivas, subestructuras o fuentes ancestrales, ni que los modelos históricos jamás hayan visto motivos parecidos.

Este filtro estructural cambia la distribución respecto de R2. No atribuimos una diferencia entre medias de R2 y R3 exclusivamente al selector: las comparaciones válidas aquí usan **los mismos padres, candidatos y presupuestos dentro de R3**.

Cada método dispone de ocho propuestas más NOOP, nueve probes de 256 pasos y un final independiente de 1.024: **3.328 updates lógicos por decisión**. Se entrenan además los finales contrafactuales para investigar, sin mostrarlos al selector. El panel externo queda reservado al auditor.

## 3. Resultado principal

Precisión B exterior, con 47 contextos por familia:

| Selector | Memoria SET | Espacio GRID | Media |
| --- | ---: | ---: | ---: |
| NOOP | 71,20% | 50,56% | 60,88% |
| RANK antiguo congelado | 75,70% | 51,39% | 63,54% |
| MSE antiguo congelado | 75,24% | 55,13% | 65,19% |
| SHORT: mejor ensayo corto | 74,19% | 60,29% | 67,24% |
| RANK reentrenado | 75,78% | 57,73% | 66,76% |
| MSE reentrenado | 73,82% | 60,11% | 66,97% |
| RIDGE residual | 75,86% | 62,03% | 68,95% |
| RESIDUAL neuronal | 75,97% | 62,23% | 69,10% |
| **ADAPTIVE, fijado en calibración** | **75,97%** | **62,25%** | **69,11%** |
| Oráculo retrospectivo de nueve candidatos | 77,10% | 63,19% | 70,15% |

ADAPTIVE−SHORT:

- **Media: +1,87 pp [1,06; 2,78].** Pasa el mínimo +0,5 pp, límite inferior positivo, ambas medias familiares no negativas y cobertura ≥90%.
- SET: **+1,78 pp [0,80; 2,88]**.
- GRID: **+1,96 pp [0,70; 3,46]**.

Los intervalos son bootstrap emparejado, 10.000 remuestras por contexto, estratificado con igual peso familiar para el contraste principal. Son intervalos individuales, no simultáneos. La primaria fue única; los contrastes restantes son descriptivos. No estiman toda la incertidumbre de volver a entrenar la metapolítica con otro conjunto completo.

La política cambia 45 de las 94 elecciones de SHORT: gana en **31**, pierde en **14** y conserva la elección en **49**. Dos pérdidas superan 2 pp, ambas en SET; la peor es −3,81 pp. Por tanto mejora en promedio, **no garantiza que cada intervención ayude**.

## 4. Qué explica la mejora y qué todavía no podemos atribuir

**Reentrenar ayuda a corregir el desajuste antiguo, pero no basta para superar SHORT.** RANK nuevo mejora +3,21 pp [1,64; 4,94] frente al antiguo; MSE nuevo mejora +1,78 pp [0,12; 3,39]. Sin embargo, frente a SHORT quedan en −0,48 pp [−1,67; 0,69] y −0,28 pp [−1,70; 1,08].

El predictor residual sí mejora SHORT: **+1,86 pp [1,01; 2,79]**. RIDGE también: **+1,70 pp [0,92; 2,59]**. Esto favorece aprovechar la medición corta como referencia y aprender su ganancia posterior, en vez de sustituirla por completo.

La intervención residual combina representación, objetivo, cabezas y pérdida; esta revisión **no aísla cuánto aporta cada cambio**. No atribuimos causalmente todo el avance sólo a los descriptores espaciales.

Los contrastes adicionales calculados después del análisis principal están separados en [secondary_posthoc.json](auditor_artifacts/secondary_posthoc.json):

- ADAPTIVE−RANK antiguo: **+5,57 pp [4,17; 7,07]**. En GRID son +10,86 pp; en SET apenas +0,27 pp. El principal desajuste antiguo era espacial.
- ADAPTIVE−MSE antiguo: +3,92 pp [2,74; 5,19].
- RESIDUAL−RIDGE: **+0,16 pp [−0,15; 0,54]**. No prueba superioridad neuronal sobre la alternativa sencilla.
- ADAPTIVE−RESIDUAL sin mezcla: **+0,01 pp [−0,23; 0,24]**. Tampoco prueba que la mezcla por familia sea necesaria.

Las variantes SAFE mejoran SHORT, pero no fueron las escogidas en calibración. Su desacuerdo entre tres modelos no es una garantía estadística de seguridad. No se cambia de política retrospectivamente por estas comparaciones.

El [diagnóstico de ordenación](auditor_artifacts/score_diagnostics.json) encuentra que RANK antiguo tiene correlación de Spearman media de 0,021 en GRID, frente a 0,214 del reentrenado y 0,265 de la mezcla residual. Son diagnósticos descriptivos, no criterios para reajustar esta campaña; optimizar todo el ranking tampoco equivale a elegir mejor el primer candidato.

## 5. Controles, memoria y conservación

ADAPTIVE supera NOOP en **+8,23 pp [6,76; 9,78]** y su estático exactamente igualado en parámetros en **+8,05 pp [6,54; 9,63]**. Se ejecutaron 93 estáticos; el caso donde elige NOOP reutiliza el mismo NOOP como referencia. Se igualan parámetros y updates de adaptación, **no todos los MAC, arquitectura ni coste completo de búsqueda**. No demuestra superioridad sobre cualquier modelo estático.

El organismo seleccionado usa **3.838,55 parámetros medios**, ligeramente menos que SHORT (3.875,32), y un máximo observado de **5.636**. El parche Q llega como máximo a 3.072. La mejora de selección no vino acompañada de aumentar el presupuesto de capacidad.

En SET, los programas de ADAPTIVE tienen 70,69% de precisión en la segunda llamada. Intervenir sobre el estado Q produce:

- Reset: pérdida **9,38 pp [7,03; 11,78]**, positiva en 42/47 contextos.
- Permutación entre episodios: pérdida **10,36 pp [7,62; 13,12]**, positiva en 39/47.
- Efecto no nulo en logits en 44/47 contextos.

Hay uso causal útil de memoria episódica. **Pero recordar dentro de B no conserva A:** la precisión A pasa de **93,75% a 52,90%**. SHORT termina en 53,01%; la diferencia A entre ADAPTIVE y SHORT es −0,11 pp [−0,47; 0,22]. Ambos olvidan mucho. ALL permite adaptar todos los pesos, sin replay ni protección A en el objetivo. No se presenta esto como continual learning resuelto.

## 6. El límite empieza a estar más claramente en las propuestas

La política recupera aproximadamente **64,3% del margen observado** entre SHORT y el oráculo finito de los nueve candidatos. Le queda una distancia media de **1,04 pp** a ese oráculo. Es una referencia optimista retrospectiva, no el techo del DSL ni una política desplegable.

En GRID, el mejor candidato del menú sólo llega a 63,19% de media. Por ello, cambiar exclusivamente el orden de estos nueve candidatos no puede elevar mucho más esta campaña. Para dar otro salto espacial harán falta mejores propuestas, cobertura de mecanismos o receptores; no basta con insistir en un ranking más complejo.

Las tareas son sintéticas y controladas. No se evaluaron aquí nuevos datos reales, texto, RL, familias no entrenadas, muchos ciclos de crecimiento/poda ni mecanismos de retención. Las referencias CNN/MLP fuertes de R2 siguen siendo antecedentes útiles, pero no se volvieron a medir en estos contextos ni se importaron al buscador.

## 7. Implementación, recursos y trazabilidad

- **132 pruebas distintas aprobadas:** 117 heredadas, 12 nuevas y tres CUDA. Se comprobó reanudación exacta CPU y CUDA, aislamiento y construcción completa del banco dentro del sandbox.
- 294 archivos en el sello científico previo. Modelos y regla de calibración tienen sellos independientes, anteriores a la evaluación.
- 288 padres intentados, 286 cualificados en el conjunto de etapas; **146.432 entradas de programas** en 286 bancos. No equivalen a 146.432 programas globalmente únicos; el recuento deduplicado y los grupos aparecen en la validación.
- **5.241 ajustes de brazos**, incluidos 93 estáticos; **3.463.680 updates de organismos** contando padres, probes y finales. Cero fallos numéricos; no hubo reparación ni cambio de protocolo durante la campaña.
- Doce metamodelos: nueve MLP y tres ridge. Cada MSE/RANK tiene 22.785 parámetros; cada residual, 23.522; cada ridge, 188. La política seleccionada usa un ensemble residual de **70.566 parámetros** además del organismo; el conjunto experimental guarda variantes adicionales. No se omite ese coste.
- **22,53 minutos de campaña científica**, 29,03 segundos de medición exterior; no incluyen implementación, pruebas técnicas, gráficos ni auditoría completa de archivos. Los tiempos sumados de cada ajuste no son tiempo de pared, por el paralelismo.
- Organismos en 12 procesos CPU de un hilo; metamodelos en la 5090 según benchmark técnico. Entorno mamba existente. vLLM sigue detenido; no se tocaron otros servicios.
- Checkpoints atómicos cada 16 pasos de organismo y 25 de predictor; las dos últimas generaciones se conservan. `bash run.sh run` reanuda o detecta la campaña completa sin repetir entrenamiento.

La [validación](auditor_artifacts/validation.json) pasó: **122.581 hashes físicos únicos**, 115.539 grupos estructurales y ningún cruce entre conjuntos; 2.574 acciones de menú reconstruidas; 1.728 hashes distintos del contenido de paneles; cronología de decisiones y parámetros estáticos verificados. También comprobó **164.604 archivos históricos sin cambios** de 4.5, 4.6, 4.6-R1 y 4.6-R2. El manifiesto de entrega sella además informe y análisis descriptivos.

## Conclusión y siguiente decisión

**La hipótesis de trabajo era útil: una fábrica mejor necesitaba un selector ajustado a sus piezas. R3 aporta una mejora real y prospectiva sobre el ensayo corto, no sólo sobre un selector antiguo debilitado.**

Conservaría el predictor de ganancia posterior y SHORT como referencia/fallback. Mantendría RIDGE como alternativa económica, sin declarar que la MLP lo supera. No prolongaría indefinidamente la búsqueda de un ranking más complejo en este menú: el margen restante es pequeño.

La siguiente mejora debería separar dos responsabilidades: ampliar la calidad/diversidad espacial de las propuestas y, en la integración del organismo, aprender protección de capacidades y decisiones repetidas. La conservación A no se declara aprobada ni se abre GALAXY.5 automáticamente. Esta revisión queda cerrada con un resultado positivo acotado y con sus límites explícitos.

![Resultados de R3](auditor_artifacts/summary.png)
