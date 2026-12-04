# GALAXY.4.6-R2 — Resultados y decisión

**R2 mejora de forma demostrable el descubrimiento espacial en la tarea principal. No replica una ventaja general de RANK sobre el ensayo corto, ni valida la estrategia de descarte temprano. La memoria episódica útil vuelve a aparecer; la conservación de A continúa sin resolver. GALAXY.5 no se abrió.**

Finalizada el 23 de octubre de 2026. El [plan](PLAN.md) y el [protocolo](PROTOCOL.md) se congelaron antes de generar los nuevos contextos. Se preservan íntegramente R1 y las campañas anteriores. La [auditoría principal](auditor_artifacts/analysis.json), la [validación](auditor_artifacts/final_validation.json) y el [diagnóstico exploratorio](auditor_artifacts/posthoc_diagnostics.json) permiten verificar las cifras.

## 1. Qué se ejecutó y qué pasó

120 contextos independientes: 64 de réplica, ocho de piloto espacial y 48 de evaluación espacial. Todos los padres aprendieron A y pasaron la cualificación ≥85%; no hubo remuestreo de semillas. Las familias son sintéticas y controladas, no benchmarks reales de visión o texto.

| Pregunta prerregistrada | Resultado | Decisión |
| --- | --- | --- |
| ¿RANK congelado supera BEST256 en la réplica? | 0,30 pp [-0,63; 1,19]; GRID tiene media negativa | No pasa |
| ¿SPATIAL supera uniforme y la ablación CONTEXT en GRID_MULTISCALE? | 6,73 pp [3,43; 10,24] y 5,25 pp [1,74; 8,79]; precisión 58,52% | Pasa todos sus criterios |
| ¿El horizonte escalonado elegido en piloto mejora SHORT? | -1,43 pp [-3,16; 0,14] | No pasa |

Los intervalos son bootstrap emparejado de 10.000 réplicas. La unidad es el contexto, no cada candidato o ejemplo. En la réplica se estratifica y pondera igual por familia. Son IC95% por contraste, no intervalos simultáneos; no se declara una victoria global por escoger el resultado favorable.

## 2. El avance principal: una fábrica que identifica mejores propuestas espaciales

Sobre el mismo banco de 512 programas, cada fábrica ofrece ocho candidatos más NOOP. El selector SHORT evalúa todos durante 256 updates y elige usando sólo validación interior. El entrenamiento final, independiente de las probes, usa 1.024 updates desde el mismo padre.

SPATIAL observa perturbaciones de posiciones, inversión de ejes, no linealidad y gradientes bajo tres inicializaciones, sin etiquetas ni canales objetivo. No recibe una CNN ni un motivo humano de solución. Seis propuestas proceden de celdas con sensibilidad espacial estable y dos conservan diversidad general; todos los bancos tenían suficientes elegibles.

Resultados exteriores en **32 contextos GRID_MULTISCALE**:

| Método | Precisión B | Parámetros del organismo, media |
| --- | ---: | ---: |
| NOOP | 49,81% | 2564,00 |
| Uniforme + SHORT | 51,79% | 3428,00 |
| Archivo R1 + SHORT | 52,49% | 3464,00 |
| Sin cuota de memoria + SHORT | 53,27% | 3704,00 |
| Archivo espacial + SHORT | 58,52% | 3764,00 |
| Archivo espacial + HALVING | 57,10% | 3548,00 |
| Archivo espacial + MSE antiguo | 55,29% | 3680,00 |
| Archivo espacial + RANK antiguo | 50,87% | 3404,00 |
| Testigo DSL humano | 61,84% | 3332,00 |
| MLP ordenada | 94,36% | 3098,00 |
| CNN pequeña | 93,93% | 646,00 |

La ganancia de SPATIAL sobre uniforme es **+6,73 pp**, con IC [3,43; 10,24]; sobre CONTEXT, **+5,25 pp**, IC [1,74; 8,79]. Gana en 23/32 y 21/32 contextos respectivamente. Esto supera los umbrales fijados de +1 y +0,5 pp y el mínimo absoluto de 55%.

La comparación iguala el banco y los updates, no exactamente el tamaño elegido: SPATIAL usa 3.764 parámetros medios, frente a 3.428 de uniforme y 3.704 de CONTEXT. Por tanto acredita la utilidad de esta política de fábrica bajo el presupuesto establecido, no una ventaja aislada del descriptor a idénticos parámetros/MAC. El control estático exactamente igualado pertenece a la réplica de RANK, no a esta comparación espacial.

Retirar solamente la cuota de memoria no basta: CONTEXT−FUNCTIONAL = 0,78 pp [-0,74; 2,42]. La mejora no se explica únicamente por reservar menos plazas para estado.

En las 384 propuestas de cada fábrica, la fracción que cumple el descriptor espacial es 21,35% en uniforme, 43,49% en FUNCTIONAL, 59,38% en CONTEXT y 86,72% en SPATIAL. Esta es una medida de cobertura funcional; su utilidad se acredita por separado con los resultados anteriores.

**Límite importante:** el testigo humano alcanza 61,84%, y la MLP/CNN rondan el 94%. La tarea puede aprenderse mucho mejor. Las arquitecturas externas tienen otro receptor y otra organización: son referencias de capacidad, no implantes causalmente igualados. Los testigos, sus pesos y sus resultados nunca fueron accesibles al buscador. No hemos descubierto una CNN ni alcanzado su rendimiento.

El oracle finito retrospectivo de SPATIAL llega a 60,92%. Incluso el mejor de los nueve candidatos medidos queda lejos de esas referencias: mejorar sólo el ranking de este pequeño conjunto no cerraría la brecha. Ese oracle es optimista y no representa el techo del DSL completo.

## 3. Réplica del selector: utilidad de las piezas, no superioridad general del ranking

Se conservaron exactamente los seis modelos de R1 y sus normalizaciones: tres RANK y tres MSE. **Cero actualizaciones nuevas del selector.** Nuevos padres, datos y bancos; mismo protocolo original de 256 candidatos, archivo FUNCTIONAL, probes 256 y finales 1.024.

| Método | B memoria SET | B espacial GRID | B media | Parámetros medios |
| --- | ---: | ---: | ---: | ---: |
| NOOP | 71,23% | 50,02% | 60,62% | 2564,00 |
| Mejor probe de 256 | 72,83% | 52,29% | 62,56% | 3734,00 |
| MSE congelado | 74,42% | 51,21% | 62,81% | 3602,00 |
| RANK congelado | 74,57% | 51,16% | 62,86% | 3404,00 |
| Estático igualado a RANK | 71,24% | 49,85% | 60,55% | 3404,00 |
| Oracle retrospectivo | 75,97% | 55,42% | 65,70% | 3626,00 |

RANK−BEST256 = **0,30 pp [-0,63; 1,19]**, N=64. El incremento medio es pequeño, su intervalo incluye cero y la dirección no es positiva en ambas familias. Por ello **la ventaja general de R1 no se considera replicada**; su resultado original permanece registrado, no se borra.

La descomposición por familia tiene +1,73 pp en memoria y −1,13 pp en espacio. Los intervalos familiares calculados después del análisis principal son:

- Memoria: 1,73 pp [0,73; 2,87], N=32.
- Espacio: -1,13 pp [-2,63; 0,26], N=32.

Son un diagnóstico secundario, no un reemplazo del criterio global fallido. MSE tampoco demuestra superar BEST256 en el agregado (0,25 pp [-0,65; 1,14]), y RANK−MSE es 0,05 pp [-0,59; 0,67].

Hay, sin embargo, evidencia positiva sobre las composiciones seleccionadas:

- RANK−NOOP: 2,24 pp [1,45; 3,17].
- RANK−estático exactamente igualado a sus parámetros: 2,32 pp [1,50; 3,26].

El segundo contraste cierra el hueco de R1, cuyo estático se igualaba a BEST256. Se iguala capacidad en número de parámetros, no MAC, arquitectura ni toda la búsqueda. No demuestra superioridad sobre cualquier red estática: los controles CNN/MLP evidencian precisamente lo contrario en la tarea espacial principal.

En el banco SPATIAL nuevo, aplicar el RANK antiguo da 50,87%, frente a 58,52% de SHORT; la diferencia es -7,65 pp [-10,80; -4,64]. MSE antiguo llega a 55,29%, también por debajo. **No conviene conectar automáticamente un selector viejo a una fábrica mejorada.** Un cambio de distribución de propuestas es una explicación plausible, no una causa aislada experimentalmente aquí.

## 4. Prolongar algunas pruebas no mejoró la selección final

SHORT gasta 9×256 = 2.304 updates. HALVING y EXPLORE gastan 9×128 + 3×384 = 2.304. Los prefijos comparten pesos, optimizador, minibatches y RNG; las promociones se sellan antes de medir 256 o 512 pasos.

El piloto eligió HALVING: +0,56 pp interiores y cuatro de ocho bloques positivos. En evaluación independiente, HALVING obtiene **57,10%**, frente a **58,52%** de SHORT: −1,43 pp [−3,16; 0,14]. EXPLORE tampoco rescata la propuesta: −1,69 pp [−3,57; −0,01], contraste secundario.

El diagnóstico retrospectivo encuentra que el corte a 128 excluyó la elección de SHORT en **16/32** contextos y al mejor candidato exterior finito en **15/32**. Es compatible con descartar mecanismos prometedores demasiado pronto; no prueba que una política nueva concreta vaya a arreglarlo. No se adopta HALVING ni se elige EXPLORE retroactivamente por otro resultado.

## 5. Memoria y conservación son dos preguntas distintas

En los programas elegidos por RANK en SET:

- Precisión de segunda llamada: 67,64%.
- Reset del estado Q: pérdida de **6,40 pp [4,38; 8,50]**.
- Permutación entre episodios: pérdida de **6,49 pp [3,94; 9,18]**.
- Efecto no nulo en logits en 31/32 bloques; pérdida de precisión por reset en 24/32.

Esto vuelve a mostrar **uso causal útil del estado episódico**, no sólo una variable de estado declarada. El estático igualado y NOOP tienen efecto Q cero.

Pero la precisión A media de la réplica pasa de **93,71% a 53,71%**. Todos los pesos pueden adaptarse a B y no hay replay ni protección A en este protocolo. La inserción inicial se verificó neutral; la pérdida aparece durante la adaptación posterior. No se culpa a las primitivas por no cumplir un objetivo que aquí no se optimiza, pero tampoco se presenta el organismo como aprendizaje continuo resuelto.

## 6. Transferencia: todavía no hay una fábrica espacial universal

Se evaluaron ocho bloques GRID_LOCAL y ocho GRID_DISTANT, sin ajuste posterior. Son otras familias procedurales, no una prueba de generalización a datos reales.

| Método | GRID_LOCAL | GRID_DISTANT |
| --- | ---: | ---: |
| SPATIAL/SHORT | 49,85% | 50,79% |
| CONTEXT/HALVING | 55,82% | 50,61% |
| MLP ordenada | 49,98% | 50,77% |
| CNN pequeña | 49,44% | 50,13% |

SPATIAL/SHORT no muestra utilidad clara en estas variantes. La señal de CONTEXT/HALVING en LOCAL es secundaria, con sólo ocho bloques y múltiples comparaciones; no se convierte en una nueva política validada.

Hay una distinción conceptual útil: **sensibilidad a posiciones no equivale a cualquier razonamiento espacial**. En la definición de GRID_LOCAL, la suma de productos entre vecinos se conserva al invertir los ejes. Exigir respuesta a esa inversión no es un criterio universal de utilidad para tal tarea. Esta observación procede de revisar la definición después de evaluar; no se incorporó a la generación ni se usó para reajustarla.

Otra limitación descriptiva: el orden lexicográfico de las celdas de SPATIAL concentra 158/256 propuestas de la tarea principal en el eje vertical dominante. Conviene estudiar archivos balanceados por ejes e invariancias con datos nuevos, pero no se atribuye causalmente la brecha a este único factor.

## 7. Integridad, recursos y reanudación

- **133 pruebas automáticas aprobadas:** 130 conjuntas CPU, dos CUDA y una integración adicional del banco espacial aislado. También se ejecutó una comprobación completa del montaje corregido.
- 120 padres, 4.098 ajustes científicos de brazos y 144 controles externos; **3.021.824 actualizaciones** totales incluyendo controles.
- 45.056 programas sumados dentro de sus bancos; **39.321 hashes físicos distintos globalmente**.
- Máximo del organismo: **5.636 parámetros**. Esto no incluye los predictores: cada ensemble usa 3×22.785 = 68.355 parámetros; ambos objetivos almacenados suman 136.710.
- 13,22 minutos de sesiones científicas y 1,20 minutos de auditoría exterior/controles. No incluye implementación, pruebas técnicas ni revisión de archivos. La suma de tiempos de ajustes es distinta del tiempo de pared por el paralelismo.
- 12 procesos CPU de un hilo. Calibración: 200 pasos en CPU 0,125 s frente a CUDA 0,222 s. vLLM sigue detenido; no se saturó la VRAM.
- Cero fallos numéricos. Una [interrupción de montaje](RUNTIME_DEVIATION.md) se corrigió de forma aditiva, sin cambiar el sello original ni perder entrenamiento. Queda registrada y cargada al tiempo.
- 268 archivos del sello científico y 12 archivos de modelos verificados; suplemento de montaje de cinco archivos. 2.304 propuestas seleccionadas reconstruidas desde su traza.
- 720 hashes de paneles nuevos, sin solapamiento entre piloto/réplica/evaluación ni con los padres de R1 comprobados.
- **120.042 archivos históricos verificados sin cambios**, correspondientes a 4.5, 4.6 y 4.6-R1.

El coste lógico por política es 2.304 updates de búsqueda + 1.024 finales = 3.328; el coste físico de investigación incluye contrafactuales compartidos, controles y generación. Igualar updates no iguala todos los MAC, inferencias, descriptores o segundos. El informe de validación registra los costes Q de cada elección; el análisis principal registra costes medios por fábrica.

Para reanudar se utiliza `bash resume.sh`; al estar completa, no reinicia entrenamiento. Checkpoints atómicos cada 16 updates por brazo. El lanzador corregido verifica el sello original y su suplemento antes de continuar.

## 8. Qué conservar y qué haría después

**Conservar:** la física y neutralidad, los programas de memoria causal, la fábrica espacial como mejora demostrada para GRID_MULTISCALE, los controles fuertes y el atlas ampliado con éxitos y fallos.

**No adoptar como mejora general:** RANK congelado, HALVING ni una sola definición de descriptor espacial para todas las tareas. Tampoco una política híbrida elegida ahora a partir del test: necesitaría validación nueva.

El siguiente trabajo debería ser acotado y centrarse en **el ajuste entre fábrica y selector**: aprender con la distribución de propuestas enriquecida, distinguir capacidades e invariancias necesarias por contexto, medir incertidumbre y permitir recurrir al ensayo corto cuando el predictor no sea fiable. Para espacio también hace falta ampliar la cobertura de mecanismos, no sólo reordenar estos nueve candidatos. La comparación debe usar nuevos contextos, programas separados por linaje y un presupuesto explícito, manteniendo SHORT y los controles como referencias.

No aumentaría parámetros o tiempo indiscriminadamente: una CNN de 646 parámetros ya muestra que el cuello de botella de la tarea principal no se resuelve simplemente haciendo todo más grande. Las revisiones de selección y expresividad deben atribuir sus mejoras por separado. La conservación A sigue correspondiendo al control del organismo, y su integración continua se deja para GALAXY.5.

**Conclusión:** esta revisión no es una victoria total ni un resultado inútil. Aporta una mejora espacial considerable y evidencia repetida de memoria funcional, y al mismo tiempo delimita con mayor precisión dónde el selector aprendido y la transferencia aún fallan.

![Resumen de resultados](auditor_artifacts/summary.png)

La figura muestra medias y contrastes; los ejes de precisión comienzan en 40%. Las tablas contienen los valores exactos redondeados. En los paneles espaciales se representa GRID_MULTISCALE, N=32.
