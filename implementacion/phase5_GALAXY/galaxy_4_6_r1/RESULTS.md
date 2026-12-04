# GALAXY.4.6-R1 — Resultados y conclusión

**Hay una mejora prospectiva de selección y mecanismos de memoria causalmente
activos. No hay victoria general de la fábrica funcional ni superioridad
demostrada del ranking sobre regresión. GALAXY.5 no se abrió.**

Campaña completada el 23 de octubre de 2026. Criterios fijados antes de sus datos:
[protocolo A](PROTOCOL_A.md) y [protocolo B/C](PROTOCOL_B.md). Evidencia verificable:
[análisis principal](auditor_artifacts/analysis.json),
controles de implantación (`auditor_artifacts/implant_summary.json`, archivo histórico),
[validación](auditor_artifacts/final_validation.json).

## 1. La implantación sí permite aprender los mecanismos

Se compararon 16 bloques independientes: ocho de memoria de conjuntos y ocho de
estructura espacial. Mismo receptor, misma P, mismos datos y streams dentro de
cada bloque; INITIAL frente a PRETRAINED_A, PRE frente a POST, 512/4096 ejemplos,
256/1024 actualizaciones y controles NOOP/estático de igual número de parámetros.
Los 16 padres aprendieron A y calificaron. Los testigos humanos permanecieron
fuera del namespace del buscador.

Ambas familias pasaron la puerta interior de aprendibilidad. PRE quedó elegido
por la regla fijada, aunque POST obtuvo mejores medias. En la evaluación exterior
descriptiva, con A aprendida, 4096 ejemplos, 1024 pasos e inserción PRE:

| Control humano sellado | B exterior | Diferencia frente a NOOP | Diferencia frente a estático |
| --- | ---: | ---: | ---: |
| Memoria SET | 75,95% | +4,55 pp [3,82; 5,30] | +4,10 pp [3,05; 5,02] |
| Espacio GRID | 61,56% | +11,19 pp [9,69; 12,59] | +11,05 pp [9,59; 12,55] |

En el testigo de memoria, borrar el estado de Q reduce la precisión de la segunda
llamada **9,45 pp** [8,52; 10,45], N=8. No es sólo una declaración de estado.
La comparación espacial conserva el receptor y su lugar de inserción; no se
compara una red desde cero contra otra transferida como si fueran equivalentes.

Datos y horizonte importan: en memoria PRE/A, B exterior pasa de 70,26% con 512
ejemplos a 75,95% con 4096, a los mismos 1024 pasos. En GRID pasa de 55,93% a
61,56%. Con 4096 ejemplos pero sólo 256 pasos, las medias son 66,30% y 50,33%:
una prueba demasiado corta puede no revelar todavía la capacidad del mecanismo.
No implica que prolongar cualquier entrenamiento produzca mejora; con 512 ejemplos
hay controles que empeoran al prolongarlo. Las curvas completas quedan guardadas.

**Conclusión A:** la física de estado y la inserción neutral no impiden aprender
estos testigos. Esto localiza el problema, pero no entrega sus soluciones al
buscador ni demuestra que la búsqueda las encuentre.

## 2. El buscador encuentra memoria funcional, pero la fábrica no gana en general

Se generaron **16.384 programas únicos dentro de sus respectivos bloques**:
256 por bloque, 32 bloques de entrenamiento y 32 nuevos de evaluación. No son
necesariamente 16.384 hashes distintos globalmente. La gramática y física son las
heredadas: raíces aleatorias, mutaciones G1/M1 de profundidad 1/2/4/8 y límites
certificados. No se añadieron plantillas de CNN, GRU ni programas humanos.

UNIFORM, GENETIC y FUNCTIONAL eligen ocho propuestas del mismo banco; todas añaden
NOOP. FUNCTIONAL usa caminos input→estado→salida y perturbaciones sin etiquetas,
comprobados en tres inicializaciones. Mantiene también programas sin memoria.
Es un archivo funcional sobre un banco fijo, no una evolución MAP-Elites adaptativa.

El piloto interior de ocho bloques por familia encontró alternativas útiles en
ambas. En memoria, 7/8 bloques tuvieron algún candidato con ganancia B >=2 pp y
pérdida por reset Q >=2 pp. Se cumplió la regla para ampliar entrenamiento y
evaluar el selector. El oracle de este piloto se usó como puerta de ingeniería,
no se presentó como rendimiento desplegable.

En evaluación, la proporción de propuestas con estado funcional según el descriptor
fue 50% en FUNCTIONAL, 9,77% en GENETIC y 5,47% en UNIFORM. **Cobertura funcional
no equivale a utilidad:** los resultados con la misma selección BEST256 fueron:

| Contraste de fábrica, B exterior | Diferencia media | IC95% |
| --- | ---: | ---: |
| FUNCTIONAL − GENETIC | +1,04 pp | [0,27; 1,92] |
| FUNCTIONAL − UNIFORM | +0,34 pp | [−0,81; 1,46] |

La hipótesis principal de fábrica **no pasó**: exigía ambas ventajas, al menos
+0,5 pp cada una e inexistencia de daño medio por familia. Frente a uniforme,
FUNCTIONAL gana +2,08 pp en memoria pero pierde −1,39 pp en GRID. Frente a genética,
GRID es prácticamente un empate (−0,006 pp), no una victoria. No se cambió el gate
por ser esa diferencia pequeña.

## 3. La selección aprendida sí mejora al mejor ensayo corto

Dos objetivos con igual arquitectura y datos: regresión MSE del delta B y ranking
de pares dentro de cada contexto. 32 padres train, 769 candidatos/contextos únicos,
4174 pares informativos, tres semillas por objetivo. Cada predictor tiene 22.785
parámetros y 600 pasos; las semillas forman un ensemble, no aumentan N.
Los modelos se sellaron antes de crear los padres de evaluación. Todas las
decisiones eval se sellaron antes de los ajustes finales de 1024 pasos.

**Primario del selector: FUNCTIONAL/RANK − FUNCTIONAL/BEST256 = +1,72 pp,
IC95% [0,32; 3,33], N=32. Pasó el criterio prefijado.** La dirección es positiva
en las dos familias: +1,29 pp en SET y +2,16 pp en GRID. El ranking gana en 16/32
bloques; la ventaja media no significa que gane en todos.

| Método | B SET | B GRID | B media | A media | Parámetros medios |
| --- | ---: | ---: | ---: | ---: | ---: |
| Padre antes de B | 49,26% | 49,67% | 49,46% | 93,88% | 2.564 |
| NOOP: adaptar sin Q | 70,20% | 50,30% | 60,25% | 52,97% | 2.564 |
| GENETIC, mejor prueba | 70,06% | 50,29% | 60,17% | 53,13% | 3.872 |
| UNIFORM, mejor prueba | 70,07% | 51,67% | 60,87% | 52,92% | 3.620 |
| FUNCTIONAL, mejor prueba | 72,14% | 50,29% | 61,22% | 53,67% | 3.776 |
| FUNCTIONAL, regresión | 73,52% | 51,89% | 62,70% | 53,72% | 3.812 |
| FUNCTIONAL, ranking | 73,43% | 52,45% | 62,94% | 53,48% | 3.584 |
| Estático igualado a FUNCTIONAL/mejor prueba | 70,54% | 50,49% | 60,52% | 51,60% | 3.776 |
| Oracle retrospectivo FUNCTIONAL | 74,84% | 54,28% | 64,56% | 53,41% | 3.644 |

El ranking utiliza menos parámetros medios que BEST256, no se limita a elegir el
candidato más grande. Frente a NOOP gana +2,69 pp [1,31; 4,27], **con mayor coste
de búsqueda y metaentrenamiento**. El oracle es el máximo observado retrospectivamente
en test entre nueve opciones, no una política utilizable ni el techo del DSL.

**No se demostró que ranking sea mejor que regresión:** RANK−MSE = +0,24 pp,
IC [−0,60; 1,11]. Un contraste secundario calculado después del análisis principal
también encuentra ventaja de MSE sobre BEST256: +1,49 pp [0,33; 2,99]. La conclusión
defendible es que **el selector aprendido resulta útil en este nuevo protocolo**;
no que su mejora se deba específicamente a la pérdida de ranking.

El estático se igualó al elegido por BEST256, como estaba previsto, no al elegido
por RANK. Por tanto no se declara superioridad de RANK frente a un estático
exactamente igualado a sus propias elecciones. Tampoco hay aquí una victoria
frente a CNN/GRU fuertes y ajustadas con este mismo presupuesto.

![Contrastes de selección y memoria](auditor_artifacts/figures/outcomes.png)

## 4. El estado ya tiene un papel causal, pero no resuelve el olvido de A

En los 16 organismos SET elegidos por FUNCTIONAL/RANK:

- Borrar Q cambia los logits en **16/16**; reduce la precisión en **11/16**.
- Precisión de la segunda llamada: **66,08%**.
- Pérdida media al borrar Q: **7,12 pp**, IC descriptivo [3,34; 11,30].
- Pérdida media al permutar su estado entre episodios: **6,30 pp** [2,53; 10,43].
- Los seleccionados por GENETIC/BEST256 y UNIFORM/BEST256 tienen efecto Q nulo.
- MSE también obtiene memoria: reset medio 6,87 pp, con efectos positivos en 12/16.

La selección y el entrenamiento no recibieron los testigos humanos. Las trazas
de construcción de las propuestas se reconstruyeron y verificaron. Hay evidencia
de **descubrimiento y selección de programas que usan información entre llamadas**,
no sólo matrices con un nombre biológico. No todas las dependencias de estado son
beneficiosas: cinco de los 16 elegidos por ranking no mejoran bajo este criterio.

Esto **no es conservación de capacidades antiguas**. A baja de **93,88% antes de B
a 53,48%** con FUNCTIONAL/RANK. El objetivo actual optimiza B con plasticidad ALL;
no se entrenó un mecanismo que garantice retener A. La memoria episódica dentro
de B, la retención de A y la futura regeneración estructural son problemas distintos.

## 5. Coste, integridad y límites

- 320 ajustes de implantación, 16 padres diagnósticos; 1532 probes y 1562 finales
  de fábrica/selector, más 64 padres científicos. **2.339.840 actualizaciones de
  organismos** en total; 3600 actualizaciones adicionales de los seis selectores.
- Cada método de selección gasta 9×256+1024 = **3328 pasos lógicos de adaptación**
  por bloque. La campaña mide todos los finales como auditoría contrafactual;
  no deben confundirse con el coste de desplegar una sola elección. Igualar pasos
  no iguala MAC. El banco, sus descriptores y el metaentrenamiento tienen coste extra.
- Máximo observado del organismo: **5636 parámetros**. Son mecanismos pequeños;
  no se probó crecimiento continuo hasta millones de parámetros.
- 69,67 s para A y 499,06 s para B/C: **568,73 s de sesiones experimentales**,
  aproximadamente 9 min 29 s; implementación, tests y auditorías aparte.
- Mamba `ml-repro-pytorch`, 12 procesos CPU para organismos y RTX 5090 para los
  selectores. Sin reinstalaciones ni reinicio de vLLM.
- **119 pruebas aprobadas:** 21 técnicas previas a B, 97 regresiones incluidas
  dos CUDA, y una prueba adicional de reanudación exacta de los nuevos objetivos
  MSE/RANK sobre tensores sintéticos. Esta última no modificó protocolos ni datos.
- 100% de padres científicos calificados, cero fallos numéricos. Checkpoints
  atómicos cada 16 pasos; selectores cada 25. Fuentes A/B selladas: 213/229 archivos.
- 1536 acciones seleccionadas reconstruidas; 384 hashes de datasets nuevos sin
  solapamiento train/eval, con el diagnóstico humano o con los paneles registrados
  de 4.6. No se afirma una comparación exhaustiva de cada ejemplo histórico.
- **88.014 archivos históricos** verificados intactos: 51.768 de 4.5 y 36.246 de
  4.6. Auditoría humana aislada del buscador y decisiones anteriores a finales.

Los intervalos son pareados por bloque, estratificados por familia para B/C.
Los contrastes secundarios y los intervalos suplementarios son exploratorios;
no corrigen todas las iteraciones de investigación previas ni incluyen la
incertidumbre de volver a entrenar el meta-selector en otra cohorte completa.
Los bloques eval son semillas, padres y datos nuevos de **las mismas dos familias**,
no familias semánticas nunca vistas. No prueban generalización a texto natural,
visión real, RL ambiental, seis familias o aprendizaje continuo completo.

## Qué permite concluir y qué seguiría

Se resolvió una duda importante: los mecanismos pueden implantarse, la búsqueda
puede producir memoria útil y un selector aprendido puede superar al ensayo corto
en una evaluación nueva. Es un avance concreto respecto del cuello de botella
anterior, no una validación de toda la arquitectura futura.

Quedan dos frentes claros. **El espacial sigue débil**: 52,45% con ranking y oracle
54,28%, mientras el control humano de otra cohorte diagnóstica demuestra que el
receptor admite mecanismos más capaces. Y **A se olvida**: no debe confundirse esa
limitación con ausencia de memoria episódica ni darse por solucionada.

La siguiente revisión que recomendaría planificar es acotada: preservar esta
línea base positiva, mejorar cobertura espacial con descriptores sensibles a
posición/transporte y comparar ensayos de varios horizontes a igual presupuesto.
Replicar después la selección aprendida y separar mediante ablaciones banco,
datos, horizonte y descriptor. No asumir que un RL mayor arregla por sí solo
la fábrica; no volver a ajustar con estos bloques eval. La expansión a otras
familias y el control continuo de crecimiento/poda siguen pendientes.
