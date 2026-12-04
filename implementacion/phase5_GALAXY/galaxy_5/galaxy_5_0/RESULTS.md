# GALAXY.5.0 — Resultado del piloto

## Conclusión

**El piloto cumple su criterio científico principal:** combinar desarrollo estructural con replay acotado mejora la conservación respecto al mismo procedimiento sin protección, manteniendo la adquisición dentro del margen preregistrado. También hay evidencia secundaria favorable frente a los controles de capacidad fija incluidos. No significa que GALAXY.5 esté resuelta ni que exista ya un controlador ADN/RL autónomo.

La lectura más útil es que ahora tenemos un organismo persistente comprobable, no sólo inserciones aisladas. Aprende tareas sucesivas, conserva estructura, puede añadir y retirar ramas, y permite medir por separado adquisición, olvido, memoria episódica y reaprendizaje. La conservación debe regularse explícitamente: las primitivas no la garantizan por sí mismas.

Fuentes: [protocolo previo](PROTOCOL.md), [análisis preregistrado](auditor_artifacts/summary.json), [desglose descriptivo](auditor_artifacts/exploratory.json). Los resultados externos no se utilizaron para elegir programas, podas, semillas o criterios de éxito.

## Qué se completó

- 32/32 contextos calificados: 16 SET y 16 GRID, con dos órdenes equilibrados de tareas. Ninguna semilla se reemplazó.
- 160 recorridos completos: cinco políticas por contexto. Cada organismo pasa por A→B→C, inferencia frozen y reaprendizaje A→B→C. Los pesos no se reinician entre tareas.
- 64 bancos de 512 candidatos: 32.768 entradas, correspondientes a 28.934 programas físicos distintos. Construcción tipada y descriptores heredados, sin generador neuronal nuevo.
- 1.564.672 actualizaciones de optimización, incluyendo anclas, búsqueda, commits, recuperación y controles desde cero. 70.434.816 ejemplos procesados, contando ambas llamadas de los episodios.
- Tanda científica: 421,1 segundos, aproximadamente 7 minutos, con 12 procesos CPU. Este tiempo no incluye implementación, pruebas técnicas ni auditoría. El benchmark previo favoreció CPU para estos organismos pequeños.
- 143 pruebas CPU aprobadas y las dos pruebas CUDA excluidas de ese proceso aprobadas por separado: 145 pruebas distintas. Integraciones técnicas adicionales completas en SET/GRID, aislamiento de workers y auditoría independiente.
- Sin abortos numéricos; inferencia inmutable comprobada en los 160 recorridos. Los 214.427 archivos históricos de GALAXY.4.5–4.6-R3 mantuvieron sus hashes.

## Contraste principal: conservación sin perder demasiada adquisición

Retención significa aquí la precisión media de **A y B después de aprender C**. La unidad estadística es el contexto; bootstrap pareado con 10.000 réplicas y estratos de familia/orden.

| Contraste DYNAMIC_REPLAY − DYNAMIC_FREE | Diferencia | IC95% | Criterio previo |
|---|---:|---:|---|
| Retención de A/B | +6,55 pp | [5,33; 7,86] | ≥5 pp y límite inferior >0: cumple |
| Adquisición media A/B/C | −0,56 pp | [−1,13; 0,00] | Límite inferior ≥−2 pp: cumple |

El olvido medio de A/B baja de **12,59 a 5,98 pp**. En A específicamente, la precisión inicial media era 93,16%: termina en 74,49% sin protección y 84,91% con replay. Por tanto, el olvido se reduce, pero no desaparece.

El margen permite una pequeña pérdida de adquisición; no estamos afirmando que ambas políticas aprendan exactamente igual. La comparación estima el efecto de la política completa de replay, incluyendo sustituir ocho de las 32 unidades actuales por experiencia pasada y las decisiones de crecimiento que resultan de ello.

## Comparación completa

Las cifras son porcentajes; adquisición es el nivel al terminar de aprender cada tarea y precisión final es la media de A/B/C después de C.

| Política | Adquisición | Retención A/B | Precisión final A/B/C | Parámetros finales medios |
|---|---:|---:|---:|---:|
| Dinámico sin protección | 79,35 | 69,37 | 70,96 | 4.589 |
| Dinámico + replay | 78,80 | 75,92 | 74,81 | 4.769 |
| Dinámico aislado | 78,33 | 81,69 | 78,33 | 5.082 |
| Fijo grande + replay | 75,15 | 74,46 | 71,41 | 9.103 |
| Sin crecimiento + replay | 77,02 | 71,99 | 70,95 | 2.953 |

Contrastes secundarios, no corregidos por comparaciones múltiples:

- Dinámico + replay frente a fijo grande: **+3,40 pp** de precisión final, IC95% [2,75; 4,06].
- Frente a sin crecimiento: **+3,87 pp**, IC95% [3,30; 4,46].
- Frente a dinámico sin protección: **+3,85 pp**, IC95% [2,83; 4,90].

Los controles fijos reciben el presupuesto que el dinámico gasta buscando: 3.328 actualizaciones útiles por tarea nueva frente a 2.304 de búsqueda y 1.024 de commit. No es igualdad exacta de FLOPs, parámetros o tiempo. El resultado favorece a las políticas dinámicas en este conjunto, no demuestra superioridad universal frente a CNN, LSTM, transformers o métodos de continual learning dedicados.

El aislamiento es el mejor en precisión final de esta tanda y conserva exactamente las precisiones de A/B observadas al adquirirlas. Eso se debe a congelar los componentes previos y mantener rutas/cabezas por tarea; **no es retención aprendida por el genoma**. Es una referencia muy útil para diseñar el siguiente controlador de plasticidad.



## Crecimiento, poda y recursos

Con replay hubo **53 adiciones y 6 podas aceptadas**, sobre 64 oportunidades de desarrollo. Sin protección: 49 adiciones/5 podas; aislamiento: 56/4. Son eventos reales del piloto, no podas forzadas para cumplir un contador. Las ramas retiradas quedan archivadas con pesos y gates para recuperación; la reactivación exacta se verificó técnicamente, no se afirma haber aprendido una política de reactivación.

El organismo dinámico con replay llegó a **7.567 parámetros en commits**; la búsqueda ensayó hasta 8.335. El aislado comprometió hasta 8.335 y el control fijo usa 9.103. El límite físico era 9.200. Son redes pequeñas: esta prueba no valida crecimiento a millones de parámetros.

El replay almacena como máximo 128 unidades por tarea; una unidad episódica conserva juntas sus dos llamadas. Al final, el buffer reconstruible de tres tareas equivale a 790.528 bytes de datos materializados, sin incluir datasets ni artefactos de auditoría. No contiene ejemplos inner/outer.

Los gates son por tarea, no un router que infiera cada tarea ni seleccione dinámicamente por entrada. Las ramas cerradas aún se calculan para gradientes/estado privado: no se reclama ahorro de ejecución condicional. El costo de forward del dinámico con replay es en promedio 33.984 MAC por ejemplo frente a 68.064 del fijo grande; se excluyen operaciones no-MAC, backward y búsqueda. Es descriptivo, no una comparación total de cómputo igualado.

## Memoria: diferencias importantes entre familias

Para DYNAMIC_REPLAY, después de toda la secuencia:

| Mecanismo | Accuracy conjunta | Accuracy de segunda llamada | Caída al resetear estado | Caída al permutar estado |
|---|---:|---:|---:|---:|
| SET_EPISODIC | 72,24% | 67,31% | 6,45 pp | 7,48 pp |
| GRID_EPISODIC | 66,60% | 57,50% | 0,27 pp | 0,38 pp |

Son medias descriptivas sobre 16 contextos por mecanismo. Hay una dependencia causal apreciable del estado en SET; en GRID la dependencia media es pequeña y **no basta para declarar resuelta la memoria episódica espacial**. Accuracy conjunta puede ocultar una segunda llamada débil.

SET_COMPOSITION termina en 84,34%, mientras GRID_MULTISCALE queda en **55,89%**. La capacidad espacial sigue siendo una limitación concreta. Además, recordar un episodio dentro de B sigue siendo una pregunta distinta de conservar A entre entrenamientos.

## Tercer recorrido: recuperar y comprobar qué queda después

El reaprendizaje usa datos nuevos, anatomía final fija y ninguna protección por replay o congelación en las cinco políticas. Es una prueba de recuperación común, no continuación de la política protectora del primer recorrido.

Para el dinámico con replay:

- Recupera su umbral personal en **93/96 casos tarea-contexto**, frente a **77/96** desde cero con la misma anatomía.
- Entre los casos que alcanzan el umbral, la mediana es 128 actualizaciones frente a 256 desde cero. Son grupos de éxitos diferentes y hay censura: **no debe presentarse como una aceleración universal de 2×**.
- Con un umbral común de 80%, alcanza 53/96 frente a 49/96. Algunos ya estaban sobre el umbral en el paso cero; otros mecanismos siguen teniendo techos bajos.
- Al terminar todo el tercer recorrido: A 89,07%, B 69,09%, C 74,13%; media 77,43%. No se confunde recuperar A al principio con conservarla después de volver a entrenar B/C.

Los 96 casos no son 96 semillas independientes: provienen de 32 contextos. Estos recuentos y medianas son secundarios/descriptivos; los fallos permanecen censurados y no se convierten artificialmente en éxitos a 512 pasos.

## Qué permite y qué no permite concluir

**Sí:** pasar de la inserción aislada al laboratorio de desarrollo continuo es viable; existe evidencia positiva de protección explícita y de utilidad del crecimiento frente a estos controles. La poda y el reaprendizaje ya se pueden estudiar sin reiniciar el organismo ni perder trazabilidad.

**Todavía no:** cerrar GALAXY.5, demostrar un ADN/RL autónomo, concluir generalización a texto/visión natural/RL, resolver inputs/outputs heterogéneos, inferir tareas desconocidas o demostrar crecimiento indefinido eficiente.

R3 permanece como evidencia válida de selección de una inserción. Su predictor no se utilizó fuera de soporte: este piloto multi-head/multi-branch emplea SHORT como fallback declarado. Por tanto, **no atribuir la mejora observada a una mejora del selector aprendido R3**. El siguiente paso es recalibrar compatibilidad/ADN para trayectorias y decisiones de plasticidad, con datos y evaluación nuevos, manteniendo estos resultados cerrados.

La guía de documentación se aplicó separando protocolo previo, resultados preregistrados y análisis descriptivos añadidos; no se ajustó el protocolo para lograr un resultado favorable. [Siguiente paso propuesto](NEXT_STEPS.md).
