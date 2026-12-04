# GALAXY.5.2 R2 Resultados de los dos diccionarios

La prueba está terminada. La combinación de biblioteca aprendida y recuperación dispersa mejora a la base en **11,97 puntos porcentuales**, con IC98,33 de **[2,37; 21,76] pp**, pero eso no demuestra que sus dos componentes sean necesarios. El diccionario disperso aislado quedó por debajo de la recuperación directa. La biblioteca ofrece la señal más favorable, aunque su ventaja específica sobre bloques barajados no supera el contraste principal corregido.

El criterio completo de adopción del sistema combinado permanece **no cumplido**. Hay memoria causal, pero la robustez espacial no alcanza el umbral fijado; tampoco aparece una ventaja clara de la combinación en las arenas originales. No se cierra GALAXY.5 ni se inicia Phase 6.

## Qué se construyó y evaluó

Se implementaron ambos componentes sin incorporar bloques humanos al buscador:

- Dos diccionarios funcionales de 64 átomos, uno por layout. Aprendidos sobre 32 descriptores de comportamiento y coste; los códigos tienen cuatro coeficientes activos. Esos coeficientes representan sondas, no cuatro ramas activas del fenotipo.
- Una biblioteca versionada de 48 bloques, 24 SET y 24 GRID, extraídos de fragmentos recurrentes de programas TRAIN. Se heredan estructuras y se inicializan pesos nuevos. La biblioteca tiene un nivel de composición, no una jerarquía generativa neuronal completa.
- Once políticas que cruzan fábrica RAW, biblioteca y bloques barajados con recuperación base, similitud directa y códigos dispersos, además de dos controles ridge.

Hubo 24 contextos TRAIN, ocho CAL y 32 EVAL nuevos. Los modelos se congelaron antes de EVAL. La auditoría confirmó 6.918 programas físicos distintos en los bancos EVAL, ninguno visto en los bancos TRAIN/CAL. Reutilizar fragmentos sí está permitido y es el tratamiento. Se verificaron 4.245 expansiones de macros y 352 decisiones finales.

Cada política evaluó seis candidatos y NOOP por contexto; todos sus candidatos planificados completaron. Se compartió el entrenamiento de programas coincidentes entre políticas sin permitir que una eligiera fuera de su propio menú. El informe imputa el presupuesto completo a cada política. Los 1.510 candidatos únicos EVAL se suman a entrenamiento previo, calibración, continuaciones y controles: **2.438 ajustes de modelos** en total.

## Resultados de consulta

La métrica principal es la media de exactitud externa en las demoras entrenadas 1 y 2. Demora 4 nunca se entrenó. Estas cifras no son una comparación directa con 5.2: cambian la mezcla de demoras, las semillas, la cantidad de datos y el menú.

| Política | SET demoras 1 y 2 | GRID demoras 1 y 2 | SET demora 4 | GRID demora 4 |
|---|---:|---:|---:|---:|
| RAW BASE | 85,94% | 61,88% | 74,21% | 57,09% |
| RAW DIRECT | 100,00% | 59,38% | 98,55% | 53,97% |
| RAW SPARSE | 98,42% | 53,13% | 94,31% | 50,84% |
| LIBRARY BASE | 99,48% | 75,58% | 95,84% | 70,02% |
| LIBRARY DIRECT | 100,00% | 62,49% | 95,41% | 61,05% |
| LIBRARY SPARSE | 99,99% | 71,76% | 88,46% | 68,93% |
| SHUFFLED BASE | 100,00% | 59,38% | 97,65% | 59,28% |
| SHUFFLED DIRECT | 99,99% | 59,35% | 97,52% | 57,97% |
| SHUFFLED SPARSE | 100,00% | 62,37% | 94,70% | 59,58% |
| RAW RIDGE | 100,00% | 53,13% | 97,59% | 50,84% |
| LIBRARY RIDGE | 100,00% | 68,73% | 98,38% | 68,63% |

BASE selecciona una mezcla de piezas con transmisión de estado y exploración uniforme; DIRECT usa vecinos en los descriptores; SPARSE usa vecinos en los códigos aprendidos. Todas las políticas eligen finalmente por resultados internos después de entrenar su menú. NOOP permanece exactamente en 50% en las consultas gemelas.

![Resultados y contrastes](auditor_artifacts/overview.png)

## Qué demuestra cada contraste

Los siguientes son los tres contrastes principales fijados antes de entrenar. Los intervalos de 98,33% incorporan la corrección por tres comparaciones; SET y GRID tienen el mismo peso. El criterio exige límite inferior positivo y mejora media de al menos 2 pp.

| Hipótesis | Diferencia media | IC98,33 en pp | Resultado principal |
|---|---:|---:|---|
| Diccionario frente a similitud, fábrica RAW | −3,91 pp | [−9,38; −0,01] | No mejora |
| Biblioteca frente a bloques barajados, recuperación BASE | +7,84 pp | [−1,57; +16,71] | Inconcluso |
| Biblioteca más diccionario frente a RAW BASE | +11,97 pp | [+2,37; +21,76] | Positivo |

El resultado combinado es real dentro de este protocolo, pero no prueba sinergia: **la biblioteca con recuperación BASE obtuvo mayor media GRID que la combinación**. El contraste secundario combinado menos biblioteca BASE es −1,65 pp, IC95 [−8,99; 5,62], sin ventaja demostrada. Tampoco convierte el resultado negativo del diccionario aislado en positivo.

Como análisis secundario, la biblioteca BASE supera a RAW BASE en +13,54 pp SET, IC95 [6,25; 21,35], y +13,69 pp GRID, IC95 [0,58; 27,17]. En GRID, el orden aprendido supera al barajado en +16,20 pp, IC95 [0,58; 31,22]. Son señales favorables, pero estos intervalos por familia no sustituyen el contraste principal corregido. En SET hay saturación: también los bloques barajados resuelven la tarea.

El diccionario reconstruye bien las sondas TRAIN —MSE normalizada 0,00496 SET y 0,00636 GRID— y utiliza sus 64 átomos, pero eso no basta para recuperar mejores candidatos. La selección final casi agota el techo de sus menús: el arrepentimiento externo medio es menor a 0,17 pp en todas las políticas. La principal oportunidad está antes, en qué piezas entran al menú y qué utilidad se aprende a predecir, no en añadir más entrenamiento al último ranking.

Los recuperadores se entrenaron y calibraron únicamente con programas RAW. Los recombinados pertenecen a una distribución diferente; esta falta de experiencia es una explicación plausible de parte de la debilidad sobre la biblioteca, no una causa aislada experimentalmente ni una explicación suficiente del negativo en RAW.

## Memoria y conservación

En la combinación, borrar estado reduce SET de 99,99% a 50% y GRID de 71,76% a 50%. El intercambio entre gemelos, la permutación y el sham respetaron sus invariantes. Hay uso causal de memoria, no un atajo en la consulta final.

El límite inferior del IC95 de la caída por reset en GRID es **9,38 pp**, por debajo de los **10 pp** exigidos para adoptar el sistema combinado. Ésta es la condición que deja su gate completo en falso, aunque la caída media sea 21,76 pp. No se cambia el umbral después de observarlo. Además, sólo siete de dieciséis contextos GRID combinados superan 80%; LIBRARY BASE consigue ocho.

A se conserva sin cambios medibles: 93,30% SET y 93,61% GRID. Después de C, la combinación mantiene B exactamente en SET; en GRID cambia −0,03 pp, IC95 [−0,08; 0]. C alcanza aproximadamente 86,57% y 87,88%. La conservación procede del aislamiento de pesos y las guardas de poda; no se atribuye al diccionario ni a homeostasis emergente.

La demora 4 sigue siendo una limitación. En SET la combinación llega a 88,46%, mientras la biblioteca BASE alcanza 95,84% y DIRECT sin biblioteca 98,55%. GRID llega a 68,93% combinado y 70,02% con biblioteca BASE. El GRU humano usado únicamente por el auditor obtiene 100% SET y 99,77% GRID en las demoras entrenadas; en demora 4, 100% y 94,32%. Comprueba aprendibilidad, no una comparación con MAC idénticos. No demostramos superioridad sobre una arquitectura convencional.

## Transferencia a las arenas originales

Las estructuras seleccionadas se reinicializaron y entrenaron en las arenas originales, sin transferir sus pesos B. La combinación obtiene 63,55% SET y 56,36% GRID frente a NOOP 63,17% y 56,25%. Sus diferencias son +0,38 pp SET, IC95 [−0,54; 1,76], y +0,11 pp GRID, IC95 [−0,44; 0,56]: **no hay ventaja clara**.

La biblioteca BASE alcanza 64,21% SET y 57,79% GRID. Sus ganancias frente a NOOP tampoco tienen intervalos estrictamente positivos en ambas familias. En cambio, RAW SPARSE conserva una ganancia secundaria SET de +5,91 pp frente a NOOP. Por tanto, las piezas favorecidas por la biblioteca parecen más especializadas en el objetivo controlado; no hay evidencia suficiente de que sean mecanismos generales mejores.

## Cobertura, coste e integridad

Los bancos contienen 4.096 programas por fábrica. La transmisión inicial de estado aparece en 288 RAW, 1.239 LIBRARY y 1.185 SHUFFLED. La biblioteca mejora claramente esta cobertura descriptiva, pero también lo hace el control barajado: enriquecer operaciones de estado explica parte de la ventaja y no basta para demostrar que el orden aprendido sea óptimo.

En SET, el organismo elegido por la combinación tiene en promedio 2.038 parámetros, frente a 2.997,88 de RAW BASE; en GRID, 2.398 frente a 2.228,75. El máximo observado entre todos los candidatos es 5.062 parámetros. Las políticas comparten límites y actualizaciones, no parámetros o MAC idénticos. No se proclama superioridad a cómputo perfectamente igualado.

Se realizaron 4.517.888 actualizaciones y 354.877.440 presentaciones de llamadas, incluidas repeticiones; no son ejemplos únicos. La suma de tiempos de ajuste fue 12.173,26 segundos de trabajadores, **no tiempo de pared**. La producción de experiencias TRAIN/CAL está incluida y desglosada en [diagnostics.json](auditor_artifacts/diagnostics.json); ajustar las representaciones y extraer la biblioteca añadió 7,12 segundos, fuera de aquella suma. La generación comparte cachés entre fábricas, por lo que sus tiempos no permiten comparar velocidad aislada sin otro benchmark.

Pasaron 85 pruebas técnicas, cuatro de ellas CUDA. La CPU fue más rápida para este tamaño y se usaron doce procesos como máximo. Ningún ajuste científico terminó por no finitud; una propuesta SHUFFLED fue rechazada correctamente por una sonda no finita. El aprendizaje del diccionario registró diez advertencias de convergencia de subproblemas en SET y nueve en GRID; sus salidas fueron finitas, pero no se afirma optimización exacta ni óptimo global. Estos avisos se conservaron.

Se verificaron 2.575 punteros de checkpoint y 2.438 generaciones anteriores, los sellos de aprendizaje y decisiones, las fuentes congeladas y 326.758 archivos históricos sin cambios. La revisión visual corrigió el orden de etiquetas de un gráfico antes de la entrega; no cambió datos ni criterios. El primer intento de regresión necesitó corregir el PYTHONPATH del lanzador del test histórico de multiprocessing; no se modificó código histórico.

## Conclusión y siguiente decisión

**Aprender y reutilizar una biblioteca de programas merece continuar. El diccionario disperso actual no merece convertirse en el recuperador por defecto.** La comparación conjunta mejora a la base, pero la biblioteca sola es un control más fuerte de lo que esperábamos y la transferencia sigue siendo débil.

Esta evidencia es condicional a un entrenamiento del diccionario y la biblioteca por familia, dos familias sintéticas, una rama y una interfaz fija. No demuestra aprendizaje continuo autónomo del atlas, diversidad de CNN/LSTM/atención, transferencia a texto o RL, ni invariancia entre múltiples semillas de metaaprendizaje. La [siguiente revisión propuesta](NEXT_STEPS.md) aborda utilidad contextual, atribución causal de fragmentos y transferencia, sin ejecutar otra tanda sobre esta evaluación ya abierta.

Fuentes de resultados: [resumen principal](auditor_artifacts/summary.json), [diagnóstico y costes](auditor_artifacts/diagnostics.json), [comparaciones secundarias y verificaciones adicionales](auditor_artifacts/supplement.json), [contratos y procedencia](auditor_artifacts/contracts.json), [integridad](auditor_artifacts/integrity.json), [pruebas](technical_artifacts/verification_final.json).
