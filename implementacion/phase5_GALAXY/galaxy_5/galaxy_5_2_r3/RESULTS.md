# GALAXY.5.2-R3 · Resultados del 29 de noviembre de 2026

**El selector contextual eligió mejor que la selección sencilla de la misma biblioteca.** En 48 organismos externos elevó la exactitud final de memoria de 69,86 % a 75,92 %. La diferencia pareada fue **+6,06 puntos porcentuales**, con IC del 95 % de **+1,90 a +10,62**. Las tres bibliotecas aprendidas por separado dieron ventajas de +7,29, +7,75 y +3,13 pp. Se cumplió el criterio fijado antes de evaluar, incluida la protección de A y el margen de transferencia. La ventaja se concentra en SET. [Protocolo](PROTOCOL.md) · [Resumen sellado](artifacts/v2/summary.json)

## Desempeño al entrenar la pieza

La tabla muestra la exactitud de B tras 1.024 actualizaciones en el receptor. Cada grupo contiene 24 contextos externos. SET usa una señal distribuida o localizada en un conjunto de elementos. GRID codifica la respuesta en la disposición relativa de una cuadrícula. Se promedian las demoras de uno y dos pasos con igual peso.

| Selección | SET | GRID | Conjunto |
|---|---:|---:|---:|
| Padres sin inserción de macro (RAW) | 65,84 % | 53,12 % | 59,48 % |
| Biblioteca, selección sencilla | 85,54 % | 54,18 % | 69,86 % |
| Biblioteca, similitud directa | 92,68 % | 56,11 % | 74,39 % |
| Biblioteca, selector contextual | **94,68 %** | **57,15 %** | **75,92 %** |
| GRU convencional de control | 100,00 % | 96,85 % | 98,43 % |

La ventaja contextual sobre selección sencilla fue +9,14 pp en SET (IC 95 % descriptivo de +3,97 a +15,31) y +2,97 pp en GRID (−3,28 a +9,38). En 12 receptores ganó el contextual, en cuatro ganó la selección sencilla y en 32 empataron en exactitud. Ambas políticas eligieron piezas distintas en 19 receptores. El GRU recibió el mismo número de actualizaciones y usa una arquitectura e interfaz propias. [Auditoría por receptor](technical/audit.json) · [Contrastes secundarios](technical/paired_results.json)

![Exactitud en ambas familias e intervalos para la diferencia pareada](technical/comparacion.png)

El recuperador por similitud directa quedó a 1,52 pp del contextual (IC 95 % descriptivo de −0,04 a +4,06 para contextual menos directo). Es un control importante para próximas pruebas. En la lectura barata de SET, los códigos dispersos aprendidos alcanzaron 84,70 %, los supervisados 84,62 % y el diccionario aleatorio 84,27 %. En GRID alcanzaron 51,42 %, 52,51 % y 53,29 %. La hipótesis de que aprender los átomos explica por sí solo la ventaja sigue abierta. Esas tres variantes se evaluaron mediante lectura ajustada con el cuerpo congelado, sin un ajuste fenotípico largo específico. El retorno por incertidumbre a la política sencilla se activó cero veces en EVAL. [Resultados por política](artifacts/v2/summary.json)

## Qué aportan las instrucciones aprendidas

En cada uno de los 576 tríos externos se ejecutó el mismo organismo con el mismo padre. Se ajustó una lectura sobre los rasgos producidos por cada intervención, con pesos de la rama congelados y la misma apertura de gate. Los resultados promedian primero las doce comparaciones de cada receptor. Los intervalos de estas preguntas secundarias son nominales.

| Cambio en la pieza | Diferencia media | IC 95 % | SET | GRID |
|---|---:|---:|---:|---:|
| Insertar el bloque aprendido frente a conservar el padre | +3,33 pp | +2,52 a +4,19 | +6,30 | +0,36 |
| Orden aprendido frente a las mismas instrucciones barajadas | +0,94 pp | +0,47 a +1,47 | +1,87 | +0,01 |
| Insertar el bloque barajado frente a conservar el padre | +2,39 pp | +1,79 a +3,02 | +4,43 | +0,35 |

La composición ya aporta señal al barajar sus instrucciones. El orden aprendido añade una ventaja más pequeña y localizada en SET. Los 576 tríos igualaron los parámetros y MAC que estima el compilador. En 83 casos el compilador produjo el mismo hash físico para las dos grafías de inserción. Esos empates permanecen en el denominador. El coste de operaciones elementales, memoria y tiempo real puede variar aun con esos MAC iguales. El orden se probó en todas las piezas mediante lectura ajustada. Los entrenamientos largos se reservaron a las piezas elegidas y al control sin rama. [Estimaciones de intervención](artifacts/v2/summary.json)

## Memoria, conservación y transferencia

Al borrar el estado entre pasos, el contextual cayó de 94,68 % a **50,00 %** en SET y de 57,15 % a **50,00 %** en GRID. Permutar el estado entre episodios redujo la exactitud en 44,46 y 7,21 pp, respectivamente. Al intercambiar el estado de los gemelos, las predicciones se intercambiaron exactamente. Al simular la intervención conservando el estado, las predicciones quedaron intactas. En la demora de cuatro pasos, ausente del entrenamiento, el contextual alcanzó 92,07 % en SET y 54,79 % en GRID. El GRU alcanzó 100,00 % y 79,41 %. Controles de memoria (`artifacts/v2/audit`, archivo histórico) · Control convencional (`artifacts/v2/gru`, archivo histórico)

La exactitud del ancla A se conservó en 92,90 % SET y 93,32 % GRID tras B y C. La exactitud de B también se mantuvo tras C. El experimento protegió explícitamente los pesos y las rutas anteriores. En las arenas episódicas originales se volvió a entrenar la estructura desde el ancla A, con la rama reinicializada. El contextual obtuvo 66,76 % en SET y 58,33 % en GRID. Frente a la biblioteca sencilla, la diferencia conjunta fue 0,00 pp (IC 95 % de −0,93 a +1,02). Se cumplió el margen de −2 pp fijado para transferencia. La evidencia de ventaja adicional al cambiar de tarea sigue pendiente. [Resumen sellado](artifacts/v2/summary.json)

## Alcance, integridad y cómputo

En el primer intento una partición histórica de SET produjo cero bloques elegibles. Antes de entrenar el selector o abrir la evaluación, se añadieron ocho contextos nuevos de descubrimiento a cada combinación de réplica y familia. Se preservaron el primer intento, el requisito de tres programas fuente por bloque, el presupuesto de elección y el criterio principal. Las tres réplicas terminaron con 24 bloques por familia, de los cuales entre 20 y 22 eran elegibles para esta inserción emparejada. Las bibliotecas tienen fuentes disjuntas entre réplicas y pueden redescubrir el mismo bloque. [Enmienda](PROTOCOL.md) · Bibliotecas (`artifacts/v2/libraries`, archivo histórico)

Hubo 48 contextos nuevos de descubrimiento, 48 de entrenamiento del selector, 24 de calibración y 48 de evaluación. Los programas físicos de la evaluación fueron nuevos respecto de las etapas anteriores y los programas fuente. Se probaron receptores y estímulos nuevos dentro de dos familias conocidas, con una sola rama y metadatos de tarea disponibles. Los intervalos remuestrean receptores dentro de seis estratos fijos. Tres réplicas permiten comprobar la dirección del efecto, aunque ofrecen poca precisión sobre la variabilidad de otras bibliotecas futuras. R2 usó otras tareas y distribuciones de candidatos. Sus cifras históricas no miden cambio longitudinal en el mismo test.

Cada política dispuso de dos nominaciones, una oportunidad de exploración compartida y la posibilidad de abstenerse. El ejecutor calculó lecturas de todo el banco para poder auditar las intervenciones y la cobertura. La elección de cada política quedó limitada a su menú. Los ajustes reutilizados cuando dos políticas escogían la misma pieza se contaron una vez. Se completaron **561 ajustes y 357.120 actualizaciones**, incluidos descubrimiento, anclas, control GRU y transferencia. El cómputo histórico reutilizado de R2 es adicional. Se registró y descartó una propuesta no finita durante la construcción de los bancos externos, antes de admitirla al experimento.

La RTX 5090 ejecutó las lecturas de descubrimiento, selección y evaluación. En el ensayo técnico, los mejores tiempos tras calentamiento fueron 63 ms en CUDA y 136 ms en CPU. Los ajustes pequeños usaron hasta doce procesos CPU. En programas activos de entrenamiento de ambas familias coincidieron exactamente los aciertos de GPU y CPU. Pasaron 15 pruebas de contrato. La auditoría recalculó el efecto primario desde los archivos de cada receptor, verificó los 3.626 archivos del manifiesto de R3 y los 10.431 del manifiesto heredado de R2. [Benchmark](artifacts/v2/benchmark.json) · [Paridad](technical/live_parity.json) · [Auditoría](technical/audit.json) · [Costes por etapa](technical/paired_results.json)

## Decisión

Adoptar el contextual como candidato de referencia para la siguiente prueba, junto con la biblioteca sencilla y la similitud directa como controles. Conviene concentrar el siguiente presupuesto en el mecanismo espacial. Incluso eligiendo retrospectivamente el mejor de los doce bloques ordenados por receptor, la lectura barata en GRID llegó sólo a 55,35 % en promedio. El GRU muestra que la señal espacial es recuperable. El mejor bloque del ensayo barato tampoco acota lo que puede conseguir el ajuste largo. Una prueba nueva debería distinguir dónde se pierde la información, al escribir la posición, al mantenerla durante el retraso o al leerla antes de agregar los tokens. Ese diagnóstico puede orientar cambios en la fábrica o la interfaz de lectura antes de invertir en otro selector. [Desglose por regla y cobertura](technical/audit.json)
