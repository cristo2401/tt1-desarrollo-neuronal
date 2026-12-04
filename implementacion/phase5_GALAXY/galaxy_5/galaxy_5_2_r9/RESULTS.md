# GALAXY.5.2-R9 · Reconocer una capacidad antes de crecer

**El controlador aprendió a reconocer ramas útiles. Para decidir qué rama usar, la comprobación directa con 16 ejemplos ofreció el mejor equilibrio entre transferencia y conservación.** En la prueba principal, el selector de prototipos llegó a **88,33 %** antes de entrenar, el verificador directo a **87,55 %** y R8 a **81,26 %** con las mismas alternativas. Al final del recorrido conservaron **85,29 %, 87,38 % y 87,28 %**, respectivamente. En la réplica, el directo también superó al prototipo en transferencia. Recomiendo conservar el directo como referencia operativa y los prototipos como hipótesis experimental. [Resultados primarios](artifacts/summary.json) · [Réplica](analysis/replication/summary.json)

## Qué cambió desde R8

R8 había encontrado una acción capaz de llegar al 90 % en 191 de 192 encuentros de transferencia bajo presión. El controlador desaprovechó 62 oportunidades y construyó en 59 de ellas. En R9 las decisiones de crecer, reusar y reactivar compiten en el mismo encuentro. Se comparan todas las fuentes funcionales disponibles y una construcción o reinicialización neutra, hasta cuatro ensayos, con los mismos 16 ejemplos etiquetados. La identidad de la regla queda reservada al generador y al evaluador. [Diagnóstico de R8](../galaxy_5_2_r8/RESULTS.md) · [Protocolo de R9](PROTOCOL.md)

Se usaron los lectores congelados de GRID y SET. Cada tarea aplica una regla a tres señales binarias que esos lectores recuperan. En cada secuencia hay seis contextos, doce encuentros y dos ocasiones en que reaparece una regla con otro lector e identificador. Se probaron dos órdenes y presupuestos de una o dos ramas residentes más una archivada. Todos los métodos tuvieron el mismo soporte, doce actualizaciones por encuentro y hasta 48 ejemplos en memoria de repetición. Los ocho progenitores de entrenamiento, los cuatro de calibración y los 24 de evaluación son grupos distintos. Los 24 evaluados ya habían intervenido en R8. Aquí son nuevas las escenas, las asignaciones y los recorridos. El soporte principal se muestrea al azar sobre las ocho combinaciones. En R8 cada combinación aparecía exactamente dos veces. [Generación de escenarios](arena_r9.py) · [Selección cerrada antes de evaluar](artifacts/choice.json)

## Qué aprendió el ADN

Cada rama se resume por cómo responde a sondas sin etiquetas, calculadas con sus pesos actuales. Tres vistas funcionales forman su prototipo. Los 16 ejemplos de la tarea forman otra representación que incluye qué combinaciones se observaron y sus respuestas. Un codificador común de 1.992 parámetros aprende a comparar ambos lados. Se promedian tres semillas de cada objetivo y se ajusta el mismo tipo de selector de acciones. Así puede compararse el efecto de cambiar la función de pérdida. [Implementación de métricas](metric_r9.py) · [Valoración de acciones](controller.py)

| Objetivo | Qué se le enseña al codificador |
|---|---|
| Prototipos | Acercar la consulta al centro de las vistas de la regla apropiada. |
| Margen | Separar la regla correcta de la alternativa incorrecta más parecida por una distancia mínima. |
| Contraste supervisado | Acercar varias vistas de la misma función y separar las de funciones diferentes. |
| Conjunto | Optimizar las tres señales con los mismos episodios y presupuesto. |

Se entrenaron doce codificadores en la RTX 5090 con 32 funciones orientadas, 12.288 muestras de soporte y 2.304 conjuntos de vistas de ramas auxiliares. Los selectores dispusieron de 9.379 acciones contrafactuales en 3.072 decisiones de entrenamiento. Uno de los objetivos docentes asigna 40 % a la precisión al llegar, 20 % a la adquisición posterior y 40 % a la conservación, descontando ocupación y operación. Una ablación usa 60 % de adquisición posterior y 40 % de conservación. La calibración eligió **prototipos** entre las métricas y **verificación directa** entre los controles. El directo reutiliza la mejor rama entrenada si acierta los 16 casos y, en otro caso, sigue la valoración de R8. [Ajuste de los selectores](artifacts/models/training.json) · [Calibración](artifacts/choice.json) · [Entorno](artifacts/environment.json)

## Transferencia, conservación y adquisición

La transferencia mide la precisión al llegar a un contexto nuevo que comparte una regla previa, después de ver el soporte y antes de actualizar los pesos del organismo. Durante la elección, las alternativas disponen de un ensayo temporal en copias, con ocho ejemplos de ajuste y ocho de comprobación, además de su puntuación inicial en los 16. La retención mide la precisión final media en los cinco contextos distintos del último. La adquisición mide la precisión al terminar el primer entrenamiento de cada contexto. Los promedios e intervalos se calculan por linaje. Los contrastes usan 20.000 remuestreos pareados de los 24 linajes. [Ensayos en copias](../galaxy_5_2_r8/policy_r8.py) · [Definición de medidas](rollout_r9.py) · [Cálculo de contrastes](stats_r9.py)

| Controlador en el organismo dinámico | Transferencia | Retención | Adquisición |
|---|---:|---:|---:|
| R8, cuatro candidatos originales | 73,92 % | 82,74 % | 99,71 % |
| R8, mismo menú que R9 | 81,26 % | 87,28 % | 99,84 % |
| Verificación directa | 87,55 % | **87,38 %** | 99,84 % |
| Prototipos | 88,33 % | 85,29 % | 99,52 % |
| Margen | 88,27 % | 85,19 % | 99,52 % |
| Contraste supervisado | 87,36 % | 84,75 % | 99,48 % |
| Tres pérdidas juntas | 87,42 % | 85,32 % | 99,43 % |
| Distancia funcional fija | 85,42 % | 84,32 % | 99,35 % |
| Recompensa de llegada, sin métrica | 86,78 % | 84,31 % | 99,39 % |
| Recompensa posterior, sin métrica | 88,41 % | 85,70 % | 99,80 % |

**La mejora del prototipo frente a R8 con el mismo menú fue de +7,08 pp en transferencia** (IC 95 % de +3,88 a +10,34). En retención la diferencia fue de −1,98 pp (−3,88 a −0,32) y en adquisición de −0,32 pp (−0,49 a −0,17). Se había exigido que el límite inferior de retención fuera al menos −2 pp. Por tanto, el prototipo incumplió el criterio operativo. Frente al directo, su diferencia fue de **+0,78 pp** en transferencia (−1,68 a +3,06) y **−2,09 pp** en retención (−3,88 a −0,55). Tampoco alcanzó el criterio de beneficio incremental. Las diferencias pequeñas entre las cuatro pérdidas son resultados secundarios. [Criterios fijados](PROTOCOL.md) · [Contrastes y decisión](artifacts/summary.json)

El directo ganó **+6,29 pp** a R8 con el mismo menú en transferencia (+4,40 a +8,32) y conservó **+0,10 pp** (−0,16 a +0,41). Cambiar el menú del propio R8 ya elevó la transferencia en +7,34 pp (+4,48 a +10,20). Esto cuantifica el efecto de usar el menú a lo largo de todo el recorrido. La ablación tampoco respalda atribuir el avance a la recompensa inmediata por sí sola. Con el resto del ajuste igualado, esa recompensa dio −1,63 pp en transferencia (−4,24 a +0,71) y −1,39 pp en retención (−2,51 a −0,27) frente al objetivo posterior. [Todos los brazos y presupuestos](artifacts/summary.json)

Con el mismo método de prototipos en los dos tipos de organismo, la dinámica aventajó al banco fijo en +1,69 pp de transferencia (+0,32 a +3,56) y +0,62 pp de retención (+0,05 a +1,25). Frente al método fijo elegido en calibración, las diferencias fueron +2,72 pp (+0,51 a +5,12) y +0,59 pp (−0,07 a +1,24). Estos contrastes secundarios pertenecen a los presupuestos estrechos ensayados. [Control por capacidad](artifacts/summary.json)

![Transferencia al llegar y retención final, con intervalos del 95 % por linaje, en la prueba principal y la réplica](analysis/reconocimiento.png)

## Qué ocurrió al elegir ramas

Un asesor retrospectivo seleccionó la mejor rama ya disponible en un panel de 256 casos y comprobó su precisión con otros 512. En cada política hubo 192 encuentros de transferencia. Las acciones anteriores de cada controlador cambian qué ramas siguen disponibles y, por tanto, cuántas oportunidades puede auditar el asesor. Los 191 casos históricos de R8 pertenecen a otro soporte y otras secuencias. [Auditoría de decisiones en R9](artifacts/summary.json)

| Controlador | Oportunidades con una rama al 90 % | Elecciones por debajo del 90 % en esas oportunidades | Veces que construyó al desaprovecharlas |
|---|---:|---:|---:|
| R8, cuatro candidatos originales | 116 | 45 | 39 |
| R8, mismo menú | 123 | 20 | 20 |
| Verificación directa | 131 | **0** | 0 |
| Prototipos | 117 | **0** | 0 |

La contrapartida apareció al llegar a funciones nuevas. En 288 encuentros por política, el asesor identificó una mejor rama existente por debajo de 90 %. El prototipo eligió reutilizar en **115** y el directo en **46**. En todo el recorrido, el prototipo construyó 400 veces y el directo 540, sobre 1.152 decisiones cada uno. Es compatible con que el prototipo reutilice con demasiada facilidad. La asociación por sí sola deja abierta la causa de la pérdida acumulada de retención. [Conteos de reutilización y adquisición](artifacts/summary.json)

Desde los mismos estados del prototipo, permutar las etiquetas del soporte para la decisión redujo la transferencia de 88,33 % a **57,09 %**, una caída de 31,24 pp. Rotar sólo las similitudes aprendidas entre las alternativas la redujo a **87,37 %**, una caída de 0,97 pp. La conducta dependía mucho de las etiquetas observadas y también, en menor medida, de qué rama recibía cada puntuación aprendida. [Intervenciones pareadas](artifacts/summary.json)

## Pruebas de generalización y réplica

Cada celda indica **transferencia / retención**. El soporte de las reglas de tres o cinco positivos y de las reglas de dos o seis positivos es uniforme. La condición de soporte sesgado conserva reglas equilibradas y concentra el muestreo de soporte en dos de las ocho combinaciones. En todos los casos se puntúa sobre las ocho combinaciones con igual frecuencia. Las nuevas reglas desequilibradas quedaron fuera del entrenamiento y la calibración. [Paneles de estrés](artifacts/summary.json) · [Diseño de la réplica](REPLICATION.md)

| Escenario | R8, menú común | Directo | Prototipos |
|---|---:|---:|---:|
| Principal, reglas equilibradas | 81,26 / 87,28 % | 87,55 / 87,38 % | 88,33 / 85,29 % |
| Reglas con tres o cinco positivos | 85,01 / 88,16 % | 90,53 / 88,05 % | 86,24 / 84,10 % |
| Soporte sesgado | 83,21 / 85,73 % | 86,65 / 85,75 % | 81,84 / 83,34 % |
| Réplica, reglas equilibradas | 92,77 / 88,44 % | **93,03 / 88,47 %** | 89,40 / 84,62 % |
| Réplica, reglas con dos o seis positivos | 91,88 / 88,23 % | **92,27 / 88,20 %** | 89,41 / 83,99 % |

Se fijó una política conservadora tras examinar el resultado primario y antes de puntuar las secuencias nuevas. Ésta acepta la recomendación del prototipo si la rama entrenada acierta al menos 15 de 16, supera al candidato del directo en ese soporte y mantiene la puntuación de replay dentro de la tolerancia. Sólo cambió 11 de sus 1.152 decisiones en el panel equilibrado. Frente al directo dio −0,20 pp en transferencia (−0,52 a 0,00) y −0,08 pp en retención (−0,34 a +0,18), por debajo del beneficio exigido. [Política y criterios de réplica](REPLICATION.md) · [Resultados](analysis/replication/summary.json)

En esos nuevos recorridos, prototipos menos directo dio **−3,63 pp** en transferencia (−7,14 a −0,30) y **−3,85 pp** en retención (−5,58 a −2,27). Directo menos R8 dio **+0,26 pp** en transferencia (−0,26 a +0,91). La ganancia de seis puntos frente a R8 en la campaña principal depende del escenario. En las reglas de dos o seis positivos, la precisión balanceada por clase también favoreció al directo, con 92,46 % de transferencia y 87,76 % de retención frente a 89,69 % y 83,27 % del prototipo. La réplica cambió escenas, asignaciones y órdenes con los mismos 24 progenitores. [Tablas, intervalos y balance por clase](analysis/replication/summary.json)

## Qué información le falta al controlador

Se entrenaron dos ramas competentes por par y se mantuvieron fijas las mismas 16 entradas. En la primera consulta, las etiquetas pedían la regla A y en la segunda, la regla B. Se exigió elegir la rama correspondiente **en ambas consultas**. Cuando las reglas sólo discrepaban en una de las ocho combinaciones, esa combinación faltó en **100 de 768 pares** con soporte aleatorio uniforme y en **307 de 768** con soporte sesgado. En esos pares el controlador recibió exactamente la misma evidencia para dos peticiones distintas. Todos los métodos acertaron como máximo una de las dos. [Diseño de identificación](AMBIGUITY.md) · [Resultados por visibilidad](analysis/ambiguity/summary.json)

Cuando sí se observó el caso distintivo en el soporte uniforme, el verificador directo acertó **ambas consultas en los 668 pares** y el prototipo obtuvo 99,54 % de acierto doble promediado por linaje. Con soporte sesgado, ambos acertaron los **461 pares distinguibles**. En el control de reglas que discrepaban en cuatro combinaciones, todos los métodos resolvieron el 100 % de los pares con soporte uniforme. Esto localiza una limitación concreta de la información que recibe el controlador. [Conteos y métodos](analysis/ambiguity/summary.json)

## Decisión y alcance

**R9 queda cerrada.** Usaría la verificación directa como referencia de decisión y conservaría el prototipo para sugerir qué ramas comparar. El siguiente experimento que se desprende de estos datos es **escoger algunos de los mismos 16 ejemplos allí donde las ramas discrepan**. Se podría comparar muestreo activo, uniforme y cobertura de combinaciones con igual número de etiquetas, el mismo banco de entradas sin etiquetar y un límite común de evaluaciones. Importa seguir midiendo transferencia al llegar y retención al terminar. La utilidad de usar el prototipo para guiar ese muestreo queda por demostrar.

El aprendizaje del controlador fue episódico y supervisado fuera del recorrido externo. Durante la evaluación cambiaron los pesos y las ramas del fenotipo y se recalcularon sus representaciones. El contexto se entrega identificado. La interfaz ya proporciona las tres lecturas sensoriales y sus productos, y las reglas sintéticas dependen de sólo ocho combinaciones. Reconocer una rama en esa interfaz exige menos información que reconocer una función en texto o visión abiertos. La adaptación en línea del propio ADN, la herencia entre generaciones y la generalización a esas familias siguen siendo preguntas de GALAXY.5. [Interfaz sensorial](arena_r9.py) · [Plan de GALAXY.5](../PLAN.md)

La campaña principal y sus condiciones de estrés completaron **3.456 trayectorias**. La réplica añadió **768**. La auditoría reconstruyó las actualizaciones de los **50.688 encuentros**, volvió a elegir 3.456 decisiones desde sus estados de partida y comprobó 228.096 conteos de precisión de la campaña. Otras 18.432 clasificaciones desde los sensores crudos coincidieron con las obtenidas desde la caché. La interfaz pública reprodujo 108 acciones registradas. Pasaron las 11 pruebas técnicas de R9, las 12 de R8 y las siete de R7. [Auditoría](analysis/verification.json) · [Reproducción e interfaz del ADN](README.md)
