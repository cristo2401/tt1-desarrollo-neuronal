# GALAXY.5.2-R7 · Elegir qué recordar cuando dos señales compiten

**El organismo aprendió a responder según la instrucción.** Ante formas y canales reservados, acertó **las dos instrucciones en 12.222 de 12.288 pares conflictivos** de la cohorte principal. La media por organismo fue **99,46 %** (IC 95 % de 99,27 a 99,63), frente al umbral previo de 80 %. Los resultados individuales de los 24 receptores estuvieron entre 98,24 % y 100 %. Los doce receptores de réplica alcanzaron **99,63 %** (6.121 de 6.144 pares, IC 95 % de 99,51 a 99,72). Ambas cohortes proceden de R6 y comparten topología. [Protocolo previo](PROTOCOL.md) · Conteos por receptor (`artifacts/test`, archivo histórico) · [Decisiones e intervalos](artifacts/summary.json)

## Qué debía aprender

En cada escena, dos sensores muestran dos patrones de igual energía. Cada uno puede tener signo positivo o negativo. La instrucción muestra la forma pedida únicamente al inicio. Después llega un distractor y la consulta pide el signo. El mismo organismo ve una escena físicamente idéntica con cada una de las dos instrucciones. Cuando los signos discrepan, sólo puede acertar ambas respuestas siguiendo el cambio de objetivo. Cada escena se repite también con las cuatro combinaciones de signos. La diferencia máxima de energía medida entre los dos portadores fue de 0,00000382 unidades de suma de cuadrados en el panel primario. [Generador de escenas](scenes.py) · [Auditoría independiente](analysis/verification.json)

## Qué aportó la compatibilidad aprendida

| Acceso a la instrucción al escribir | Exactitud global, 24 receptores | Ambos pedidos correctos cuando los signos discrepan | Mismo desenlace, 12 de réplica |
|---|---:|---:|---:|
| Ciego, ignora la instrucción | 75,00 % | 0,00 % | 0,00 % |
| Compatibilidad aleatoria congelada por sensor | 78,72 % | 25,86 % | 29,09 % |
| Instrucción recibida después de mezclar sensores | 99,70 % | 98,85 % | 98,67 % |
| Compatibilidad aprendida antes de mezclar sensores | **99,87 %** | **99,46 %** | **99,63 %** |

Las condiciones comparten checkpoint inicial, ejemplos, orden y número de actualizaciones. La comparación aprendida superó a la congelada en **73,60 pp** (IC pareado 97,5 % de +69,89 a +77,59) y a la integración tardía en **0,61 pp** (de +0,27 a +0,94). Incorporar la instrucción después de mezclar también fue muy efectivo. El control ciego alcanza 75 % global porque resuelve todos los casos concordantes y la mitad de las respuestas en conflicto. Acertó cero pares conflictivos completos. [Contrastes pareados](artifacts/summary.json)

Al invertir sólo el signo que se debía recordar, la predicción de la ruta aprendida cambió el **99,73 %** de las veces. Al invertir sólo el otro signo, se mantuvo en el **99,73 %**. La regla técnica explícita que localiza la plantilla por correlación absoluta y devuelve su signo llegó a 100 % en el panel primario. La tarea tiene una solución conocida. Se incorporaron al modelo la simetría frente al índice de sensor y las comparaciones de pares de posiciones, invariantes al signo global. La adaptación de sus pesos y del organismo se midió dentro de esa familia de tareas. [Modelo](cue_model.py) · [Controles](artifacts/summary.json)

![Selección por instrucción e intervención sobre los dos portadores en ambas cohortes](analysis/instruccion.png)

## Qué ocurrió en la memoria

- **Al omitir la instrucción**, la ruta aprendida obtuvo 75,00 % global y cero pares conflictivos completos. Al borrar el estado después del distractor y justo antes de responder, obtuvo 50,00 % global. Intercambiar los estados de dos episodios que diferían sólo en la instrucción intercambió sus respuestas. La repetición desde checkpoints individuales verificó el mismo efecto cambiando explícitamente la instrucción de entrada. [Auditoría](analysis/verification.json)
- **Al intercambiar sólo los pesos de los dos sensores portadores durante la escritura**, la proporción de respuestas que siguieron a la señal equivocada en casos conflictivos subió de **0,24 % a 98,66 %** en un panel independiente. La diferencia fue de +98,42 pp (IC 95 % descriptivo de +97,99 a +98,78). Intercambiar los pesos de dos sensores de ruido dejó esa proporción en 0,24 %. La réplica pasó de 0,18 % a 98,80 % con los portadores intercambiados. Esta intervención vincula causalmente la ponderación inicial con la respuesta final. [Definición de la intervención](MECHANISM.md) · [Resultados individuales](analysis/verification.json)
- **Después del distractor**, un lector lineal diagnóstico recuperó el bit solicitado con **99,85 %** de exactitud y el otro bit con **89,24 %**. Al escribir, las cifras eran 99,85 % y 89,61 %. Los lectores se ajustaron con escenas diagnósticas independientes del mismo dominio externo. La conducta prioriza el objetivo y el estado conserva información de ambos estímulos. [Lecturas y controles](artifacts/summary.json)

## Dónde se debilita la selección

| Doble novedad, 24 receptores | Exactitud global | Ambos pedidos correctos en conflicto |
|---|---:|---:|
| Demora 2, ruido habitual | 99,87 % | 99,46 % |
| Demora 4, fuera del ajuste | 99,85 % | 99,40 % |
| Doble desviación del ruido | 98,40 % | 94,90 % |
| Formas distintas de máxima similitud entre las disponibles | 97,86 % | 91,43 % |

Cada celda usa 256 escenas y 2.048 respuestas por organismo. Los canales 40–46 y las 70 plantillas de diez órbitas rotacionales se reservaron del entrenamiento instruido. La plantilla orientada y la primera celda de referencia siguen disponibles al escribir. El mayor deterioro se produjo al pedir al organismo que discrimine dos formas casi iguales. [Paneles y criterios](PROTOCOL.md) · [Todas las distribuciones](artifacts/summary.json)

## Conservación, coste y alcance

En la tarea GRID anterior de una sola señal, el rendimiento ante doble novedad pasó de **99,91 % a 99,87 %** en los mismos episodios. La diferencia pareada fue de −0,04 pp (IC 95 % de −0,17 a +0,05), dentro del margen previo de −2 pp. En GRID conocido mantuvo el 100 %. A (95,99 %) y SET (100 %) conservaron exactamente sus logits mediante el cuerpo protegido y sus rutas privadas. Uno de cada cuatro pasos de ajuste fue replay de GRID de una señal. La evidencia de conservación corresponde a ese régimen. [Retención de las dos cohortes](artifacts/summary.json)

La RTX 5090 ejecutó **144 ajustes, 221.184 actualizaciones y 14.155.776 presentaciones** contando repeticiones. Cada brazo recibió 1.152 actualizaciones instruidas y 384 de replay por receptor, en lotes de 64. Los cuatro brazos conservaron 48 componentes de estado. La ruta aprendida tiene 5.499 parámetros almacenados y 3.899 entrenables, frente a 5.563 y 3.963 en la tardía. El presupuesto en ejemplos y pasos fue igual; el tiempo por operación puede diferir. Se sellaron los modelos antes de abrir el test. Pasaron siete pruebas técnicas de R7 y once pruebas de regresión de R5 y R6. **Las 288 comparaciones** de conteos nativos y de intervención coincidieron exactamente al repetirlas desde checkpoints individuales. Sello de ajuste (`artifacts/fit_seal.json`, archivo histórico) · Sello de entrega (`artifacts/complete.json`, archivo histórico) · [Verificación](analysis/verification.json)

**Decisión.** Se cumplen tanto el criterio de selección por relevancia como el de conservación para adoptar la ruta aprendida como referencia de esta tarea. También conservaría la integración tardía como control fuerte. R5 quedó cerrada experimentalmente con 50,33 % ante doble novedad. R6 resolvió la transferencia de canal para una sola señal y R7 añade selección instruida entre dos. Podemos cerrar esta pregunta sensorial bajo las condiciones ensayadas. El siguiente hito de GALAXY.5 es usar la capacidad adquirida en un organismo persistente que tenga que elegir entre reutilizar, crecer, reactivar y podar bajo presupuesto. Para el cierre global quedan la comparación con capacidad fija y replay, y la evaluación de retención, transferencia y recuperación en secuencias más largas y entre familias. [Resultados R5](../galaxy_5_2_r5/RESULTS.md) · [Resultados R6](../galaxy_5_2_r6/RESULTS.md) · [Plan de GALAXY.5](../PLAN.md)
