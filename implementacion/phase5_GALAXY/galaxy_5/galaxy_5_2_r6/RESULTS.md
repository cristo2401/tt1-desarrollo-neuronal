# GALAXY.5.2-R6 · Leer la misma señal en otro sensor

**R6 cumplió el criterio de adopción en esta tarea.** Cuando cambiaron a la vez el patrón espacial y el canal que lo transportaba, la interfaz aprendida en la entrada alcanzó **99,89 %** de exactitud nativa después de un distractor. La ruta de R5, con el mismo entrenamiento adicional, obtuvo **50,35 %**. La diferencia pareada fue **+49,55 puntos porcentuales**, con IC 95 % de +48,73 a +50,46. Ganaron los 24 organismos nuevos. La exactitud individual de la nueva interfaz estuvo entre 99,51 % y 100 %. [Protocolo](PROTOCOL.md) · [Resumen sellado](artifacts/summary.json) · [Repetición independiente](analysis/verification.json)

## En qué punto conviene compartir los pesos

Los cinco brazos conservan el programa de primitivas, el escritor y la compuerta empleados en R5. Cada uno recibió los mismos 768 pasos adicionales de entrenamiento sobre canales conocidos. La interfaz primaria aplica la misma regla a las ocho posiciones de cada sensor físico, pondera los sensores y entrega cuatro mezclas al programa mediante una proyección aprendida. El marcador temporal se transmite por separado. El brazo de lectura final aplica pesos compartidos a los componentes del estado que ya produjo el programa.

| Interfaz | Conocidos | Sólo geometría nueva | Sólo canal nuevo | Ambos nuevos |
|---|---:|---:|---:|---:|
| Ruta R5 con entrenamiento adicional | 79,72 % | 79,05 % | 50,76 % | 50,35 % |
| Lectura final compartida | 79,92 % | 79,27 % | 50,22 % | 50,51 % |
| Media uniforme de sensores en la entrada | 77,33 % | 77,61 % | 77,37 % | 77,09 % |
| Ponderación aprendida en la entrada | **99,99 %** | **99,92 %** | **100,00 %** | **99,89 %** |
| Entrada y lectura final compartidas | 99,98 % | 99,50 % | 99,99 % | 99,47 % |

Son 512 pares por celda y por organismo, en 24 organismos nuevos. Todas las cifras de esta tabla corresponden a demora 2 y cero etiquetas de soporte. La entrada aprendida mejoró el dominio conocido en +20,27 pp sobre el control (IC 95 % de +19,78 a +20,80), superando el límite de conservación fijado. Con cuatro pasos de demora mantuvo 99,70 % ante la doble novedad. Al duplicar la desviación del ruido de 0,30 a 0,60, obtuvo 93,00 %. Conteos externos (`artifacts/test`, archivo histórico)

La simetría frente al índice físico del canal se incorporó por diseño. Aprender **cuánto pesa cada sensor** aportó otros +22,81 pp sobre la media uniforme en el escenario primario (IC 95 % de +22,33 a +23,27). La referencia espacial seguía en la primera celda y las geometrías nuevas tenían tres signos positivos, tres negativos y dos ceros. El resultado apoya la transferencia entre sensores intercambiables con esa convención espacial. Queda abierta la generalización a sensores con significados diferentes o referencias móviles.

![Exactitud de las interfaces y adaptación con pares etiquetados](analysis/transferencia.png)

## Réplica histórica, memoria y controles

En doce organismos recuperados de R5, la misma intervención alcanzó **99,94 %** ante doble novedad, frente a **51,43 %** con la ruta histórica continuada. La ventaja fue de +48,51 pp (IC 95 % de +47,22 a +49,74), favorable en los doce. La réplica empleó la misma familia de tareas y la misma topología. [Resultados de ambas cohortes](artifacts/summary.json)

En la cohorte nueva, remapear los canales reservados a canales conocidos recuperó **78,90 %** en la ruta R5. Al rotarlos sólo entre los reservados, esa ruta obtuvo 50,39 %. Las dos permutaciones conservaron **todas las decisiones** de la entrada aprendida; la mayor diferencia absoluta entre logits fue inferior a 0,000004. Al borrar el estado antes de la consulta, las cinco condiciones quedaron en 50 % exacto. Al intercambiar estados entre gemelos se intercambiaron sus decisiones. El estado activo siguió teniendo 48 componentes. A se conservó en **96,01 %** y SET en **100,00 %**, con logits idénticos por aislamiento explícito de las rutas. Verificaciones por receptor (`artifacts/test`, archivo histórico)

## Cuántos ejemplos nuevos hicieron falta

Cada par de soporte contiene dos episodios de etiquetas opuestas y ruido compartido. La adaptación ajusta 48 pesos y un sesgo sobre el estado congelado; la evaluación siempre usa otros 512 pares por receptor.

| Interfaz, doble novedad | 0 pares | 4 pares | 16 pares | 64 pares | 256 pares |
|---|---:|---:|---:|---:|---:|
| Ruta R5 | 50,35 % | 57,13 % | 61,77 % | 64,40 % | 64,96 % |
| Media uniforme | 77,09 % | 75,22 % | 77,06 % | 77,63 % | 77,74 % |
| Entrada aprendida | **99,89 %** | 99,89 % | 99,90 % | 99,89 % | 99,90 % |

El umbral del 75 % se alcanzó con **cero pares** en la entrada aprendida y en la uniforme. La ruta R5 ganó +14,61 pp con 256 pares (IC 95 % descriptivo de +12,29 a +16,90), todavía por debajo del umbral. Aplicar globalmente esa corrección de R5 desplazó su rendimiento en el dominio conocido de 79,72 % a 56,17 %. Los pesos anteriores seguían intactos y se podía retirar el adaptador. [Curvas completas](artifacts/summary.json) · Adaptadores guardados (`artifacts/adapt`, archivo histórico)

## Qué sucede si compiten dos señales

En un panel independiente, la entrada aprendida obtuvo 99,94 % con un único canal informativo. Forzar la media uniforme sólo durante la primera escritura la redujo a **68,62 %** con los mismos pesos. La diferencia de −31,32 pp tuvo IC 95 % descriptivo de −33,89 a −29,07. El ensayo vincula el rendimiento con la ponderación de sensores durante la escritura.

Al añadir otro canal con igual energía y una forma espacial distinta, la exactitud cayó a **77,91 %**, una pérdida de **22,03 pp** (IC 95 % de −23,56 a −20,46). Las ponderaciones medias del sensor correcto y del distractor fueron 13,74 % y 12,97 %, respectivamente, frente a 2,13 % por sensor con media uniforme. El modelo respondió a ambas señales intensas. La discriminación por relevancia es el siguiente límite medible. [Intervención y resultados detallados](sensor_artifacts/results.json)

## Coste y decisión

La RTX 5090 ejecutó **252 ajustes de red y 181.248 actualizaciones** en el entorno Mamba. Cada brazo tuvo el mismo número de presentaciones y pasos adicionales. La ruta R5 almacena 2.620 parámetros, la entrada aprendida 3.195 y el brazo de entrada y lectura final 3.406. La entrada uniforme reserva el mismo frontal que la aprendida y lo usa con ponderaciones fijas. Pasaron siete pruebas técnicas de R6 y cuatro de regresión de R5. Una auditoría volvió a ejecutar desde checkpoints individuales **216 comparaciones de conteos**, incluidas predicciones adaptadas, sin diferencias respecto de la evaluación vectorizada. [Auditoría](analysis/verification.json)

Adoptaría la entrada compartida como referencia para sensores intercambiables. La siguiente prueba debería presentar dos señales simultáneas, ambas espacialmente plausibles, y una indicación observable que determine cuál importa. Alternar su relevancia manteniendo fija la energía permitiría medir si el organismo aprende a seguir la tarea cuando intensidad y relevancia dejan de coincidir.
