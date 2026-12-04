# GALAXY.5.2-R4 · Dónde se pierde la señal espacial

**La primera pérdida grande ocurre al escribir la memoria. También hay ramas que olvidan en un solo paso.** En GRID, la etiqueta se recuperó del tensor de entrada con 100 % de exactitud y del primer estado guardado con 61,85 %. La diferencia fue de 38,15 puntos porcentuales (IC simultáneo de 28,18 a 46,57). En los diez organismos que instalaron una rama, cinco produjeron estados idénticos para gemelos de etiquetas opuestas después de un distractor. En cambio, al final de la red se obtuvo prácticamente la misma exactitud antes y después de promediar los tokens. [Protocolo](PROTOCOL.md) · [Resultados por etapa](artifacts/summary.json)

## Qué recuerda el organismo

Los episodios son nuevos. Cada par recibe dos señales iniciales opuestas y luego los mismos distractores y la misma consulta. La tabla corresponde a demora 2, con un distractor intermedio. Cada etapa indica la exactitud de un lector lineal ajustado en episodios independientes. La última fila corresponde a la predicción de la cabeza original del organismo, con todos sus pesos congelados.

| Lugar de medición | GRID, 24 organismos | GRID, 10 con rama | SET, 24 organismos |
|---|---:|---:|---:|
| Entrada durante la escritura | 100,00 % | 100,00 % | 100,00 % |
| Estado recién escrito | 61,85 % | 78,45 % | 97,92 % |
| Estado después del distractor | 57,59 % | 68,21 % | 93,75 % |
| Tokens finales antes del promedio | 54,74 % | 61,38 % | 92,32 % |
| Vector después del promedio | 55,02 % | 62,04 % | 93,71 % |
| Predicción del organismo | 54,98 % | 61,95 % | 92,80 % |

La columna de 24 conserva las 14 abstenciones del selector R3, cada una con rendimiento de azar al intentar recuperar una señal pasada. Entre las diez ramas instaladas, las diez distinguieron físicamente a todos los gemelos al escribir. Después del distractor, cinco conservaron diferencias en todos los pares y cinco las perdieron en todos. Cuando los estados y la consulta son idénticos, cualquier lector determinista tiene que devolver la misma respuesta a ambos gemelos. Un estado inicialmente distinto puede contener una señal muy débil o difícil de leer, por lo que ese conteo y la exactitud diagnóstica miden propiedades diferentes. [Comprobación por receptor](analysis/verification.json)

![Trayectoria de la señal e intervención de escritura en GRID](analysis/diagnostico.png)

Con la corrección por los cuatro contrastes principales, la caída adicional al pasar de escritura a estado demorado fue +4,26 pp (intervalo de −0,32 a +10,74). La caída del estado demorado a los tokens finales fue +2,85 pp (de +0,008 a +7,86), con límite inferior muy próximo a cero. La diferencia tokens finales menos promedio fue −0,28 pp (de −0,79 a 0,00). Cada lector tiene acceso a una representación distinta, y el lector aplanado tiene más coeficientes. Una pequeña ganancia después de promediar es compatible con estimar mejor el lector usando menos datos por coeficiente.

El organismo contextual GRID alcanzó 59,35 %, 54,98 % y 54,92 % con demoras 1, 2 y 4. En las diez ramas instaladas fue 72,43 %, 61,95 % y 61,81 %. El mayor cambio temporal ocurrió al añadir el primer distractor. El GRU de control llegó a 94,15 % nativo en GRID con demora 2, y su estado recién escrito permitió decodificar 99,56 %. El control sin rama quedó en 50 %. Borrar el estado antes de la consulta produjo azar exacto en los organismos evaluados. Al intercambiar el estado entre los gemelos se intercambiaron sus predicciones. Mediciones externas (`artifacts/test`, archivo histórico)

## Qué hace el promedio *dentro* de la escritura

El intérprete permitió medir directamente los tokens que entran al promedio que alimenta la operación física `STATE_WRITE`. El diseño heredado reduce las ocho posiciones a un vector de 48 canales mediante una media. En una regla espacial, una mitad positiva y otra negativa pueden cancelarse. Las operaciones anteriores todavía pueden convertir esa diferencia en una cantidad que sobreviva a la media. La comprobación siguiente se definió después del resultado principal y usó un segundo conjunto de episodios nuevos. [Comprobación exploratoria](WRITE_SITE.md) · [Implementación del escritor](../../galaxy_2/src/neurodev_galaxy2/generation.py)

| Lectura usando los mismos pesos y ejemplos | Banco, 211 piezas que escriben | Diez ramas seleccionadas y entrenadas |
|---|---:|---:|
| Tokens justo antes del promedio de escritura | 81,13 % | 89,11 % |
| Una proyección sensible a posición, 48 coeficientes de lectura | 80,84 % | 88,91 % |
| Estado que efectivamente quedó guardado, 48 coeficientes de lectura | 54,33 % | 79,23 % |

De las 288 inserciones disponibles, 211 escribieron a través de esa media y 77 carecían de una operación física de escritura. En las 211, la proyección sensible a posición recuperó **26,51 pp** más que el estado escrito (IC 95 % descriptivo de +23,63 a +29,25). En las diez ramas entrenadas, la diferencia fue **+9,68 pp** (de +4,53 a +19,53). Los pesos del organismo y la información disponible eran los mismos a ambos lados de la comparación. El lector diagnóstico eligió en calibración entre media, contraste de filas y contraste de columnas. Los porcentajes del banco ponderan por igual a cada receptor. [Mediciones dentro del intérprete](write_artifacts/summary.json)

## Intervención sobre las mismas 288 piezas

En la primera llamada multiplicamos únicamente el canal de la señal por una máscara espacial. La máscara alineada convierte el contraste correcto en una señal uniforme. La ortogonal manipula el mismo número de posiciones y deja el promedio en cero. El canal y la geometría de la regla se suministraron deliberadamente a esta intervención. Se conservaron los programas, pesos, magnitud de la señal, distractores y consulta. En cada condición se eligió una pieza entre doce más NOOP usando calibración. La evaluación usó episodios independientes y una lectura media ajustada en FIT.

| Condición de escritura | Exactitud externa del banco, demora 2 | IC 95 % descriptivo |
|---|---:|---:|
| Natural | 53,88 % | 50,64 a 58,30 % |
| Alineada con la señal | 74,85 % | 67,49 a 82,33 % |
| Ortogonal | 50,38 % | 50,04 a 50,96 % |

La mejora alineada sobre natural fue **+20,98 pp** (de +13,88 a +28,37). En cambio, cambiar solamente la lectura final por la opción sensible a posición dio **+0,008 pp**. Bajo escritura natural, sólo 16 de las 288 piezas alcanzaron 80 % de lectura del estado recién escrito, cuatro lo mantuvieron tras el distractor y una alcanzó 80 % en la lectura final promedio. Con la ayuda alineada fueron 153, 34 y 13, respectivamente. Estas últimas cifras describen la cobertura de todo el banco en TEST. La elección informada en la tabla usa solamente CAL. [Controles y cobertura](artifacts/summary.json)

En las diez ramas ya entrenadas, la ayuda alineada elevó la lectura del primer estado de 78,45 % a 99,85 %. Su cabeza original, entrenada para la codificación natural, pasó de 61,95 % a 53,38 %. Alinear una señal cambia su código y el lector desplegado puede interpretarlo mal. El 74,85 % anterior corresponde a la elección y lectura diagnósticas de piezas con pesos iniciales y gate fijo. La ganancia de una arquitectura que aprenda a escribir y leer conjuntamente queda por medir.

## Alcance y siguiente experimento

R4 explica una dificultad concreta dentro de dos reglas sintéticas de GRID y los receptores heredados de tres bibliotecas R3. Las sondas reciben supervisión y miden información accesible a un lector lineal. Las estimaciones se remuestrean por receptor dentro de réplica y regla. La intervención alineada conoce el canal y la geometría. El estudio permite ubicar una pérdida física y una segunda pérdida temporal, y orienta una prueba prospectiva.

En la siguiente revisión probaría dos cambios por separado y juntos, en un diseño factorial de cuatro condiciones. El primero es una escritura que pueda aprender qué posiciones distinguir antes de comprimir los ocho tokens, manteniendo 48 componentes de estado. El segundo es una compuerta que pueda conservar el estado durante un distractor. El control usaría la escritura y la actualización actuales. Todos recibirían el mismo presupuesto de búsqueda y ajuste, con geometrías, canales y organismos reservados nuevos. La métrica primaria debería ser la respuesta nativa del organismo después de al menos un distractor. La decodificación interna, la demora 4 y la conservación de A y SET permitirían explicar el resultado.

La RTX 5090 ejecutó las sondas y las intervenciones, con el entorno Mamba existente. Pasaron diez pruebas técnicas, incluidas una memoria artificial que pierde la señal sólo al promediar y otra que la pierde durante el retraso. Se verificaron 3.626 archivos de R3, los sellos de decisiones anteriores a TEST y los 195 y 99 archivos de las dos entregas de R4. [Pruebas](test_spatial.py) · [Integridad de la entrega](analysis/verification.json)
