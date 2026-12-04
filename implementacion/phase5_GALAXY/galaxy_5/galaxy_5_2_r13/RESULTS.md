# GALAXY.5.2-R13 · La decisión de proteger una rama

**El resultado que se replicó fue que el ADN decide mejor cuando compara proteger una rama con entrenar esa misma rama de forma ordinaria.** En dos paneles nuevos, con los mismos pesos y ocho etiquetas, esa comparación elevó la utilidad del recorrido en **+0,24 y +0,14 puntos sobre 100** frente a valorar cada acción directamente. La retención final de las tareas anteriores mejoró **+0,58 y +0,35 puntos porcentuales**. También aumentaron algunas protecciones perjudiciales. La superioridad general exigida para reemplazar a R11 permanece abierta. [Confirmación prospectiva](CONFIRMACION.md) · [Resultados de la confirmación](analysis/confirmacion/summary.json)

## Qué aprendió el ADN

Cada organismo pasó por doce encuentros con seis contextos. En dos de las primeras visitas se le pidió resolver una regla ya aprendida bajo otro contexto sensorial. Podía reutilizar o despertar una rama, adaptar una rama limitando el cambio en sus respuestas a ejemplos recordados, o construir. Tenía una o dos ramas residentes, una plaza de archivo, ocho etiquetas activas para decidir y doce actualizaciones del fenotipo por visita. La utilidad J combina transferencia al llegar (30 %), retención final en los cinco contextos anteriores (35 %), precisión al cuarto paso (20 %) y al duodécimo (15 %). Descuenta 1,5 puntos sobre 100 multiplicados por la fracción de visitas con construcción. [Protocolo y denominadores](PROTOCOL.md)

Para enseñar al ADN se copiaron los mismos pesos antes de cada decisión y se ejecutaron **todas** las acciones legales. Cada copia completó el recorrido con R11 como política de continuación. Dos futuros compartieron el pasado y la visita presente. Se cambiaron las experiencias posteriores y el orden permitido de visitas, y se utilizó un juez distinto en cada futuro. Así se obtuvo tanto la utilidad de hasta dos visitas posteriores que usaba R12, denominada U, como J al terminar. Los controladores y las elecciones diagnósticas quedaron sellados antes de abrir los jueces externos. [Intervenciones](fork_r13.py) · Diseño sellado (`artifacts/evaluation_design.json`, archivo histórico)

Ocho linajes docentes generaron **10.752 estados y 107.760 desenlaces de acción y futuro**. El diseño cruzó U y J con dos suplementos de entrenamiento, uno seleccionado al azar dentro de estratos y otro que dio prioridad a oportunidades de protección. Cada ajuste usó **5.487 estados y 27.397 acciones**, con 333 estratos de la reserva igualados por linaje, visita, capacidad y tamaño del menú. En el suplemento enriquecido, el primer futuro identificó 336 oportunidades y **115** se confirmaron en el segundo. En el ordinario se confirmaron **40 de 112**. En ambos suplementos sólo el segundo futuro aportó la etiqueta de aprendizaje. La condición interna quedó fuera del ajuste. [Datos docentes](artifacts/models/training.json) · [Verificación de los estratos](analysis/verification.json)

## Resultado de la campaña principal

La calibración en cuatro linajes eligió árboles, lectura directa y un margen equivalente al 20 % de la escala RMS original para apartarse de R11. Aplicó una sola configuración a los cuatro ajustes. En los 24 linajes externos, el candidato primario fue el de J con enriquecimiento. Los intervalos del 95 % proceden de 20.000 remuestreos pareados por linaje. Los dos paneles comparten lectores y usan escenas, asignaciones y corrientes de entrenamiento distintas. [Selección](artifacts/selection.json) · [Resultados completos](artifacts/summary.json)

| Candidato principal menos R11, en puntos | Principal [IC 95 %] | Réplica [IC 95 %] |
|---|---:|---:|
| Utilidad J | +0,57 [+0,38 a +0,79] | +0,31 [+0,19 a +0,47] |
| Transferencia antes de entrenar | +1,25 [+0,68 a +1,90] | +0,76 [+0,39 a +1,23] |
| Retención final de las tareas anteriores | +0,48 [+0,24 a +0,73] | +0,19 [−0,01 a +0,39] |
| Adquisición al paso doce | −0,02 [−0,05 a 0,00] | −0,03 [−0,05 a −0,01] |
| Visitas con construcción | −2,47 [−2,93 a −2,04] | −2,13 [−2,65 a −1,61] |

J alcanzó **93,93 y 94,02 sobre 100** con el candidato, **93,36 y 93,71** con R11 y **93,90 y 93,79** con R12. La ganancia sobre R11 fue positiva en ambos paneles. El umbral previo de +0,50 se alcanzó en el principal. Los cuatro márgenes de conservación y construcción evitable se cumplieron en ambos. Frente a R12 las diferencias fueron +0,03 [−0,40 a +0,46] y +0,23 [−0,18 a +0,63]. Con adquisición autónoma, el candidato ganó +0,59 [+0,29 a +0,98] y +0,16 [−0,07 a +0,39] a R11. [Resultados por política, capacidad y forma de adquisición](artifacts/summary.json)

| Cambio de entrenamiento sobre J, en puntos | Principal [IC 95 %] | Réplica [IC 95 %] |
|---|---:|---:|
| Cambiar U por J, promediando ambas muestras | +0,15 [−0,23 a +0,55] | +0,26 [−0,15 a +0,69] |
| Enriquecer el suplemento, promediando ambos objetivos | −0,04 [−0,17 a +0,10] | +0,02 [−0,05 a +0,09] |
| Enriquecer el suplemento con objetivo J | −0,05 [−0,22 a +0,11] | −0,07 [−0,21 a +0,06] |

Los intervalos del factorial dejan abierta la atribución de la mejora global al objetivo terminal o al enriquecimiento. Hay una diferencia a escala de una decisión. Desde los mismos estados externos y continuando con R11, las acciones del candidato terminal ganaron en J a las de R11 en +0,059 y +0,051 puntos de media, con ambos límites inferiores positivos. En tres escenarios secundarios la diferencia de J de los recorridos frente a R11 fue +0,60 con dos reglas vecinas, +0,41 en el escenario equilibrado y +0,68 con consultas sesgadas. Cada escenario secundario tuvo una repetición por combinación de orden, capacidad y lector. [Factorial, escenarios y bifurcaciones](artifacts/summary.json)

## Qué revelaron las decisiones de protección

Se intervinieron 2.304 estados naturales por panel. Proteger superó en al menos un punto de J a cualquier alternativa ordinaria o de construcción en **ambos futuros** en 36 y 45 estados, repartidos en 19 y 21 linajes. La lectura directa enriquecida detectó **2/36 y 2/45**. La directa con muestra natural detectó **2/36 y 3/45**. El enriquecimiento aumentó los ejemplos útiles disponibles en el entrenamiento y dejó pendiente la mejora de sensibilidad en esa lectura. [Comparaciones diagnósticas](artifacts/summary.json)

La lectura emparejada calcula primero la utilidad de entrenar una rama de forma ordinaria. Después suma el cambio esperado al proteger **esa misma rama**, conservando origen, víctima y enrutamiento. Usó los cabezales ya entrenados y reconoció **15/36 y 15/45**. Aumentar indiscriminadamente la protección tenía un coste. Proteger la elección de R11 siempre que se podía la activó en 113/486 y 116/467 estados en los que era claramente perjudicial. Otra comprobación descriptiva mostró que quitar el margen de la lectura directa enriquecida recuperaba 20 y 24 oportunidades útiles, junto con 17 y 18 elecciones perjudiciales. Esto motivó elegir una sola comparación para la confirmación. [Cálculo de ambas lecturas](policy_r13.py) · [Diagnóstico del margen](analysis/auditoria_confirmacion.json)

## Confirmación con nuevos datos y pesos congelados

Registramos la hipótesis de la lectura emparejada **después de conocer la campaña principal y antes de generar los cuatro nuevos recorridos por combinación de panel, orden, capacidad y linaje**. Se generaron nuevos bancos de estímulos, secuencias, ejemplos y jueces para ambos paneles. Se mantuvieron los 24 lectores externos. Los dos métodos recibieron para cada elección las mismas ocho etiquetas, los mismos cabezales, la misma experiencia, capacidad y margen. [Protocolo de confirmación](CONFIRMACION.md) · Decisiones selladas (`analysis/confirmacion/decisions_seal.json`, archivo histórico)

| Lectura emparejada menos directa | Principal [IC 95 %] | Réplica [IC 95 %] |
|---|---:|---:|
| Utilidad J, puntos sobre 100 | **+0,24 [+0,16 a +0,32]** | **+0,14 [+0,04 a +0,24]** |
| Retención al finalizar, pp | +0,58 [+0,37 a +0,81] | +0,35 [+0,08 a +0,63] |
| Transferencia al llegar, pp | +0,08 [0,00 a +0,23] | +0,03 [0,00 a +0,10] |
| Adquisición al duodécimo paso, pp | −0,01 [−0,04 a +0,03] | −0,01 [−0,04 a +0,02] |
| Visitas con construcción, pp | −0,67 [−0,98 a −0,41] | −0,63 [−0,91 a −0,37] |
| Utilidad J con adquisición autónoma | +0,29 [+0,15 a +0,44] | +0,17 [+0,04 a +0,29] |

**La lectura emparejada cumplió el criterio prospectivo de mejora de J frente a la directa en ambos paneles.** Alcanzó 94,49 y 94,72 puntos de J y retuvo 91,77 % y 91,66 % en los cinco contextos anteriores. La magnitud principal provino de la retención. El ajuste con la muestra enriquecida ganó a la misma lectura entrenada con muestra natural en +0,08 [−0,06 a +0,23] y +0,002 [−0,14 a +0,15] puntos de J. La contribución del enriquecimiento continúa incierta. [Mediciones y contrastes](analysis/confirmacion/summary.json)

![Diferencias de utilidad de la lectura emparejada y oportunidades de protección reconocidas en los dos paneles nuevos](analysis/confirmacion_r13.png)

| Decisiones desde el mismo estado | Principal | Réplica |
|---|---:|---:|
| Protecciones útiles reconocidas, directa → emparejada | 2/39 → **13/39** | 3/41 → **10/41** |
| Ganancia de sensibilidad, pp [IC 95 %] | +28,21 [+16,28 a +43,24] | +17,07 [+6,00 a +31,82] |
| Protecciones elegidas cuando perjudicaban, directa → emparejada | 1/482 → **6/482** | 0/484 → **7/484** |
| Incremento de esa tasa, pp [IC 95 %] | +1,04 [+0,21 a +2,07] | +1,45 [+0,40 a +2,95] |

Se cumplió el mínimo de oportunidades y aumentó su reconocimiento en ambos paneles. El criterio conjunto exigía también que el límite superior del incremento de protecciones perjudiciales fuese de hasta +2 pp. Los límites fueron +2,07 y +2,95 pp. El criterio de adopción general también quedó abierto. Frente a R11 la lectura emparejada ganó **+0,72 [+0,48 a +0,96]** y **+0,48 [+0,25 a +0,73]** puntos de J, con el umbral de +0,50 alcanzado sólo en el principal. Frente a R12 ganó +0,65 [+0,24 a +1,09] y +0,25 [−0,13 a +0,59]. Todos los márgenes de conservación frente a R11 se cumplieron. [Decisiones según el protocolo](analysis/confirmacion/summary.json)

## Alcance y siguiente pregunta

Reutilizaría la estimación del efecto de proteger la misma rama como base del próximo ensayo del ADN. La siguiente pregunta es si, dadas dos ramas plausibles, el ADN puede distinguir una protección beneficiosa en futuros distintos de otra que mejora únicamente en un orden concreto. Entrenaría y calibraría una estimación del riesgo de daño con los dos futuros docentes ya disponibles. Para evaluarla fijaría en calibración la sensibilidad que debe conservar y compararía después cuántas veces protege en los casos perjudiciales de otra cohorte. El presupuesto de ocho etiquetas y la lectura emparejada actual permiten una comparación directa.

Esta evidencia corresponde a reglas sintéticas en entradas GRID, SET y mezclas, con el contexto observable y el fenotipo aprendiendo durante toda la secuencia. La confirmación renovó la experiencia de los mismos linajes. La generalización a otros linajes de lectores, a texto, a control por refuerzo y al aprendizaje en línea del propio ADN sigue abierta. GALAXY.5 continúa abierta.

## Verificación

La campaña principal comprendió 10.560 recorridos con soporte compartido y 1.152 con adquisición propia. La confirmación añadió 3.840 y 1.536. En total se verificaron **17.088 recorridos, 205.056 decisiones y 410.112 estados de pesos intermedios y finales**, usando una segunda implementación de la actualización. Se contaron 1.640.448 etiquetas de decisión atribuidas a las políticas, con observaciones compartidas en las comparaciones emparejadas. Se verificaron 91.344 desenlaces externos de acción y futuro sobre 9.216 estados diagnósticos. En 3.540 de esos desenlaces se volvió a ejecutar el futuro completo con el evaluador histórico. La reconstrucción desde datos crudos reprodujo 1.152 decisiones con sus índices de soporte y 294.912 predicciones finales sin discrepancias. Pasaron las 80 pruebas de R8 a R13. [Auditoría principal](analysis/verification.json) · [Auditoría de confirmación](analysis/auditoria_confirmacion.json) · [Entorno y reproducción](README.md)
