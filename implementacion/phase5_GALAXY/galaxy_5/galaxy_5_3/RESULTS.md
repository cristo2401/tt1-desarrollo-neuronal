# GALAXY.5.3 · Qué recuerda el organismo al cambiar de familia

**La Phase 5 ampliada queda cerrada experimentalmente con evidencia de reaprendizaje y un resultado parcial en crecimiento.** Después de recorrer ocho contextos de cuatro dominios reales, conservar los pesos ahorró **21,08 y 31,49 ejemplos** al recuperar el nivel anterior frente a empezar de cero. El organismo dinámico también conservó más precisión que el banco fijo con el mismo ADN en las medias de ambos paneles. Las diferencias de **+1,23 y +0,35 puntos porcentuales** incluyen cero en sus dos intervalos del 95 %. La hipótesis principal de superioridad del crecimiento quedó sin confirmar. [Protocolo previo](PROTOCOL.md) · [Comparaciones por linaje](artifacts/summary.json)

## El ensayo

Entrenamos 48 colecciones sensoriales nuevas, 24 por panel, con cuatro lectores en cada colección. Texto se presenta como 4.096 valores TF-IDF de 20 Newsgroups, actividad humana como nueve series inerciales de 128 muestras de UCI HAR, caracteres K49 como 784 píxeles y CIFAR-100 como 3.072 valores de imagen. Usamos seis categorías nativas en HAR y ocho por corpus en los demás. Los sensores aprendieron a reconocer las categorías en ejemplos reservados para esa función. Cada vida recibió dos nuevas agrupaciones de las categorías por dominio, con cuatro salidas en texto y CIFAR, tres en HAR y dos en K49. Se repitió una agrupación entre texto e imagen. Son problemas de aprendizaje de reglas sobre datos reales con interfaces supervisadas. [Sensores y particiones](sensors53.py) · [Números de ejemplos por función](artifacts/sensors/splits.json)

Cada organismo aprendió 24 encuentros en tres vueltas por los ocho contextos. En la segunda pasada se congelaron pesos, anatomía, prototipos y replay para medir todos los contextos sin pedir etiquetas. En la tercera continuó aprendiendo ocho encuentros y se comparó con dos copias de control. Una empezó desde cero. La otra conservó anatomía, rutas, archivo y replay e inicializó a cero los coeficientes del fenotipo, incluidos los archivados. Los tres recibieron la misma secuencia y los mismos ejemplos. Se separaron los identificadores de ejemplos entre las tres pasadas. [Recorridos y restauración](life53.py)

El contexto podía venir indicado o inferirse a partir de la distribución de un lote de 64 entradas sin etiqueta de una modalidad conocida. La condición inferida es la comparación principal. Los dos contextos dentro de cada modalidad tienen el mismo formato y diferente frecuencia de categorías. La identidad inferida se acertó en **96,35 %** de los casos de la pasada congelada en cada panel, al evaluar la correspondencia entre los dos grupos aprendidos y las tareas reales. Dar la identidad verdadera cambió la retención del dinámico en +0,07 pp [−0,33 a +0,43] y −0,26 pp [−0,95 a +0,40]. Esta sonda mide identificación con un lote y con cambios observables en la distribución. [Comparación con contexto indicado](artifacts/summary.json)

## La hipótesis de crecimiento

El fijo comienza con todas sus plazas y puede entrenarlas, reiniciarlas, archivarlas y reactivarlas. El dinámico puede crear y retirar ramas físicamente. Ambos utilizan los mismos lectores, el mismo ADN emparejado de R13, el mismo reservorio de 48 ejemplos, las mismas ocho etiquetas multicategoría por decisión y el mismo límite de una o dos ramas residentes más una archivada. La unidad estadística es la vida con sus cuatro lectores. Primero promediamos las capacidades dentro de cada vida y después remuestreamos 20.000 veces los 24 linajes pareados de cada panel. [Implementación del control fijo y los presupuestos](anatomy53.py)

| Exactitud balanceada con contexto inferido | Principal | Réplica |
|---|---:|---:|
| Adquisición en la primera visita, dinámico / fijo | 73,94 / 73,90 % | 72,43 / 72,42 % |
| Última visita de aprendizaje, dinámico | 73,59 % | 71,44 % |
| Inferencia congelada, dinámico / fijo | 57,26 / 56,02 % | 56,15 / 55,80 % |
| Diferencia dinámica menos fija, pp [IC 95 %] | **+1,23 [−0,09 a +2,83]** | **+0,35 [−0,90 a +1,54]** |
| Olvido desde la última visita, dinámico / fijo | 16,34 / 17,73 pp | 15,29 / 16,25 pp |
| Después del fine-tuning de cada tarea, dinámico | 73,41 % | 72,26 % |
| Las ocho tareas juntas al finalizar el tercer recorrido, dinámico | 56,94 % | 56,41 % |

El criterio previo exigía +1 pp de retención con límite inferior positivo en ambos paneles y un margen de adquisición de −2 pp. La adquisición cumplió su margen. El límite inferior de retención cruzó cero en ambos paneles y en la réplica la media también quedó por debajo de +1 pp. Frente al banco fijo que seleccionaba por ensayo corto, el dinámico ganó +2,31 [+0,75 a +3,84] y +1,45 [−1,21 a +4,05] pp. Las diferencias se calcularon antes de redondear las exactitudes. [Criterios y resultados](artifacts/summary.json)

**Sí hubo desarrollo físico.** En los 1.152 encuentros de aprendizaje por panel, el dinámico construyó 703 y 721 veces, reactivó una rama archivada 231 y 220 veces y ejecutó 421 y 422 podas explícitas. Hubo 583 y 601 identificadores retirados, incluidas las sustituciones en el archivo. La ocupación total bajó de una visita a la siguiente en cuatro y diez ocasiones. El mecanismo operó principalmente sustituyendo ramas cerca del límite. Para una sola plaza residente usó en media 47,31 y 47,25 coeficientes sobre 48 disponibles. Para dos plazas usó 61,78 y 61,64 sobre 64. Estos coeficientes pertenecen al fenotipo de salida y se contabilizan aparte de los pesos de los sensores compartidos y del ADN congelado. [Conteos y resultados por capacidad](artifacts/summary.json)

Cada paso de aprendizaje ejecutó los dos cabezales, 16 ejemplos actuales, ocho de replay y el mismo núcleo de 1.536 multiplicaciones-acumulaciones de gradiente y proyección. Cada visita evaluó 16 propuestas físicas con relleno, cuatro candidatos ordinarios y sus cuatro versiones protegidas, antes de enmascarar opciones ilegales. La comparación iguala presupuesto, formas numéricas y etiquetas. La aritmética del router, las comparaciones de árboles y la administración de diccionarios producen variación de tiempo en CPU. [Núcleos presupuestados](anatomy53.py) · [Paridad con R13](test53.py)

## Memoria, transferencia y dificultades por dominio

En la primera aparición de cada tarea, elegir una rama con los ocho ejemplos mejoró la precisión antes de SGD frente a un fenotipo vacío en **+1,89 [+0,81 a +2,97] pp** y **+2,19 [+1,00 a +3,46] pp**. El contraste específico de la agrupación compartida entre texto y CIFAR fue +2,26 [−0,56 a +5,85] y +7,01 [+4,52 a +9,59] pp. La transferencia de esa regla concreta fue más incierta en el principal. [Transferencia y resultados por dominio](artifacts/summary.json)

| Dominio y salidas | Inferencia congelada, principal / réplica | Última visita antes de congelar | Sensor con mapeo verdadero |
|---|---:|---:|---:|
| 20 Newsgroups, 4 | 40,92 / 40,70 % | 60,12 / 60,50 % | 69,63 / 72,21 % |
| UCI HAR, 3 | 73,99 / 66,92 % | 94,00 / 85,03 % | 97,83 / 90,97 % |
| K49, 2 | 79,11 / 80,79 % | 93,29 / 92,34 % | 95,94 / 95,71 % |
| CIFAR-100, 4 | 34,99 / 36,18 % | 46,97 / 47,89 % | 64,34 / 65,72 % |

Los niveles de azar por dominio son 25 %, 33,33 %, 50 % y 25 %, respectivamente. La última columna usa la predicción de categoría nativa del sensor y el mapeo verdadero como referencia informada. En texto y CIFAR se observan pérdidas ya al aprender las reglas y pérdidas adicionales durante las tareas posteriores. En HAR y K49 la adquisición fue mayor y persistió olvido medible. [Resultados por familia](artifacts/summary.json)

Al quitar el replay del organismo dinámico, sustituyendo sus ocho ejemplos por ejemplos actuales para mantener el cómputo, la retención bajó **3,21 [1,63 a 4,81]** y **2,35 [0,46 a 4,31] pp**. La rama única quedó 14,52 y 13,98 pp por debajo del dinámico, una comparación que cambia tanto el enrutamiento como la capacidad efectiva. Por eso añadimos un diagnóstico descriptivo sobre el mismo checkpoint. Intercambiar las rutas de los dos contextos de cada dominio, cuando ambos existían, redujo la retención en **17,49 [15,12 a 19,81] y 16,92 [14,35 a 19,71] pp**. Desactivar sólo la lectura de pesos archivados la redujo en **6,08 [5,29 a 6,91] y 5,77 [4,59 a 6,96] pp**. Son intervenciones sobre pesos congelados, realizadas después de la comparación principal. [Ablaciones de entrenamiento](artifacts/summary.json) · [Intervenciones sobre el checkpoint](analysis/mechanisms.json)

## Cuánto tardó en reaprender

La meta de cada tarea fue quedar como máximo dos puntos por debajo de su última visita de la primera pasada. Se exigieron diez puntos sobre azar en esa visita para considerarla aprendida. Calificaron 378/384 casos en el principal y 374/384 en la réplica. Mediciones en los pasos 0, 1, 2, 4, 8 y 12 permiten estimar el número de ejemplos actuales de gradiente hasta la recuperación. Un caso censurado cuenta como 192 en la media restringida. Las ocho etiquetas disponibles para elegir la rama y los ejemplos de replay se contabilizan aparte y son iguales entre controles de recuperación. [Reglas de puntuación](analysis53.py)

| Tercera pasada sobre las mismas metas | Recuperados, principal / réplica | Ejemplos medios, principal / réplica |
|---|---:|---:|
| Continuación desde los pesos aprendidos | **295/378 · 304/374** | **99,64 · 97,67** |
| Organismo desde cero | 283/378 · 283/374 | 120,72 · 129,16 |
| Misma anatomía, rutas y replay, pesos a cero | 234/378 · 236/374 | 133,29 · 133,82 |

Conservar el organismo ahorró **21,08 [11,04 a 30,69]** y **31,49 [23,87 a 39,33] ejemplos** frente a empezar desde cero. Con la misma anatomía, rutas y replay, conservar los pesos frente a reiniciarlos ahorró **33,65 [24,84 a 43,16]** y **36,15 [27,20 a 45,66]**. La continuación ya alcanzaba la meta al llegar o al reenrutar con soporte en 67 y 73 casos. Al final de los doce pasos, 83 y 70 casos seguían censurados. En el diagnóstico secundario con las mismas metas dinámicas para el fijo, la diferencia dinámica menos fija fue +0,47 [−9,98 a +9,87] y −8,81 [−16,47 a −1,60] ejemplos. La ventaja de los pesos guardados es reproducible. Su atribución exclusiva al crecimiento sigue abierta. [Curvas de recuperación](artifacts/summary.json) · [Metas comunes frente al fijo](analysis/mechanisms.json)

![Retención del organismo frente a los controles y ejemplos para alcanzar la precisión anterior](analysis/phase5_3.png)

## Qué pasó con el veto de riesgo de R13

El umbral elegido en calibración fue 0,35. La calibración contenía sólo tres aciertos robustos de la lectura emparejada, lo que limita su precisión para fijar ese umbral. En 4.608 estados externos nuevos de la arena sintética R13 se ejecutaron 45.300 futuros de acción. La lectura emparejada detectó 9/35 y 12/31 ocasiones en que proteger ganaba en los dos futuros. Con el veto pasaron a 6/35 y 9/31. Las protecciones claramente perjudiciales bajaron de 5 a 3 entre 492 estados y de 4 a 1 entre 475 estados. La pérdida de sensibilidad fue de 8,57 y 9,68 pp y los intervalos de la mejora de falsas decisiones alcanzaron cero. El veto no cumplió el criterio fijado. En los dominios reales fue un control secundario con +0,89 y +0,45 pp de retención media frente al emparejado. El candidato principal sigue siendo la lectura emparejada. [Calibración](artifacts/risk/calibration.json) · [Ensayo de riesgo](artifacts/risk/summary.json)

## Alcance, verificación y cierre

La campaña tiene 1.152 ejecuciones principales de política, 9.216 inferencias congeladas y 27.648 curvas de recuperación, incluidas las dos copias de control. Una implementación independiente reconstruyó **55.296 decisiones, 663.552 pasos de dos cabezales y 165.888 lecturas de pesos**. Se recuperaron los 192 sensores desde checkpoint y se comprobaron 342.480 predicciones sensoriales de experiencia y 127.680 de juez desde los tensores originales, con diferencia máxima cero. Se volvieron a valorar 1.896 futuros completos del estudio de riesgo con el evaluador histórico. Pasaron las **90 pruebas** de 5.3 y R8–R13. Para entrenar los sensores en la 5090 sustituimos el operador de promedio adaptativo cuya derivada CUDA carecía de implementación determinista por la media de los mismos intervalos. Comprobamos valores y gradientes contra el operador original en CPU antes de continuar. [Auditoría](analysis/verification.json) · [Inicio reproducible en Mamba](README.md)

Estos resultados corresponden a clases elegidas y reglas nuevas sobre cuatro corpus ya disponibles en TT1. Los jueces proceden de dos particiones separadas del entrenamiento oficial histórico. Las vidas comparten corpus y preprocesamiento dentro de cada panel. Las conclusiones cubren los lectores y las reglas ensayadas, con la modalidad observable, un reservorio pequeño y los pesos del ADN congelados durante la vida. Quedan abiertas la competitividad en las clasificaciones nativas completas, RL, el ADN que se modifica en línea y la regeneración. La Phase 6 puede partir del checkpoint funcional, las intervenciones de archivo y el control desde cero. [Cierre científico de la Phase 5](../../CIERRE_PHASE_5.md)
