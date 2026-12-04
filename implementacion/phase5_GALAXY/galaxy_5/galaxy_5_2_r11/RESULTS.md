# GALAXY.5.2-R11 · Cuánta evidencia necesita el organismo para actuar

**El organismo pudo tomar decisiones de desarrollo con casi la mitad de las etiquetas de soporte.** Pasó de 16 a 8,08 por encuentro en el panel principal y a 8,05 en la réplica. En ambos cumplió los márgenes previstos de transferencia al llegar, retención final, adquisición y crecimiento evitable. La ventaja de decidir el gasto individualmente frente a **pedir siempre ocho** quedó sin confirmar. El resultado más informativo apareció al enfrentar una tarea parecida a las anteriores que realmente exigía una rama nueva. [Protocolo previo](PROTOCOL.md) · [Resumen sellado](artifacts/summary.json)

## Qué aprendió el ADN

R10 enseñó al ADN a elegir **qué ejemplo pedir**. En R11 se entrenaron dos controladores para decidir **cuándo parar**. Cada uno pudo comprar cuatro etiquetas adicionales después de ocho o de doce. Se ajustaron con 3.840 estados de ocho linajes de entrenamiento. Desde cada estado, copias idénticas probaron qué ocurría al actuar con 8, 12 y 16 etiquetas. Otras 768 instantáneas se reservaron para comprobar el ajuste. Cuatro linajes de calibración eligieron los árboles con un umbral de 0,012 unidades de utilidad por lote de cuatro y seleccionaron ocho como mejor presupuesto fijo. La red neuronal también se evaluó. La adquisición, el decisor estructural y la política de parada quedaron congelados antes de la evaluación externa. Los pesos del organismo siguieron aprendiendo durante cada trayectoria. [Ajuste](artifacts/models/training.json) · [Elección en calibración](artifacts/selection.json)

Cada recorrido comprendió doce encuentros con seis contextos. Dos veces reapareció una regla anterior bajo otro lector sensorial y otro identificador. Se combinaron dos órdenes, una o dos plazas residentes y una plaza archivada, con diez políticas. Los 24 linajes externos aportaron **4.800 trayectorias y 57.600 decisiones**, contando los cinco escenarios. La réplica usó escenas, asignaciones, órdenes y experiencias nuevos de los mismos linajes. Las diferencias se estimaron con 20.000 remuestreos pareados por linaje. [Diseño del entorno](arena_r11.py) · [Auditoría independiente](analysis/verification.json)

## Rendimiento y coste de las consultas

Transferencia es la precisión en la tarea que reaparece, después de elegir la rama y antes de actualizar sus pesos. Retención es la precisión final media en los cinco contextos previos distintos del último. Adquisición es la precisión después de la primera visita a cada contexto. Hubo 1.152 encuentros por política y panel, de los cuales 192 midieron transferencia.

| Política | Etiquetas principal / réplica | Transferencia principal / réplica | Retención principal / réplica | Adquisición principal / réplica |
|---|---:|---:|---:|---:|
| Parada aprendida, árboles | 8,08 / 8,05 | 90,47 / 89,32 % | 87,75 / 87,87 % | 99,84 / 99,81 % |
| Siempre 8 | 8 / 8 | 90,08 / 89,26 % | 87,59 / 87,90 % | 99,84 / 99,81 % |
| Siempre 12 | 12 / 12 | 89,76 / 88,42 % | 87,68 / 87,98 % | 99,84 / 99,85 % |
| Siempre 16 | 16 / 16 | 90,47 / 89,39 % | 87,88 / 88,14 % | 99,89 / 99,85 % |
| Regla de confianza | 8,33 / 8,45 | 90,15 / 89,13 % | 87,80 / 87,72 % | 99,84 / 99,77 % |
| Gasto reasignado entre encuentros | 8,08 / 8,05 | 90,08 / 89,26 % | 87,59 / 87,90 % | 99,84 / 99,81 % |

El ahorro de soporte fue **49,52 %** en el principal (IC 95 % de 49,22 a 49,76) y **49,70 %** en la réplica (49,48 a 49,87). Frente al fijo de 16, las diferencias en puntos porcentuales fueron las siguientes. Un límite inferior de −2 pp era admisible para las tres precisiones.

| Diferencia del controlador frente a 16 | Principal, media e IC 95 % | Réplica, media e IC 95 % |
|---|---:|---:|
| Transferencia | +0,003 [−1,63 a +1,63] | −0,07 [−1,89 a +1,87] |
| Retención | −0,13 [−0,71 a +0,44] | −0,26 [−0,86 a +0,31] |
| Adquisición | −0,045 [−0,13 a 0,00] | −0,044 [−0,11 a 0,00] |
| Crecimiento evitable | 0,00 [0,00 a 0,00] | 0,00 [0,00 a 0,00] |

El ADN construyó en 490 encuentros del principal y en 515 de la réplica. Un asesor externo encontró una rama existente que alcanzaba al menos 90 % en 528 y 537 encuentros, respectivamente. El ADN reutilizó o reactivó en **todas** esas oportunidades. La medida tiene un umbral explícito. Una rama que alcanzara 87 % también podría merecer adaptación.

Para atribuir valor a la parada aprendida, se exigía ganar al menos +0,25 pp de utilidad neta al mejor fijo y al control con el mismo gasto total redistribuido, con ambos límites inferiores positivos en ambos paneles. Frente a ocho fijos, la ganancia fue **+0,247 pp** [−0,006 a +0,563] y **+0,015 pp** [−0,028 a +0,068]. Frente al gasto redistribuido fue **+0,258 pp** [+0,001 a +0,575] y **+0,022 pp** [−0,021 a +0,078]. La primera comparación y la réplica de la segunda quedaron por debajo del criterio. El beneficio más reproducible procede de poder trabajar con un soporte corto. [Contrastes de las diez políticas](artifacts/summary.json)

![Diferencias frente a 16 etiquetas en los recorridos y detección de una regla nueva en la prueba de tres ramas](analysis/parada_adaptativa.png)

## Cuándo compró más evidencia

| Panel | Paró a 8 | Paró a 12 | Llegó a 16 | Casos donde 16 aventajaba a 8 por ≥2 pp de utilidad local |
|---|---:|---:|---:|---:|
| Principal | 1.133 | 16 | 3 | 16. Pidió más en 5 |
| Réplica | 1.142 | 6 | 4 | 22. Pidió más en 3 |

Estas últimas cifras provienen de bifurcar el mismo organismo y evaluar el mismo encuentro con todas las cantidades de evidencia. Llegar a dieciséis también podía empeorar la decisión. Ocurrió en 35 y 34 casos por al menos dos puntos. En los tres escenarios secundarios, el ADN gastó entre 8,01 y 8,07 etiquetas por encuentro y cumplió el criterio de eficiencia frente a 16. La réplica con mayor capacidad residente alcanzó 93,87 % de transferencia y 92,45 % de retención. Con una sola plaza obtuvo 84,78 % y 83,30 %. La capacidad siguió importando aun cuando el gasto en etiquetas fue muy parecido. [Bifurcaciones, escenarios y capacidades](artifacts/summary.json)

| Escenario secundario | Etiquetas | Transferencia | Retención | Construcciones evitables / encuentros |
|---|---:|---:|---:|---:|
| Banco de entradas sesgado | 8,07 | 89,63 % | 87,52 % | 2 / 1.152 |
| Reglas vecinas a una combinación de distancia | 8,01 | 95,21 % | 93,28 % | 0 / 1.152 |
| Reglas con dos o seis combinaciones positivas | 8,06 | 90,29 % | 87,33 % | 0 / 1.152 |

El ahorro del 49–50 % se refiere a las etiquetas solicitadas para decidir la acción estructural. El entrenamiento posterior recibió 192 presentaciones etiquetadas nuevas por visita y 96 adicionales en la primera, antes de disponer de replay. Son 200 de media por visita. Al contar también esas presentaciones, la reducción total respecto a 16 fijas fue **3,67 % y 3,68 %**. Por encuentro hubo 4,08 y 4,05 ensayos virtuales con la parada, frente a cuatro con cada fijo. En 288 estados emparejados, con los sensores ya calculados, un núcleo de CPU tardó en promedio **0,96 ms** con ocho fijas, **1,20 ms** con la parada y **1,21 ms** con dieciséis. La diferencia de la parada frente a dieciséis fue −0,002 ms (IC 95 % de −0,016 a +0,018). Esta medición excluye la latencia de un anotador y la actualización posterior de los pesos. [Mediciones y sensibilidad al coste](analysis/costs.json)

El protocolo valoró cada etiqueta en 0,15 pp de utilidad. Con ese precio, la ventaja neta frente a dieciséis fue +1,13 pp en el principal y +1,05 pp en la réplica. Si el precio se fija en cero para esas mismas políticas, las diferencias fueron −0,06 y −0,14 pp. Frente a ocho fijas y con el precio original se obtuvieron las diferencias de +0,247 y +0,015 pp indicadas arriba. [Sensibilidad con las políticas congeladas](analysis/costs.json)

## Dónde se pierde la decisión de crecer

En cada trío se implantaron tres ramas realmente entrenadas. Se presentaron cuatro peticiones sobre copias del mismo estado, una por rama y otra para una regla nueva próxima a las anteriores. Se publicaron **768 tríos por condición**, incluso cuando al banco le faltaba la entrada que permitía distinguir las reglas. Con banco uniforme, el ADN eligió correctamente la rama en las **2.304 peticiones conocidas**, tanto a ocho como a dieciséis. Ante las 768 peticiones nuevas, la parada aprendida siempre se quedó en ocho y decidió crecer en **17 (2,21 %)**. El fijo de dieciséis creció en **53 (6,90 %)**. La diferencia fue −4,69 pp (IC 95 % de −6,12 a −3,26), por debajo del margen de −3 pp de este diagnóstico. Con el banco sesgado fueron 14 y 26. Al retirar una entrada decisiva, ningún método desplegado acertó las cuatro peticiones de ningún trío. [Resultados del diagnóstico previsto](artifacts/summary.json)

Para localizar la pérdida, se repitió el reconocedor de R10 con exactamente los pesos y las etiquetas que vio el organismo R11. El reconocedor declara novedad si cada rama disponible falla al menos una vez en el soporte. Esta comparación se añadió después de ver los resultados principales. [Diseño del diagnóstico posterior](DIAGNOSTIC.md)

| Banco uniforme, 768 peticiones nuevas | Con 8 | Con 16 |
|---|---:|---:|
| El soporte descartó las tres ramas | 745 (97,01 %) | 768 (100 %) |
| El organismo decidió crecer | 17 (2,21 %) | 53 (6,90 %) |
| El soporte descartó las tres y el organismo reutilizó una | 728 | 715 |
| Tríos enteros que identificó el reconocedor de R10 | 740 (96,35 %) | 762 (99,22 %) |

En este ensayo, la evidencia de novedad ya estaba disponible a ocho etiquetas para la mayoría. Cuando ninguna rama coincide perfectamente, el ADN nativo delega en el modelo que puntúa las acciones, y éste suele preferir reutilizar. El reconocedor estricto también produjo falsas alarmas en 6 de las 2.304 peticiones conocidas a ocho etiquetas y en 7 a dieciséis. Así se entiende cómo pudo rendir bien la selección activa de R10 y a la vez ser infrecuente la construcción en R11. [Diagnóstico con soporte idéntico](analysis/novelty.json)

**Convertir toda incompatibilidad en una orden de construir tuvo un coste medible.** En copias de los estados de los recorridos, se forzó la construcción cuando el soporte descartaba todas las ramas y la política había optado por reutilizar. A igual evidencia y experiencia posterior se produjeron **138 y 108 construcciones adicionales**. En 21 encuentros de cada panel mejoró al menos dos puntos la utilidad local. En **104 y 72** la redujo en al menos dos. Promediado sobre las 1.152 visitas de cada panel, el efecto fue **−1,52 pp** [−2,06 a −1,03] y **−1,20 pp** [−1,74 a −0,71]. Son efectos de una intervención en un encuentro, medidos desde el estado real de partida. Su acumulación a lo largo de otro recorrido sigue abierta. [Bifurcaciones locales](analysis/novelty.json)

## Decisión para la siguiente revisión

R11 cumple el criterio de ahorro con conservación frente a dieciséis. El valor adicional de aprender a repartir las consultas y la detección estructural de novedad quedan pendientes. Ocho etiquetas activas son la referencia práctica más sencilla para estas tareas. La evidencia de transferencia cubre reglas sintéticas de tres señales, con contexto observable y lectores GRID/SET congelados. Cada encuentro entrena el fenotipo. La metaestrategia se ajustó entre tareas de entrenamiento y se evaluó congelada.

**La pregunta que llevaría a R12 es cuándo merece la pena adaptar una rama parecida y cuándo conviene construir para proteger las anteriores.** Desde el mismo estado se pueden comparar reutilización directa, adaptación con protección y construcción, igualando etiquetas, replay y actualizaciones. El objetivo docente debería incluir rendimiento al llegar, coste de aprender, conservación tras encuentros posteriores y coste de capacidad. El control de ocho fijas y el reconocedor estricto de R10 permiten medir por separado si mejora el diagnóstico de novedad y si esa mejora se traduce en decisiones de desarrollo más útiles. El ensayo prospectivo requiere nuevos recorridos y ambos tipos de casos, incluidos los que premian reutilizar una rama imperfecta.

## Verificación

Se reconstruyeron las **57.600 decisiones**, las **583.064 consultas pagadas** y 305.480 conteos de puntuación. Las **11.824 decisiones** que usaron dieciséis coincidieron con la implementación histórica sobre el mismo soporte. Al recalcular los sensores desde las señales crudas, una de 576 secuencias cambió el índice de un ejemplo por otro de la misma combinación y etiqueta. Coincidieron los 576 presupuestos y acciones, y las 147.456 clasificaciones externas comprobadas. En los tríos se recalcularon 46.080 decisiones y se regeneraron 1.440 consultas completas como control. Pasaron las **60 pruebas técnicas** de R8–R11. [Auditoría](analysis/verification.json) · [Reproducción](README.md)

Un control del exportador original se detuvo por redondeo al sumar promedios decimales de gasto en diferente orden. La corrección compara los recibos enteros y confirmó la igualdad exacta en los 240 grupos de linaje, escenario y capacidad. Se conservaron las decisiones originales y los criterios fijados antes de evaluarlas. [Registro de la corrección](REPORTING.md)
