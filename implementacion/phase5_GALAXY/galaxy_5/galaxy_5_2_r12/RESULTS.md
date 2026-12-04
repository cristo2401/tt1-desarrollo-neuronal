# GALAXY.5.2-R12 · Cuándo reutilizar, adaptar o construir

**El ADN aprendido construyó con menos frecuencia y respondió tanto al espacio disponible como a la calidad de las ramas existentes. La superioridad global sobre R11 quedó sin demostrar.** Con ocho etiquetas por visita, la diferencia en la utilidad de doce encuentros fue +0,22 puntos porcentuales (pp) en el panel principal y −0,06 pp en la réplica. En bifurcaciones del mismo estado sí hubo una ventaja reproducible para escoger acciones de desarrollo a corto plazo. El límite que queda es convertirla en mejor aprendizaje acumulado. [Protocolo previo](PROTOCOL.md) · [Resultados por linaje y política](artifacts/summary.json)

## Qué se aprendió y cómo se probó

El ADN pudo reutilizar o despertar una rama y entrenarla de la forma habitual, adaptar una rama existente limitando cuánto cambiaban sus respuestas al replay de otros contextos, o construir una rama nueva que competía por espacio residente y de archivo. Tanto reutilizar como adaptar actualizan pesos. La palabra **adaptación** en las tablas designa la actualización con protección explícita del replay. Esa opción usa los mismos parámetros, ocho etiquetas de soporte, doce actualizaciones y datos de entrenamiento que la reutilización ordinaria. [Implementación de las acciones](development.py)

Se evaluaron todas las acciones disponibles en 3.840 estados docentes procedentes de ocho linajes, para un total de **19.294 alternativas de entrenamiento**. Se reservaron otros 768 estados con 3.890 alternativas como comprobación interna. Los gemelos compartieron pesos iniciales y experiencia. El objetivo largo valoraba la precisión al llegar, la velocidad de aprendizaje, la conservación inmediata y la de los contextos conocidos tras hasta dos visitas posteriores. La política de continuación de los gemelos era R11. Cuatro linajes de calibración eligieron el conjunto de tres redes neuronales con un margen de 1,5 pp para apartarse de R11. Para el objetivo corto eligieron árboles con un margen de 0,5 pp. También se probó el objetivo corto con la arquitectura y el margen del largo. [Entrenamiento](artifacts/models/training.json) · [Calibración](artifacts/selection.json) · [Comparación emparejada](EVALUATION.md)

En el exterior se usaron 24 linajes sensoriales históricos con escenas, secuencias y asignaciones nuevas. El principal y la réplica comparten ascendencia, con experiencias generadas de forma independiente. En cada recorrido reaparecen seis contextos durante doce encuentros. En dos contextos nuevos se pide una función aprendida bajo otro lector sensorial. Nueve políticas recibieron **exactamente los mismos ocho ejemplos por visita**, elegidos por la adquisición activa de R10 en un organismo de referencia. Además, R12 y R11 recorrieron ambos paneles adquiriendo cada uno su propio soporte. Se ejecutaron **4.320 recorridos con soporte emparejado y 384 autónomos**. Los intervalos se obtuvieron con 20.000 remuestreos pareados de los 24 linajes. [Diseño del entorno](world_r12.py) · [Auditoría](analysis/verification.json)

## Resultados de los recorridos completos

Cada pareja de cifras indica **principal / réplica**. La transferencia es la precisión al reconocer una función anterior en un contexto nuevo antes de actualizar pesos. La retención se mide al terminar, en los cinco contextos anteriores distintos del último. La adquisición se mide tras la primera visita a cada contexto.

| Política | Utilidad J | Transferencia | Retención final | Adquisición | Visitas con construcción |
|---|---:|---:|---:|---:|---:|
| R12, objetivo largo | 94,31 / 93,70 | 93,27 / 93,55 % | 91,38 / 89,52 % | 99,59 / 99,68 % | 28,30 / 27,95 % |
| R11, ocho etiquetas | 94,09 / 93,75 | 92,94 / 93,30 % | 91,27 / 90,00 % | 99,87 / 99,86 % | 39,41 / 36,72 % |
| Objetivo corto calibrado | 93,78 / 93,61 | 93,53 / 93,61 % | 90,24 / 90,12 % | 99,01 / 98,67 % | 26,56 / 26,39 % |
| Proteger siempre que lo permita la elección R11 | 93,54 / 93,16 | 91,97 / 92,86 % | 91,84 / 90,15 % | 98,79 / 98,60 % | 39,84 / 39,06 % |
| Construir si ninguna rama acierta todo el soporte | 93,26 / 93,24 | 92,55 / 93,43 % | 89,76 / 88,96 % | 99,89 / 99,86 % | 52,00 / 50,78 % |

J, expresada sobre 100 puntos, combina 30 % de transferencia, 35 % de retención, 20 % de precisión al cuarto paso y 15 % de adquisición al paso doce. Se descuentan 1,5 puntos multiplicados por la fracción de visitas en que se construyó. La comparación principal exigía una ganancia de al menos +0,50 pp con límite inferior positivo en los dos paneles, además de conservar las capacidades. [Definiciones y umbrales](PROTOCOL.md)

| R12 menos R11 | Principal, pp e IC 95 % | Réplica, pp e IC 95 % |
|---|---:|---:|
| Utilidad J | +0,22 [−0,48 a +0,92] | −0,06 [−1,03 a +0,87] |
| Transferencia | +0,33 [−1,37 a +2,09] | +0,25 [−2,10 a +2,46] |
| Retención | +0,11 [−0,77 a +0,85] | −0,47 [−1,58 a +0,61] |
| Aprendizaje al cuarto paso | −0,22 [−0,37 a −0,09] | −0,35 [−0,63 a −0,11] |
| Adquisición al paso doce | −0,28 [−0,45 a −0,13] | −0,18 [−0,31 a −0,07] |
| Visitas con construcción | −11,11 [−13,63 a −8,77] | −8,77 [−11,02 a −6,60] |

La reducción de construcciones se repitió con claridad, de **454 a 326** en el principal y de **423 a 322** en la réplica, sobre 1.152 encuentros por panel. Los dos sistemas alcanzaron el mismo máximo físico de dos ramas residentes y una archivada. R12 evitó construir en las 505 y 509 oportunidades respectivas en que el asesor externo encontró una rama que ya alcanzaba al menos 90 %. La adquisición se mantuvo por encima de 99,5 %, con una pequeña pérdida frente a R11. En la réplica, el límite inferior de transferencia quedó en −2,10 pp frente al margen permitido de −2,00 pp. Con adquisición autónoma, las diferencias de J fueron +0,31 [−0,37 a +1,01] y −0,03 [−0,90 a +0,74] pp. [Contrastes y conteos](artifacts/summary.json)

El objetivo largo superó al corto en +0,52 pp [+0,04 a +1,01] en el principal y +0,09 [−0,44 a +0,59] en la réplica. Al igualar arquitectura y margen fueron +0,71 y +0,05 pp. El mejor control sencillo en calibración fue proteger la opción de R11. Frente a él, R12 ganó +0,77 pp [+0,04 a +1,51] y +0,54 [−0,37 a +1,53]. Ninguna de las dos atribuciones cumplió el criterio de repetición. Al suprimir la construcción salvo cuando no había rama, J cayó 20,64 y 18,89 pp respecto al controlador largo. En estas condiciones, poder construir sigue siendo importante aunque convenga hacerlo con menor frecuencia. [Controles y ablaciones](artifacts/summary.json)

![Diferencias de rendimiento frente a R11 y construcción al cambiar la capacidad y la cercanía de la rama](analysis/decisiones_r12.png)

### Sensibilidad

| Escenario secundario | J de R12 | Diferencia de J frente a R11, pp e IC 95 % | Diferencia en construcción |
|---|---:|---:|---:|
| Dos reglas nuevas cercanas a las antiguas | 95,60 | +0,67 [−0,32 a +1,60] | −11,81 pp |
| Reglas nuevas equilibradas | 91,95 | −0,16 [−0,94 a +0,58] | −8,07 pp |
| Banco de consultas sesgado | 93,38 | −0,21 [−0,97 a +0,57] | −10,07 pp |

Al dar coste cero a construir, sin cambiar las políticas, las diferencias globales de J frente a R11 pasan a +0,05 y −0,19 pp. Duplicar el coste las lleva a +0,38 y +0,08 pp. La cifra de ahorro describe decisiones y ocupación lógica. El experimento no midió un ahorro de tiempo o VRAM. [Sensibilidad al coste y a la capacidad](artifacts/summary.json)

## Qué hace ante tareas conocidas, cercanas y lejanas

En una arena separada se instalaron ramas realmente entrenadas. Se probaron 3.840 peticiones, cada una seguida por dos encuentros con tareas anteriores. El juez comparó los desenlaces de todas las opciones desde idénticos pesos. Con tres ramas instaladas, el reconocedor estricto detectó el **95,83 %** de las novedades cercanas. R12 reutilizó una rama en **475 de 480** de esos casos y construyó en cinco. En ese mismo escenario, su utilidad fue **+13,60 pp** [13,06 a 14,18] frente a construir ante toda incompatibilidad. R11 consiguió la misma utilidad local media que R12 en este contraste. Ante novedades lejanas, R12 construyó en **468 de 480** y el control estricto en las 480. La construcción fue la mejor clase por al menos un punto en todas esas peticiones lejanas. En tareas conocidas con tres ramas, R12 escogió la fuente correcta en 1.438 de 1.440 peticiones. [Ensayo de ramas implantadas](artifacts/summary.json)

Con una sola rama instalada, ésta ya resolvía aproximadamente 75 % de la tarea cercana. R12 construyó en 341 de 480 casos, reutilizó en 96 y adaptó con protección en 43. El mejor desenlace retrospectivo favorecía claramente proteger en 94 casos, construir en 126 y reutilizar en 86. El resto quedó a menos de un punto entre las dos mejores clases. Esa comparación cambiaba simultáneamente la cercanía de la mejor rama y el espacio disponible, lo que motivó cruzar ambos factores. [Diagnóstico de decisiones](artifacts/summary.json)

### Capacidad y compatibilidad por separado

Un estudio posterior con **1.536 decisiones en escenas nuevas** mantuvo dos ramas, la tarea, los ocho ejemplos y los pesos de cada composición emparejados entre presupuestos. Al variar capacidad se modificó si las dos fuentes cabían como residentes o si una tenía que permanecer archivada. Al variar cercanía se introdujo una segunda rama más útil, manteniendo el número de ramas. Las consultas se eligieron por cobertura común. [Diseño factorial](FACTORIAL.md)

| Precisión inicial de la mejor rama | Construcción con el almacén lleno | Construcción con una plaza libre | Efecto de disponer de esa plaza |
|---|---:|---:|---:|
| 74,94 % | 6,77 % | 34,64 % | +27,86 pp [+23,70 a +32,03] |
| 87,42 % | 2,34 % | 7,03 % | +4,69 pp [+2,86 a +6,51] |

Con una plaza libre, introducir una rama más cercana redujo la construcción en **27,60 pp** [−31,25 a −23,96]. El control estricto construía en 99,74 % o 91,41 %, respectivamente, en ambas capacidades. Dar más espacio también mejoró objetivamente la utilidad de construir frente a la mejor alternativa existente, entre +6,33 y +6,43 pp según la cercanía. En las cuatro celdas, la mejor alternativa existente conservó mayor utilidad media. Hay evidencia de sensibilidad del ADN a la capacidad y a la compatibilidad. Todavía queda margen para calibrar cuánto debe pesar cada señal. [Resultados factoriales](analysis/capacity_similarity/summary.json)

## Por qué mejora la decisión local y apenas cambia el resultado global

Se bifurcaron 576 estados del controlador largo en cada panel. Con el mismo soporte, entrenamiento y continuación R11, elegir como R12 ganó **+1,07 pp** de utilidad local sobre elegir como R11 en el principal [0,61 a 1,61] y **+0,84 pp** en la réplica [0,52 a 1,24]. El ADN reconoció 97 de 104 y 101 de 107 ocasiones claras de construir. En cambio, dejó pasar las 9 y 5 ocasiones claras de adaptación protegida. En ambos recorridos completos sólo eligió esa protección **1 y 3 veces**. Retirarla del menú cambió J en +0,06 y −0,003 pp para el modelo con acceso a protección. [Bifurcaciones y ablaciones](artifacts/summary.json)

Se fijó después un seguimiento independiente. En **768 estados nuevos**, R11 y R12 eligieron acciones distintas 103 veces. Se intervino sólo sobre esa primera decisión y se siguieron ambas copias hasta completar los doce encuentros. Cada comparación se repitió bajo continuaciones R11 y R12, con los mismos ejemplos. [Protocolo del seguimiento](FOLLOWUP.md)

| Efecto de la primera decisión R12 frente a R11 | Continuación R11, pp e IC 95 % | Continuación R12, pp e IC 95 % |
|---|---:|---:|
| Utilidad docente a dos visitas | +1,03 [+0,78 a +1,32] | +0,96 [+0,75 a +1,20] |
| Utilidad docente usando retención al final | +1,07 [+0,82 a +1,37] | +1,04 [+0,82 a +1,27] |
| Retención final de los contextos conocidos al decidir | +0,05 [−0,07 a +0,18] | −0,07 [−0,43 a +0,20] |
| Utilidad J del recorrido completo | +0,09 [−0,01 a +0,22] | +0,10 [−0,10 a +0,27] |

La ventaja persiste si se extiende el horizonte **dentro de la métrica docente**. El beneficio medido con el objetivo final de la tesis es mucho menor y su intervalo incluye cero bajo ambas continuaciones. La primera métrica valora cada llegada e incluye la protección inmediata. J valora específicamente la transferencia en dos reapariciones y la retención al final. Los resultados señalan una diferencia entre los objetivos. Aumentar por sí solo la longitud de las bifurcaciones tiene poco respaldo como solución. [Seguimiento hasta el encuentro doce](analysis/continuation/summary.json)

La escasez de adaptación protegida tampoco se explica sólo por el margen de 1,5 pp. En las 14 oportunidades claras de los recorridos, quitar el margen habría bastado para elegirla una vez. En las 96 oportunidades claras del diagnóstico controlado la habría elegido 26 veces, frente a las 19 efectivas. El predictor suele dar el primer lugar a otra clase incluso antes de aplicar ese margen. [Auditoría de la protección](analysis/continuation/summary.json)

## Decisión científica

**R12 queda completada como experimento. Mantendría R11 como referencia de rendimiento global.** R12 aporta un controlador que reduce construcciones y usa señales de capacidad y compatibilidad, además de un procedimiento para saber cuándo se equivocó ante alternativas reales. Las comparaciones se refieren a reglas sintéticas de tres señales, lectores GRID/SET congelados, contexto observable y un máximo de tres ramas almacenadas. Las mediciones cuantifican aprendizaje del fenotipo y decisiones de un ADN entrenado previamente entre tareas.

La siguiente hipótesis dentro de GALAXY.5 sería entrenar al ADN sobre **el cambio que una acción causa en J al final del recorrido**, y contrastarlo con el objetivo docente actual usando la misma arquitectura. En TRAIN convendría incluir más estados donde la protección realmente supera a reutilizar y construir, y conservar fuera de muestra su frecuencia natural. Esto permitiría averiguar si la acción protegida era difícil de valorar o si apenas aportaba valor en el régimen habitual.

## Comprobaciones y reproducción

La auditoría reconstruyó **56.448 decisiones**, 112.896 instantáneas y 451.584 etiquetas de soporte contabilizadas por decisión. Verificó 192.864 conteos de precisión y reprodujo las 5.760 decisiones de referencia desde el R11 original. Al recalcular los sensores desde escenas crudas coincidieron las 576 decisiones autónomas, sus índices de consulta y las 147.456 clasificaciones comprobadas. En las pruebas de ramas implantadas se revisaron 34.560 elecciones de políticas y 21.120 desenlaces de alternativas. En las dos extensiones se recalcularon los efectos pareados desde resultados por estado y, para el seguimiento, desde las instantáneas de las 412 continuaciones intervenidas. Pasaron las **70 pruebas técnicas** de R8–R12. [Verificación principal](analysis/verification.json) · [Verificación de las extensiones](analysis/extension_verification.json) · [Reproducción](README.md)

La primera exportación se detuvo porque el esquema JSON exige claves de texto para los identificadores de contexto. El exportador corregido conserva sus valores tras comprobar la conversión de ida y vuelta. Todos los modelos y las decisiones ya estaban sellados. [Registro de la corrección](EXPORT.md)
