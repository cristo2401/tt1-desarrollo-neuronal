# GALAXY.5.2-R10 · ¿Puede el ADN aprender qué ejemplo pedir?

**Sí, en una prueba donde importa identificar una capacidad con pocas etiquetas.** Con ocho ejemplos por petición, el selector aprendido identificó tres ramas cercanas y reconoció una cuarta regla nueva en **739 de 768 tríos (96,22 %)**. La cobertura resolvió **610 (79,43 %)** y el muestreo aleatorio **304 (39,58 %)**. La ventaja sobre cobertura fue de **+16,80 puntos porcentuales** (IC 95 % de +14,71 a +19,01). El componente que se entrenó fue el selector de ejemplos. La decisión final se tomó comprobando las respuestas de las ramas. [Extensión con tres ramas](THREE_BRANCHES.md) · [Desenlaces e intervalos](analysis/three_branches/summary.json)

**En el organismo que crece y aprende durante doce encuentros, la ventaja global quedó sin demostrar.** Con 16 etiquetas, el selector llegó a **96,65 %** de transferencia y **90,09 %** de retención en el panel principal. En la réplica alcanzó **86,42 %** y **87,05 %**. La diferencia de transferencia frente a selección aleatoria pasó de **+1,49 pp** a **−0,52 pp**. Se conservan la verificación directa de R9 para decidir sobre la estructura y la cobertura como referencia sencilla para elegir ejemplos. [Protocolo primario](PROTOCOL.md) · [Resultados de la campaña](artifacts/summary.json)

## Qué se le enseñó

El ADN dispone de 64 entradas sensoriales sin etiquetar. Recibe las mismas primeras cuatro etiquetas que los controles y luego elige tres lotes de cuatro. Cada política debe pagar exactamente 16 etiquetas distintas por encuentro. Puede calcular qué respondería cada rama residente o archivada y usar las etiquetas que ya pidió. Al terminar, el mismo controlador de R9 decide entre reutilizar, reactivar o crecer. La corriente posterior de entrenamiento y el replay son iguales. La ordenación final de los ejemplos es independiente de la cronología de preguntas. [Implementación de las consultas](active_r10.py) · [Interfaz con el organismo](organism_r10.py)

Se compararon seis formas de adquirir ejemplos. La cobertura reparte preguntas entre las ocho combinaciones observables de señales. El desacuerdo directo consulta donde difieren las dos ramas que mejor explican la evidencia recibida. Los prototipos proponen las dos ramas mediante las representaciones aprendidas en R9. El selector nuevo estima cuánto ayudaría cada etiqueta a reconocer una rama competente o a descubrir que falta una. Como controles se usaron selección aleatoria y desacuerdo desplazado entre entradas. Todos tuvieron el mismo banco y presupuesto de cálculo experimental. [Métodos y controles](PROTOCOL.md)

Para entrenar el selector se construyeron **4.608 estados con 258.048 posibles consultas** sobre ocho lectores TRAIN y 32 funciones orientadas. El objetivo se calculó revelando contrafactualmente cada etiqueta durante el entrenamiento. Las tres redes de 577 parámetros se entrenaron en la RTX 5090. En 576 estados internos reservados, el error cuadrático fue entre 0,0482 y 0,0484 frente a 0,0663 al predecir valor constante. Los cuatro lectores de calibración eligieron el valor aprendido con peso de cobertura 0,15. Los 24 lectores de evaluación son los progenitores externos históricos. Se generaron escenas, asignaciones y secuencias nuevas, incluidas las de la réplica. [Entrenamiento y diagnóstico](artifacts/models/training.json) · [Elección previa a la evaluación](artifacts/selection.json) · [Entorno](artifacts/environment.json)

## Dos ramas cercanas y el valor de una etiqueta

En cada par, dos ramas reales resolvían reglas que diferían en una de ocho combinaciones de entrada. Se presentaron dos peticiones sobre el mismo banco de 64 entradas. El acierto exige elegir la rama correcta para **ambas** peticiones. Las 768 parejas de cada condición pasaron la comprobación independiente de competencia del 90 %. Cada celda de la tabla cuenta pares completos acertados. [Resultados por dificultad y presupuesto](artifacts/summary.json)

| Selección de ejemplos | Cuatro etiquetas | Ocho | Doce | Dieciséis |
|---|---:|---:|---:|---:|
| Aleatoria | 322 | 526 | 638 | 702 |
| Cobertura | 322 | 717 | 768 | 768 |
| Desacuerdo directo | 322 | 768 | 768 | 768 |
| Desacuerdo por prototipos | 322 | 768 | 768 | 768 |
| Valor aprendido | 322 | 766 | 768 | 768 |
| Desacuerdo desplazado | 322 | 587 | 743 | 768 |

Con ocho etiquetas, el valor aprendido aventajó a la cobertura en **+6,38 pp** (IC 95 % de +5,08 a +7,55). A 16, ambos resolvieron los 768 pares y ganaron al azar en **+8,59 pp** (+6,51 a +10,68). Se cumplió el criterio mecanístico frente a aleatorio. La mejora adicional sobre cobertura a 16 fue cero. En una pareja sólo hay dos candidatas y ambos métodos de desacuerdo pueden interrogarlas directamente. [Criterios y resultados](artifacts/summary.json)

En bancos sesgados faltó el caso decisivo en **49 de 768** pares. A 16 etiquetas, el valor aprendido, la cobertura y ambos métodos de desacuerdo resolvieron **718**, frente a **464** del azar. Había 719 bancos con al menos un caso decisivo. En el control donde se retiró deliberadamente ese caso de todo el banco, ninguno de los seis métodos acertó ambas peticiones en ninguno de los 768 pares. [Resultados de los controles](artifacts/summary.json)

## Tres ramas y una petición desconocida

Esta extensión exploratoria se fijó después del resultado de dos ramas. Se usaron nuevas muestras sensoriales para ajustar y comprobar tres ramas por trío. Una regla central y sus dos vecinas difieren en dos entradas decisivas distintas. La cuarta regla combina ambos cambios y está ausente. Una petición se declara nueva cuando ninguna rama acierta todos los ejemplos elegidos. El éxito conjunto requiere resolver correctamente las cuatro peticiones. Se preservó el modelo elegido antes de la evaluación primaria. [Protocolo de la extensión](THREE_BRANCHES.md)

| Método con ocho etiquetas | Acierto en los cuatro pedidos | Acierto medio en las tres reglas conocidas | Detección de la regla nueva |
|---|---:|---:|---:|
| Aleatorio | 39,58 % | 75,69 % | 41,28 % |
| Cobertura | 79,43 % | 92,40 % | 81,12 % |
| Desacuerdo directo | 68,36 % | 94,10 % | 69,79 % |
| Desacuerdo por prototipos | 65,76 % | 92,88 % | 67,19 % |
| **Valor aprendido** | **96,22 %** | **99,39 %** | **97,14 %** |
| Desacuerdo desplazado | 47,66 % | 82,38 % | 62,63 % |

El selector aprendido ganó **+16,02 pp** a cobertura al detectar la regla nueva (IC 95 % de +13,54 a +18,49). A 16 etiquetas resolvió los cuatro pedidos en **759 de 768** frente a **747** de cobertura, +1,56 pp (+0,52 a +2,60). Cumplió los tres criterios fijados para esta extensión. Con bancos sesgados y ocho etiquetas también ganó en acierto conjunto, **79,43 % frente a 61,07 %**, +18,36 pp (+14,97 a +22,01). Allí ambas entradas decisivas estaban disponibles en 684 de los 768 tríos. [Resultados por condición](analysis/three_branches/summary.json)

Elegir las dos candidatas sólo por prototipos dio −2,60 pp en acierto conjunto frente a elegirlas por el ajuste directo al soporte (−6,51 a +1,04) en el panel uniforme a ocho etiquetas. Es plausible que concentrarse en una sola pareja deje sin interrogar otra rama útil. La red de valor incorpora evidencia del comité, del soporte, de los prototipos y de la cobertura. El experimento establece el resultado de ese conjunto. La contribución independiente de cada entrada del predictor requiere una ablación. [Comparaciones pareadas](analysis/three_branches/summary.json)

![Porcentaje de conjuntos identificados por completo según el número de etiquetas disponibles](analysis/etiquetas_y_reconocimiento.png)

Las bandas muestran intervalos del 95 % por linaje. Los puntos a cuatro, ocho y doce etiquetas se calcularon sobre el prefijo disponible de cada petición. En los recorridos completos se solicitaron siempre las 16. El ahorro real que produciría detener el organismo antes sigue pendiente.

## Qué ocurrió durante los doce encuentros

Se ejecutaron **2.304 trayectorias** con dos órdenes por escenario, seis contextos, una o dos ramas residentes y una plaza archivada. La transferencia mide la precisión, tras seleccionar los 16 ejemplos y antes de actualizar los pesos del organismo, cuando una regla reaparece bajo otro lector e identificador. La retención mide la precisión final de los cinco contextos anteriores. Cada celda indica **transferencia / retención**. Los intervalos se calculan sobre 24 diferencias de linaje y no sobre los encuentros individuales. Decisiones selladas (`artifacts/decisions_seal.json`, archivo histórico) · [Medidas por escenario y capacidad](artifacts/summary.json)

| Método | Panel principal | Réplica prospectiva | Banco sesgado | Reglas vecinas |
|---|---:|---:|---:|---:|
| Aleatorio | 95,16 / 89,08 % | 86,94 / 86,30 % | 94,00 / 86,46 % | 98,67 / 93,04 % |
| Cobertura | 96,19 / 89,37 % | 86,93 / 86,97 % | 95,55 / 89,55 % | 99,51 / 93,10 % |
| Desacuerdo directo | 95,68 / 89,08 % | 86,22 / 87,12 % | 95,41 / 89,26 % | 99,64 / 93,48 % |
| Desacuerdo por prototipos | 95,68 / 89,21 % | 86,48 / 87,13 % | 95,41 / 89,37 % | 99,64 / 93,35 % |
| Valor aprendido | **96,65 / 90,09 %** | **86,42 / 87,05 %** | 95,81 / 89,63 % | 99,06 / 92,87 % |
| Desacuerdo desplazado | 96,52 / 89,49 % | 86,48 / 87,15 % | 96,20 / 88,90 % | 99,51 / 92,96 % |

En el panel principal, valor aprendido menos aleatorio dio **+1,49 pp** en transferencia (+0,06 a +3,04), **+1,01 pp** en retención (+0,33 a +1,79) y +0,02 pp en adquisición (−0,04 a +0,09). Frente a cobertura, las diferencias fueron **+0,45 pp** en transferencia (−0,72 a +1,76) y **+0,73 pp** en retención (+0,10 a +1,37). El protocolo pedía al menos +2 pp y +1 pp de transferencia frente a esos dos controles, respectivamente, con límites inferiores positivos. Esos umbrales quedaron incumplidos. [Criterios y contrastes](artifacts/summary.json)

En la réplica, valor aprendido menos aleatorio dio **−0,52 pp** de transferencia (−2,34 a +1,29) y **+0,75 pp** de retención (−0,06 a +1,58). Frente a cobertura dio −0,51 pp de transferencia (−2,19 a +1,23). Los márgenes de conservación y adquisición sí se cumplieron en ambos paneles. El cambio de escenario afectó a todas las políticas. En el principal, el asesor identificó una rama al 90 % en 169 de los 192 encuentros de transferencia del modelo aprendido y éste aprovechó los 169. En la réplica se identificaron 122 y se aprovecharon 121. **La posibilidad de reutilizar también depende de cuáles ramas siguen disponibles al llegar.** Estos conteos dependen de la trayectoria previa y no aíslan por sí solos la causa de la diferencia. [Disponibilidad por política](artifacts/summary.json)

Mantener exactamente los checkpoints del control aleatorio y cambiar sólo las preguntas del encuentro dio −0,33 pp de transferencia inmediata para el valor aprendido en el panel principal (−1,30 a +0,39) y −0,52 pp en la réplica (−1,89 a +0,85). En el banco sesgado, la retención al final del recorrido sí mejoró sobre aleatorio, +3,17 pp para el valor aprendido y +3,09 pp para cobertura. Con ese sesgo, la selección aleatoria cubrió una media de 4,80 combinaciones y ambos métodos llegaron a 7,47. Esto acota cuánto del avance puede explicarse por observar más tipos de entrada. [Intervenciones sobre el mismo estado](artifacts/summary.json)

## Decisión y verificación

**R10 queda completada.** El selector aprendió a conseguir evidencia para resolver la elección entre varias capacidades parecidas y reconocer una petición nueva con pocas etiquetas. Para el control cotidiano del crecimiento mantendría el verificador directo de R9 y usaría cobertura como referencia. La siguiente hipótesis es una parada adaptativa. El organismo podría comprometer una reutilización después de ocho etiquetas cuando la evidencia sea suficiente y reservar hasta 16 para casos ambiguos. La probaría en recorridos completos contra presupuestos fijos de ocho y 16, con un coste explícito por etiqueta y los mismos controles de retención y de crecimiento innecesario. La evidencia actual se refiere a reglas sintéticas de tres señales, con lectores congelados, contexto observable y un máximo de tres ramas previamente entrenadas disponibles. En esta campaña el componente de adquisición se aprendió antes de los recorridos externos. [Diseño del organismo](../PLAN.md)

Se reconstruyeron las **27.648 decisiones estructurales**, se verificaron las **442.368 etiquetas** pagadas en ellas y se recomputaron 151.200 conteos de acierto. Al volver a ejecutar los lectores desde señales crudas, dos de 576 secuencias de adquisición cambiaron un índice. En ambos casos el ejemplo alternativo tenía la misma combinación observable y la misma etiqueta. Las **576 decisiones estructurales** y las **147.456 clasificaciones externas** coincidieron. En el ensayo de tres ramas se revisaron otras 147.456 predicciones por prefijo y se regeneraron 1.152 historias de consulta. Pasaron las 24 pruebas técnicas de R10, las 11 de R9 y las 12 de R8. [Auditoría del organismo](analysis/verification.json) · [Auditoría de consultas y tríos](analysis/extension_verification.json) · [Reproducción](README.md)
