# GALAXY.2 R1.3 P1 Interpretación conjunta de los resultados

Fecha: 15 de octubre de 2026.

La tanda terminó y aporta evidencia favorable de que la búsqueda con primitivas descubre
programas útiles, incluidos algunos que aprovechan información del episodio anterior. También
aporta evidencia de interferencia: mejorar la tarea nueva no asegura conservar ni recuperar
mejor una capacidad anterior. **No demuestra superioridad general de MAP-Elites, memoria
continua resuelta ni un pase a GALAXY.3.**

El siguiente paso aconsejable es una revisión experimental focalizada de GALAXY.2, con controles
estáticos de mejor cobertura, anclas realmente aprendidas y evaluación separada de memoria,
adquisición y riesgo. Repetir la misma campaña más tiempo no resuelve esas limitaciones de diseño.

## Muestra e integridad

Se completaron los 288 linajes previstos: doce mecanismos procedurales, seis métodos y cuatro
semillas de búsqueda. Hubo 147.456 evaluaciones cortas válidas únicas dentro de sus respectivos
linajes, 27.648 promociones medias y 4.608 largas. Esas cifras no representan otros tantos
programas distintos globales ni réplicas estadísticas independientes. La unidad de análisis
sigue siendo el linaje de búsqueda; las ocho semillas internas de entrenamiento se promedian.

La recuperación P1 conserva exactamente los resultados científicos de los 209 linajes completos
anteriores, según la auditoría de recuperación. No es una nueva réplica. La revisión actual
verificó nuevamente hashes de código y análisis congelados, la matriz completa, la integridad de
los atlas, la selección previa de campeones y la correspondencia con los resultados posteriores.

No hubo trabajos pendientes ni trabajadores fallidos al terminar. Sí quedaron **53 rechazos
numéricos de candidatos**, todos en evolución regularizada: 15 cortos, 36 medios y dos largos.
Los últimos dos niveles conservaron su presupuesto sin reemplazar promociones fallidas.
Confundir esos rechazos con cero fallos numéricos ocultaría evidencia importante del buscador.
Todos los campeones congelados fueron evaluables.

Esta interpretación no ejecutó entrenamiento, no modificó el protocolo congelado y no mezcla
pilotos, calibraciones o revisiones anteriores con la muestra actual. El código nuevo de análisis,
sus entradas con hashes y los resultados derivados están disponibles en
[review.json](../artifacts/r1_3_p1_interpretation/review.json).

## Utilidad de los programas y comparación con estáticos

Las diferencias de precisión se expresan en puntos porcentuales, pp: +0,01 de precisión equivale
a +1 pp. Cada método tiene 48 campeones seleccionados en el panel interno largo, antes de abrir
frozen. Las dos columnas de estáticos son análisis descriptivos de los casos con control factible;
sus denominadores distintos impiden tratarlas como comparaciones completas equivalentes.

| Buscador | Frente a NOOP, 48 linajes | Frente a estático por parámetros | Frente a estático por MAC |
|---|---:|---:|---:|
| Caminata de mutaciones | +3,81 pp | +3,12 pp, 27/48 | +3,22 pp, 45/48 |
| Aleatorio uniforme | +3,06 pp | +1,61 pp, 25/48 | +2,56 pp, 43/48 |
| MAP con descriptor aleatorio | +2,36 pp | +1,73 pp, 30/48 | +1,87 pp, 41/48 |
| Enumeración | +2,29 pp | +1,55 pp, 39/48 | +1,41 pp, 45/48 |
| Evolución regularizada | +1,95 pp | +1,51 pp, 22/48 | +1,34 pp, 39/48 |
| MAP-Elites | +1,94 pp | +0,72 pp, 23/48 | +1,02 pp, 41/48 |

La comparación principal prefijada MAP−NOOP resulta **+1,94 pp**, con intervalo bootstrap
jerárquico ajustado por los siete contrastes de **[+0,09; +4,87] pp**. Es una señal favorable
dentro de esta colección de tareas, con límite inferior pequeño. El intervalo es aproximado,
de nivel nominal 99,29%; no convierte una campaña de descubrimiento en confirmación externa.
MAP mejora en 34/48 linajes, empeora en 13 y empata en uno. Su mediana es +0,68 pp.

La caminata es el mejor promedio observado y mejora en 39/48 linajes. Sus señales no se limitan a
SET_COPY: obtiene +9,95 pp en GRID_LOCAL y +9,57 pp en SET_BINDING, frente a NOOP, con cuatro
semillas por mecanismo. En SEQUENCE_LAG obtiene −0,43 pp. Es una base prometedora para conservar
en el atlas y un competidor obligatorio en la próxima comparación, **no un ganador confirmatorio
elegido retrospectivamente**. No se evaluó su transferencia contextual en esta tanda: esa prueba
estaba reservada por protocolo a los campeones MAP.

### Por qué faltan controles

En MAP faltan 25 controles por parámetros y siete por MAC. No son entrenamientos pendientes:
la familia estática usada no encuentra un equivalente dentro de las tolerancias fijadas, 1% en
parámetros y 5% en MAC. El control tiene dos capas afines, con `97 × ancho + 48` parámetros.

Los 25 casos sin control paramétrico incluyen ocho programas con cero parámetros propios,
uno con 768, uno con 1.152, cuatro con 1.536 y once con 2.304. Para estos últimos, el control
más cercano difiere 1,085%, fuera del umbral. Los siete casos sin control de MAC tienen cero
MAC contabilizados. **Cero parámetros del programa no significa organismo sin pesos, y cero
MAC no significa cero operaciones, latencia o energía.**

Las medias positivas entre controles disponibles son evidencia parcial, condicionada por qué
programas pudieron igualarse. No se imputan éxitos a los ausentes, no se relajan tolerancias
después de observar resultados y no se rellenan parámetros inútiles para aparentar igualdad.
El matching de bloques tampoco iguala el coste total de buscar una arquitectura ni el tiempo
real de ejecución.

## Qué demuestra la búsqueda de diversidad

MAP ocupa en promedio 14,91% de las 64 celdas del descriptor, frente a 14,19% de uniforme y
12,57% de caminata. Su QD-score es 0,001491, frente a 0,001610 de uniforme y 0,001514 de caminata.
El QD suma la mejor calidad positiva por celda y divide por 64; no es precisión ni porcentaje
de capacidades resueltas. La cobertura cuenta celdas evaluadas calificadas, no mecanismos útiles
confirmados. El descriptor mide alcance en inicialización y un proxy estructural de no linealidad.

Los cuatro intervalos ajustados MAP frente a uniforme, caminata, evolución y descriptor aleatorio
incluyen cero. **No está establecida la superioridad del buscador MAP ni la utilidad diferencial
de su descriptor actual.** Tampoco se ha demostrado equivalencia entre métodos. La existencia de
piezas útiles y la superioridad de un método de búsqueda son preguntas distintas.

## Memoria episódica y uso efectivo del estado

Se evaluaron los 72 campeones episódicos sin actualizar pesos, en 1.024 ejemplos nuevos por
linaje: estado natural, reiniciado y permutado entre episodios. Las ocho permutaciones y ocho
checkpoints internos no se cuentan como nuevas semillas de búsqueda. Los 576 checkpoints NOOP
fueron invariantes a las intervenciones, también en el cambio de logits al reiniciar el estado.

| Método | Campeones con estado, de 12 | Con diferencia natural−permutado positiva | Diferencia media natural−permutado |
|---|---:|---:|---:|
| Enumeración | 1 | 0 | 0,00 pp |
| Aleatorio uniforme | 7 | 3 | +0,76 pp |
| Caminata | 4 | 2 | +0,57 pp |
| Evolución regularizada | 8 | 4 | +0,85 pp |
| MAP-Elites | 3 | 1 | +0,74 pp |
| Descriptor aleatorio | 7 | 2 | +1,07 pp |

En total, 30/72 escriben estado y 12/72 muestran una diferencia media positiva al preservar la
correspondencia episódica. En los otros 18 con estado, reiniciarlo no cambia los logits en los
paneles medidos. **Escribir estado no equivale a usarlo.** Los doce signos positivos tampoco
equivalen a doce descubrimientos estadísticamente confirmados.

Un caso especialmente informativo, identificado descriptivamente después de abrir los resultados,
es el campeón MAP de SEQUENCE_EPISODIC del linaje 172. Su precisión de segunda llamada es 59,62%,
frente a 50,79% con estado permutado: **+8,83 pp**; reiniciar resta 8,13 pp y supera al NOOP
en 4,52 pp. La dirección natural−permutado es positiva en sus ocho entrenamientos internos.
Su programa compone TANH, multiplicación y suma de estado, skip, proyección lineal y escritura.
Esto es evidencia concreta de dependencia útil de información de la llamada anterior, no sólo
de presencia sintáctica de memoria.

La media sobre los 72 campeones es mucho más modesta: +0,66 pp natural−permutado y +0,42 pp
frente a NOOP en la segunda llamada. La precisión de segunda llamada es 57,69%, frente a 71,97%
en la primera, localmente respondible. Superar 50% por sí solo no prueba memoria: la consulta
actual contiene información parcial y el NOOP alcanza 57,27% sin estado.

Reinicio y permutación responden preguntas distintas. En un campeón de SET_EPISODIC de evolución,
reiniciar resta 13,65 pp, pero permutar sólo 0,25 pp: el gran efecto del reset no demuestra por
sí solo recuerdo específico del episodio; también cambia la distribución del estado recibido.

La conclusión es **capacidad demostrada en algunos programas, descubrimiento todavía poco
consistente**. Son episodios de dos llamadas, no retención de tareas durante una vida, recuperación
de engramas, memoria extensa ni aprendizaje de una política de crecimiento.

## Transferencia de estructura y ciclo A a B a A

Se probaron 48 campeones MAP en tres receptores cada uno: ancho 16 antes del cuerpo, ancho 16
después y ancho 32 después. Los 144 pares están anidados en 48 linajes; primero se promediaron
los tres receptores por linaje para estimar incertidumbre.

La estructura del programa se reutiliza, **sus pesos entrenados no se transfieren**. El receptor
aprende A con la rama inactiva durante 128 actualizaciones. Después se clona el padre, se inserta
la rama neutral en el candidato y ambos brazos aprenden B durante 128 pasos. Finalmente se mide
A sin actualizar y se reaprende A durante 64 pasos. A y B tienen funciones objetivo distintas
pero el mismo layout e interfaz de ocho tokens y 48 características, con salida binaria. No son
transferencias entre texto real, imágenes y RL ni entre entradas y salidas incompatibles.
Además, A nunca es episódica en este protocolo: no se midió conservar una habilidad de memoria
episódica previamente dominada mientras se aprende otra tarea.

| Medida | Candidato menos NOOP | Intervalo exploratorio 95% |
|---|---:|---:|
| Precisión en B después de adaptación | +2,44 pp | [+0,59; +5,10] |
| Retención de A después de B | −0,48 pp | [−1,85; +0,38] |
| AUC normalizada al reaprender A | −0,42 pp de AUC | [−1,08; +0,07] |
| Precisión final al volver a A | −0,10 pp | [−0,42; +0,22] |
| Daño de lesión en A, positivo significa más daño | +0,18 pp | [−0,49; +0,70] |
| AUC de reparación después de lesión | −0,34 pp de AUC | [−0,83; +0,05] |

Estos intervalos son análisis posteriores, aproximados y sin ajuste por múltiples contrastes;
no sustituyen los contrastes principales congelados. Se remuestrean doce mecanismos y cuatro
semillas con 20.000 iteraciones. Los intervalos que incluyen cero no prueban ausencia de efecto.
La AUC es la precisión media integrada sobre las evaluaciones durante el presupuesto de pasos;
no es AUC ROC ni una medición directa de segundos o tiempo hasta alcanzar un objetivo.

Las medias absolutas ayudan a interpretar el ciclo: A empieza en 54,87%; después de B queda
en 52,34% con candidato y 52,81% con NOOP. Al terminar el retorno a A, llegan a 55,43% y 55,53%.
Hay reaprendizaje en ambos brazos, pero no una ventaja media del programa en conservar o recuperar A.

### La comparación con empezar desde cero

El candidato obtiene +3,02 pp de AUC frente al receptor fresco, pero NOOP obtiene +3,44 pp
frente a ese mismo receptor fresco con arquitectura candidata. Por identidad de los contrastes,
la ventaja atribuible al candidato frente a NOOP es −0,42 pp, no +3,02 pp.
El receptor fresco sólo recibe 64 pasos; los otros tienen 128 pasos previos en A y 128 en B,
además del retorno. La comparación con scratch caracteriza reutilización de historia bajo ese
presupuesto de retorno, **no eficiencia con igual cómputo total ni superioridad de una memoria
estructural específica**. No hay un segundo scratch exclusivo de arquitectura NOOP.

### Interferencia y anclas débiles

La ganancia en B está concentrada: SET_COPY aporta +13,74 pp y SET_COMPOSITION +6,53 pp;
sin esos dos mecanismos, los diez restantes promedian +0,90 pp. GRID_DISTANT y GRID_MULTISCALE
tienen efectos medios negativos en B. Los datos no sostienen una mejora homogénea por familia.

El linaje 148 de SET_COPY muestra claramente el intercambio: mejora B en +22,46 pp frente
a NOOP, pero retiene A, que es SET_COMPOSITION, 18,88 pp peor. A había alcanzado 73,44%; tras
B cae a 47,20% con candidato y a 66,08% con NOOP. El beneficio en la tarea nueva no compensa
automáticamente ese daño. Es un caso ilustrativo elegido después del análisis, no un efecto medio.

Además, la mediana de precisión de A antes del cambio es **50,78%**, y 35/48 linajes están por
debajo de 55%, promediando receptores. Ese 55% es un descriptor posterior, no un criterio de
exclusión: se mantienen todos los linajes. Muchas anclas apenas se aprendieron, por lo que su
aparente conservación o reparación es poco informativa. Hace falta calibrar tareas de anclaje
que realmente se dominen antes de poner a prueba cuánto se olvidan.

Los tres receptores tienen ganancia media positiva en B y efectos medios negativos en retención
y AUC de retorno. El ancho 32 después del cuerpo obtiene +1,72 pp en B y −0,81 pp de retención,
frente a +2,91 y −0,36 pp del ancho 16 antes del cuerpo. Esto no establece que uno sea siempre
mejor; sí justifica estudiar compatibilidad según ubicación y receptor.

## Daño y reparación no equivalen todavía a regeneración

La lesión pone a cero una máscara aleatoria del 20% de los parámetros del receptor, incluidos
cuerpo y readout, con la misma máscara en los twins. **No lesiona el programa implantado** y
no representa perder el 20% de todos los parámetros de ambos organismos. Se aplica después
de aprender B y se evalúa sobre A, que puede estar ya deteriorada.

El daño medio en A es 0,83 pp con candidato y 0,65 pp con NOOP. En 18/48 linajes el candidato
incluso mejora en A tras la lesión, promediando receptores. Esto puede reflejar interferencia,
ruido de evaluación o capacidades previas débiles; no acredita regeneración. La reparación
termina en 54,69% frente a 54,90% de NOOP y su ventaja de AUC no está establecida.

La prueba es útil como diagnóstico inicial, pero no demuestra reparación superior, recuperación
de módulos eliminados ni reconstrucción del conocimiento por el genoma.

## Conclusión conjunta para el proyecto

| Pregunta | Conclusión de esta tanda |
|---|---|
| ¿Las primitivas producen piezas útiles? | Sí hay evidencia favorable frente a NOOP y parcial frente a estáticos disponibles. |
| ¿Pueden utilizar información entre llamadas? | Sí, en algunos programas; no de forma consistente en todos los linajes. |
| ¿MAP-Elites es el mejor buscador? | No está establecido; caminata y uniforme son referencias fuertes. |
| ¿La estructura sirve en otro receptor? | Hay ganancia media en B dentro de la misma interfaz, con heterogeneidad. |
| ¿Recuerda y reaprende mejor que NOOP? | No está demostrado; los efectos medios actuales son pequeños y negativos. |
| ¿Resiste daño o regenera mejor? | No está demostrado con estas lesiones y anclas. |
| ¿Se cierra GALAXY.2 o se pasa a GALAXY.3? | No según los criterios vigentes. |

El atlas ya contiene señales aprovechables de utilidad, inactividad del estado, interferencia,
coste y rechazo numérico. Su valor no depende de que todos los programas ganen. Pero la cobertura
contextual se limita a campeones MAP: no es todavía una distribución amplia de piezas, fracasos
y lugares de implantación con la que afirmar que un modelo de compatibilidad aprenderá de forma
fiable. También faltan ablaciones causales de vecindario e interacciones para atribuir las mejoras
a mecanismos espaciales o de atención, y no sólo a capacidad o transformaciones genéricas.

Esta tanda evalúa arquitecturas candidatas fijas durante cada entrenamiento y su implantación.
No ejecuta aún un organismo que decida continuamente crecer, competir, podar y consolidar durante
su vida. Esos objetivos siguen correspondiendo a los niveles posteriores de GALAXY.

## Próxima revisión recomendada sin ejecutarla

1. **Cerrar la comparación de recursos.** Ampliar prospectivamente la familia de controles para
   cubrir programas sin parámetros y tamaños que la malla actual no representa, sin parámetros
   ficticios. Mantener separados parámetros, MAC, operaciones elementales y latencia; si un match
   no existe, informar una frontera de recursos y una limitación, no una victoria. Congelar controles
   y criterios antes de una evaluación nueva.
2. **Calibrar adquisición de A y lesión en datos de desarrollo.** Elegir anclas aprendibles,
   dominio mínimo previo y presupuesto máximo definidos de antemano. Registrar también fallos
   de adquisición. Comprobar que el daño reduce una capacidad previamente adquirida y distinguir
   lesión del receptor, del programa y del conjunto. No escoger a posteriori sólo lesiones favorables.
3. **Separar memoria de precisión agregada.** Comparar el criterio actual con uno que mida segunda
   llamada, dependencia del episodio correcto y coste de estado en paneles internos. Mantener
   evaluación nueva sellada, controles sin lectura/escritura y permutación. Extender progresivamente
   retardos e interferencia; no suponer que aumentar entrenamiento producirá recuerdo por sí solo.
4. **Ampliar el atlas contextual con una muestra fijada previamente.** Incluir caminata, uniforme,
   MAP y candidatos rechazados seguros o no campeones, con presupuestos equivalentes y propensiones
   registradas. Representar por separado ganancia en B, daño a A, recuperación, coste e incertidumbre.
   Evaluar todos los grupos elegidos, sin reemplazar resultados negativos. Separar particiones por
   linaje y familia estructural para evitar fuga entre programas casi idénticos.
5. **Atribuir mecanismos y replicar fuera de estas arenas.** Ablaciones de SHIFT/vecindario,
   interacciones y estado, con controles de capacidad; después tareas o familias retenidas y nueva
   muestra fijada. La perturbación de escala de frozen no sustituye dominios reales ni nuevas
   interfaces. Gate U, su replicación y el factorial estructura por actualización siguen pendientes
   según el plan vigente; esta revisión no los ejecuta ni elimina.

Conservaría caminata, uniforme y MAP como fuentes complementarias en una futura hipótesis de
atlas multi-buscador, en lugar de exigir que una sola fuente descubra todo. Adoptarlo requeriría
un protocolo nuevo y evaluación independiente: no permite declarar retrospectivamente aprobado
el gate actual, que exige atribución a MAP. Las ampliaciones GALAXY.3.5 y GALAXY.4.5 siguen siendo
hipótesis posteriores, no soluciones ya demostradas a las debilidades observadas.

**Balance:** resultado científicamente útil y prometedor en descubrimiento de piezas; todavía
insuficiente en conservación y recuperación. Ahora conocemos mejor qué conservar, qué comparar
y qué medir antes de añadir un controlador más complejo. No hace falta continuar entrenando
esta tanda; hace falta diseñar la siguiente pregunta con esos resultados en mente.

## Reproducción y fuentes locales

El [analizador posterior](../tools/interpret_discovery_p1.py) verifica entradas, hashes y atlas,
reconcilia sus medias con el análisis congelado y escribe en una ruta nueva sin sobrescribir la
campaña. Ejecutar en el entorno Mamba existente, desde `phase5_GALAXY/galaxy_2`:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=vendor/r2_core/neurodev_galaxy1_core-0.2.0-py3-none-any.whl:src \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
mamba run -n ml-repro-pytorch python tools/interpret_discovery_p1.py \
  --output artifacts/r1_3_p1_interpretation/review_reproduced.json
```

La salida es exclusivamente derivada; no concede autorización de avance. El archivo de destino
debe ser nuevo. Los intervalos de contexto son exploratorios y su semilla fija es 20261015.

Fuentes: [protocolo de descubrimiento](./R1_3_DISCOVERY_PROTOCOL.md),
[enmienda numérica](./R1_3_P1_NUMERICAL_RECOVERY.md),
[análisis estacionario](../artifacts/r1_3_discovery_p1/stationary_analysis.json),
[estado episódico](../artifacts/r1_3_discovery_p1/postfreeze/state/summary.json),
[contextos](../artifacts/r1_3_discovery_p1/postfreeze/contexts/summary.json),
auditoría de recuperación (`../artifacts/r1_3_discovery_p1/pipeline_logs/recovery_audit.log`, archivo histórico)
y [resultados derivados y hashes de entrada](../artifacts/r1_3_p1_interpretation/review.json).
