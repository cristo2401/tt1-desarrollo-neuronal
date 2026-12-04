# GALAXY.2 R1.4-R2: revisión focalizada completada

Fecha: 15 de octubre de 2026. Estado: implementación, evaluación e interpretación completas.
Los cuatro puntos de la revisión quedan cubiertos. No se ha concedido automáticamente un pase
a GALAXY.3 ni cambiado los gates históricos.

## Conclusión

La fábrica entrega evidencia más interpretable: los campeones de los tres buscadores mejoran
la adquisición de B respecto de no insertar una pieza. La caminata de mutaciones también mejora
frente a los nuevos estáticos igualados por parámetros y MAC lógicos, con intervalos ajustados
apenas por encima de cero. Es una señal favorable en esta evaluación, no una superioridad general
del método ni una replicación independiente de búsqueda.

La conservación, el uso del estado y la reparación cuentan otra historia. Hay olvido considerable,
memoria episódica útil concentrada en pocas estructuras y ninguna ventaja media de reparación
frente a estos estáticos. Son etiquetas valiosas para el atlas. No es necesario exigir que una
fábrica de piezas ya resuelva la política de un organismo continuo; tampoco debemos convertir
esas limitaciones en capacidades demostradas.

## Qué se ejecutó y qué se preservó

- Auditoría de factibilidad de controles para los **288 campeones históricos de seis métodos**:
  288/288 perfiles paramétricos y 288/288 perfiles MAC disponibles.
- Evaluación nueva de **144 linajes fuente**: 12 mecanismos × 4 semillas fuente × 3 métodos
  (MAP-Elites, caminata de mutaciones y muestreo uniforme).
- Dos piezas por linaje: campeón histórico y una muestra uniforme entre candidatos cortos
  válidos no promovidos. Son **288 ocurrencias, 284 hashes de programa distintos**.
- Tres receptores por pieza: ancho 16 antes/después del cuerpo y ancho 32 después del cuerpo.
  Resultado: **864/864 contextos**, con NOOP y ambos controles, sin rechazos numéricos.
- **144 padres y 144 referencias NOOP compartidas** con identidades verificadas. Los receptores
  repetidos no se cuentan como búsquedas independientes.
- **216 diagnósticos episódicos** entre campeones y no campeones; el resto de tareas no usa este
  diagnóstico. Tener un diagnóstico no significa que el programa tenga o use estado.

La factibilidad sobre los seis métodos no significa que se hayan reentrenado los seis. La matriz
contextual entrenada cubre los tres indicados. Tampoco se repitió la búsqueda original: se
reutilizan sus estructuras con pesos nuevos, datos de evaluación nuevos y receptores distintos.
Hay una inicialización de entrenamiento por contexto, no ocho réplicas internas nuevas.

Los controles nuevos usan todos sus parámetros en el forward, sin relleno inactivo. En 825/864
contextos, el control paramétrico y el MAC coinciden: se comparte su evaluación y no se los trata
como dos réplicas independientes. MAC lógico no equivale a FLOPs totales, latencia, energía,
coste de búsqueda o capacidad de estado igualados. Los controles no son recurrentes.

Los archivos congelados anteriores permanecen intactos. Se verificaron 221 referencias de
archivos en cinco manifiestos, los 288 archivos de resultados fuente y las identidades de padres,
referencias, recursos y lesiones en los 864 contextos. El análisis principal se recalculó y
coincidió exactamente con el publicado.

## Calibración: capacidad adquirida y daño real

La primera calibración R1.4 falló correctamente: lesionar sólo el readout no produjo suficiente
daño en al menos 90% de los padres. Sus 54 entrenamientos se conservan; no se abrió su evaluación
principal. R2 amplió la lesión a cuerpo, normalización y readout del receptor, con nuevas semillas
de desarrollo y sin rebajar umbrales. La [enmienda](../revisions/r1_4_r2/CALIBRATION_AMENDMENT.md)
se congeló antes de la segunda calibración.

La regla prospectiva escogió 256 pasos de aprendizaje A y probabilidad de lesión 0,50, con
18/18 padres de desarrollo calificables. No se eligió el presupuesto mirando eficacia de piezas.
En la evaluación principal:

- **144/144 padres** superaron el criterio de aprendizaje de A.
- Precisión A inicial media en evaluación: **94,04%**.
- **144/144 lesiones** cumplieron los criterios en qualification independiente.
- Precisión media inmediatamente después de lesión: **68,00%**; caída de **26,04 pp**.

La lesión afecta al receptor, no a la pieza añadida. Es una máscara Bernoulli: 0,50 es la
probabilidad por entrada, no una garantía de eliminar exactamente la mitad de cada tensor.
A es una tarea lineal sintética deliberadamente aprendible, no memoria de una tarea real compleja.

## Adquisición de B: evidencia favorable, acotada

Diferencias en puntos porcentuales respecto del control. Entre corchetes, intervalos bootstrap
jerárquicos aproximados, con ajuste Bonferroni sobre los nueve contrastes fijados. Se promedian
los tres receptores dentro de cada linaje antes de analizar los 48 linajes de cada método.

| Campeones | Frente a NOOP | Frente a estático paramétrico | Frente a estático MAC |
|---|---:|---:|---:|
| MAP-Elites | +3,43 [+0,71; +7,40] | +0,39 [−0,74; +2,16] | +0,34 [−0,81; +2,06] |
| Caminata | +4,40 [+1,21; +8,61] | +1,71 [+0,04; +3,85] | +1,66 [+0,04; +3,74] |
| Uniforme | +3,67 [+0,99; +7,57] | +0,97 [−0,42; +3,23] | +0,96 [−0,42; +3,26] |

Las precisiones B medias son 61,76%, 62,72% y 62,00%, respectivamente; NOOP alcanza 58,32%.
No se ha resuelto toda la arena. La caminata presenta la señal más favorable de esta tabla,
pero sus límites inferiores frente a estáticos están muy cerca de cero. No basta para afirmar
que supera directamente a MAP, a uniforme o a cualquier otra arquitectura.

Los no campeones aportan −0,44 pp, +0,28 pp y −0,18 pp frente a NOOP, en el mismo orden.
La diferencia descriptiva campeón−no campeón es +3,88, +4,12 y +3,85 pp. Esto es compatible con
una selección útil del embudo que se traslada a estos contextos; no aísla causalmente el efecto
del algoritmo de búsqueda, pues las piezas difieren también en estructura y recursos.
Los ejemplos débiles y negativos permanecen en el atlas con su probabilidad de muestreo.

## Retención, reaprendizaje y reparación: no son lo mismo

Todas las cifras siguientes son descriptivas; no se les trasladan los intervalos de precisión B.
AUC significa precisión integrada sobre pasos, no AUC ROC ni tiempo de reloj hasta dominar A.

| Campeones | A retenida tras B | Δ retención / NOOP | Δ retención / estático P | Δ AUC retorno / estático P | Δ AUC reparación / estático P |
|---|---:|---:|---:|---:|---:|
| MAP-Elites | 58,40% | −10,92 pp | +2,29 pp | +2,48 pp | −0,10 pp |
| Caminata | 58,52% | −10,80 pp | +2,84 pp | +1,75 pp | −0,03 pp |
| Uniforme | 59,23% | −10,09 pp | +3,24 pp | +1,62 pp | −0,10 pp |

NOOP conserva 69,32% de A, aunque aprende menos B. Los campeones conservan más A que las
ampliaciones estáticas, pero menos que NOOP. No existe una mejora global de todas las capacidades.

Al volver a entrenar A, los campeones terminan entre 91,69% y 92,16%; NOOP en 91,75%.
Recuperar precisión con entrenamiento no prueba que se hubiera conservado en inferencia.
Su AUC de retorno sigue por debajo de NOOP (−0,90, −1,71 y −1,74 pp). La historia previa ayuda
frente al scratch propio: aproximadamente +15 pp de AUC para los campeones, pero NOOP obtiene
un beneficio aún mayor, +18,73 pp. Este contraste incluye más entrenamiento histórico; no es
una demostración de eficiencia con presupuesto total igualado.

La reparación usa una rama separada: padre aprendido antes de B, lesión compartida e inserción
neutral de la estructura con pesos frescos. Los campeones mejoran la AUC frente a NOOP sólo
entre +0,46 y +0,56 pp y no frente a los estáticos. Todos recuperan aproximadamente 91,6–92,2%
al final. Esto mide ayuda estructural a la reparación, no regeneración de engramas ni restauración
de pesos heredados.

### Límite importante del diseño de retención

El receptor tiene un solo cabezal binario y no recibe una señal que distinga A de B. Varias tareas
pueden exigir respuestas diferentes para la misma entrada. Más parámetros no permiten producir
simultáneamente dos respuestas contradictorias sin información adicional sobre la tarea.

Un diagnóstico posterior, **no preregistrado y sin entrenamiento**, evaluó ambas reglas de
etiquetado sobre los mismos 36 paneles B no episódicos. Coinciden en promedio en 49,61% de las
etiquetas. En cada panel común, cualquier única predicción satisface
`accuracy_A + accuracy_B <= 1 + acuerdo_de_etiquetas`: el techo medio de la media de ambas
precisiones es 74,80%. Esta cota **no se aplica numéricamente a las métricas publicadas sobre
paneles A y B distintos**, ni prueba que introducir contexto resolverá el olvido observado.

Sí muestra por qué no corresponde exigir dominio conjunto casi perfecto en este diseño. Una
prueba futura de conservación debe distinguir interferencia aprendible de ambigüedad de tarea,
por ejemplo con señal contextual o cabezales controlados y un brazo sin esa ayuda. Es una
recomendación para un protocolo nuevo, no una modificación retrospectiva de esta evaluación.

## Memoria episódica: presencia, función y utilidad

Entre los campeones hay 12 linajes episódicos por método. El efecto medio natural−permutado es
+0,74 pp en MAP, +0,21 pp en caminata y +0,46 pp en uniforme. Sólo un linaje por método tiene
media positiva; no son tres descubrimientos estadísticamente confirmados ni memoria general.
Tener slots tampoco asegura una mejora en la precisión al usarlos.

El caso MAP `172_SEQUENCE_EPISODIC_MAP_ELITES` vuelve a ser interesante: **+8,89 pp** medios
natural−permutado, con efecto positivo en los tres receptores. El mismo programa ya destacaba
en R1.3-P1; aquí hay una nueva evaluación contextual, no una búsqueda independiente que lo
redescubrió. Es evidencia específica de que esa estructura puede aprovechar la correspondencia
entre episodios bajo estos entrenamientos.

Otros casos tienen efecto nulo o negativo. Los estáticos y NOOP fueron invariantes a las
intervenciones de estado. El protocolo separa ahora precisión de primera/segunda llamada,
reset y permutación sin actualizar pesos. Nada de esto demuestra todavía conservación de muchas
tareas, memoria larga, routing aprendido o política de activación y poda.

## Qué queda para cada fase y cómo decidir el cierre

**Esta revisión focalizada está terminada.** Las cuatro carencias señaladas tienen implementación,
controles, mediciones y procedencia auditada. No recomiendo abrir otra tanda sólo para hacer
positivas todas las columnas: sería confundir validación de la medición con optimización del
organismo y favorecer iteraciones guiadas por el resultado deseado.

- **GALAXY.2:** medir piezas, coste, estabilidad y efectos contextuales; almacenar tanto utilidad
  como perjuicios e incertidumbre. R1.4-R2 fortalece esta entrega sin entrenar un controlador.
- **GALAXY.3:** aprender compatibilidad programa–receptor–tarea, con incertidumbre y particiones
  que separen programas emparentados, linajes y semillas de padre. Los 864 registros no son
  864 ejemplos independientes ni deben repartirse aleatoriamente entre train y test.
- **GALAXY.4:** transformar necesidad, contexto y restricciones en propuestas concretas de
  inserción. Un aumento de precisión B no debe ocultar el coste en retención A.
- **GALAXY.5:** decidir desarrollo continuo, competencia, consolidación y poda con objetivos
  explícitos de plasticidad y estabilidad. Aquí corresponde exigir comportamiento sostenido.

El cierre completo de GALAXY.2 sigue siendo una decisión distinta: el protocolo histórico exige
atribución a MAP, gates externos, Gate U y el factorial estructura×update. Esta extensión no
los ejecutó ni los declara aprobados. Si se decide que alguno excede la función de la fábrica,
debe acordarse y documentarse una enmienda de alcance; no cambiar el criterio porque los números
actuales resulten convenientes. El atlas más sólido y los resultados favorables de caminata no
equivalen automáticamente a cumplir aquel gate.

## Validación, operación y reproducibilidad

El entorno usado es Mamba `ml-repro-pytorch`. Pasaron **98 pruebas**, con una prueba CUDA omitida
en esta ejecución CPU; no se presenta como una nueva certificación GPU. Se verificaron inserción
neutral, máscaras compartidas, recursos activos, reanudación exacta de checkpoint parcial con
optimizador y registro de fallos sin reemplazar candidatos.

Se usaron doce trabajadores CPU. Un microbenchmark acotado del receptor pequeño favoreció CPU
(0,098 s frente a 0,139 s CUDA para 200 actualizaciones tras warmup); no implica que CPU sea más
rápida para toda búsqueda o configuración de GPU. No se cerraron servicios ajenos ni se modificó
el entorno. No queda entrenamiento pendiente de esta revisión.

Los checkpoints completos se publican cada 16 pasos y la orden documentada es reanudable.
No hay autoarranque ni monitor adicional. La revisión suplementaria sólo lee resultados, verifica
hashes y genera un informe derivado; no entrena modelos ni cambia decisiones de gate.

## Artefactos

- [Implementación, comandos y protocolo](../revisions/r1_4_r2/README.md).
- [Análisis principal congelado](../artifacts/r1_4_r2_focal/analysis.json).
- Atlas contextual completo (`../artifacts/r1_4_r2_focal/context_atlas.json`, archivo histórico).
- [Calibración aprobada](../artifacts/r1_4_r2_development/calibration.json).
- [Auditoría y diagnóstico suplementario](../artifacts/r1_4_r2_validation/scientific_review_final.json).
- [Script de revisión sin entrenamiento](../tools/review_r14_measurements.py).
- Resultados de las pruebas técnicas (`../artifacts/r1_4_r2_validation/tests_final.xml`, archivo histórico).

La documentación separa deliberadamente resultados, limitaciones y responsabilidades futuras:
un atlas útil puede contener fallos y compromisos sin que eso invalide la fábrica ni demuestre
por adelantado que los controladores posteriores los resolverán.
