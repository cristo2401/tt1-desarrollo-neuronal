# Resultados de GALAXY.5.2

**Las primitivas sí han producido memoria episódica causal útil.** La evidencia es consistente en SET y aparece en siete contextos espaciales GRID. Sin embargo, el criterio conjunto de ambas familias no se cumple: la cobertura espacial y la persistencia con demoras siguen limitadas. El piloto está ejecutado y auditado; la memoria general y Phase 5 completa no están cerradas.

Se evaluaron 32 contextos nuevos, 4.096 entradas de banco —3.790 programas físicos únicos—, 280 entrenamientos de candidatos y 160 continuaciones A→B→C. Hubo 682 ajustes contando controles, currículo, puente y recuperación. Los resultados externos se abrieron después de sellar decisiones y checkpoints. El [protocolo](PROTOCOL.md) y la [enmienda de cobertura](AMENDMENT_01.md) conservan los criterios originales y el fallo observado.

## La prueba principal demuestra memoria, pero no cobertura universal

Cada par tiene la misma consulta final y etiquetas opuestas según el pasado. Sin estado, la precisión es exactamente 50%; no basta clasificar bien una primera llamada fácil. LONG elige una pieza por su precisión interna después de 2.048 actualizaciones, sin acceder a la prueba externa.

| Consulta externa de LONG | SET | GRID |
|---|---:|---:|
| Estado intacto | 99,99% | 71,92% |
| Estado borrado | 50,00% | 50,00% |
| Estado permutado entre episodios | 49,89% | 50,43% |
| Después de aprender C y aplicar la poda protegida | 99,99% | 71,91% |
| Contextos que alcanzan al menos 80% | 16/16 | 7/16 |
| Criterio principal de la familia | Cumplido | No cumplido |

En SET, borrar el estado resta **49,99 pp**, IC95 [49,96; 50,00]; permutarlo resta 50,10 pp, IC95 [49,30; 50,87]. En GRID, las caídas son 21,92 pp, IC95 [9,50; 34,35], y 21,50 pp, IC95 [9,38; 33,68]. GRID no llega a la media de 80%, a los 12/16 contextos exigidos, ni al límite inferior >10 pp fijado para ambas intervenciones. No se sustituyó este criterio por un promedio conjunto favorable.

Los controles de identidad conservaron exactamente los logits. Intercambiar el estado entre gemelos hizo que la respuesta siguiera al episodio donante: se comprobó igualdad exacta con sus logits. Borrar estado dio exactamente 50% en todos los candidatos. Esta combinación identifica uso de información episódica, no sólo cambios arbitrarios de precisión por perturbar una red.

La copia entrenada eliminando estado obtuvo 50% al evaluarse también sin estado. Al habilitárselo recién en evaluación obtuvo 46,95% SET y 49,82% GRID: una pieza con estado disponible no aprende automáticamente a usarlo si el entrenamiento nunca permite ese canal.

El GRU convencional del auditor alcanzó 100% SET y 99,99% GRID. Por tanto, la dificultad espacial no se explica por una tarea irresoluble. Es un control humano separado del buscador, de 3.202 y 4.690 parámetros respectivamente; no constituye una comparación de arquitecturas igualadas por todos los recursos.

## Elegir durante más tiempo ayuda, pero no crea piezas ausentes

| Política | SET | GRID |
|---|---:|---:|
| NOOP | 50,00% | 50,00% |
| Menor tamaño | 71,88% | 50,02% |
| Aleatoria | 68,74% | 53,11% |
| Selección a 128 actualizaciones | 99,99% | 62,56% |
| Selección a 2.048 actualizaciones | 99,99% | 71,92% |

En SET, corta y larga empatan en precisión externa. En GRID, LONG mejora **9,36 pp** sobre SHORT, IC95 [0,06; 18,74]. Son comparaciones secundarias sin corrección por multiplicidad. Además, LONG paga por entrenar el menú completo: no es un nuevo predictor barato ni un controlador RL.

La distancia entre LONG y el mejor resultado externo disponible en su menú es sólo 0,012 pp SET y 0,006 pp GRID. Este techo se calcula retrospectivamente y no es una política desplegable. Dentro de estos menús, el ranking largo aprovecha casi todo lo disponible; hacerlo más complejo difícilmente resolvería por sí solo los menús espaciales débiles.

## Hay una combinación causal de espacio y memoria

La inspección posterior encontró `SHIFT_Y`, escritura y lectura de estado en los siete programas espaciales exitosos. En una ablación exploratoria, se sustituyeron sus desplazamientos verticales por identidad, manteniendo todos los pesos y sin reentrenar: la media cayó de **99,89% a 49,83%**. Esto respalda que esas piezas no eran sólo MLP con un nombre distinto: estaban utilizando una operación espacial y memoria entre llamadas.

La ablación se hizo después de observar los resultados y sobre los éxitos, por lo que no es una nueva prueba confirmatoria de generalización. Su utilidad es localizar el mecanismo. El [registro completo](auditor_artifacts/mechanisms_exploratory.json) conserva las intervenciones y los programas.

El diagnóstico del banco espacial separa cuatro situaciones:

| Situación | Contextos |
|---|---:|
| Pieza seleccionada exitosa | 7 |
| Existe una ruta vertical y de estado potencial en el banco, pero no entra al menú | 3 |
| Esa ruta entra al menú, pero no llega a resolver con este entrenamiento | 2 |
| No aparece esa combinación en el banco según el diagnóstico | 4 |

Aquí «ruta potencial» significa desplazamiento vertical entre los antecedentes de una escritura, lectura que alcanza la salida y transmisión empírica inicial de estado; **no garantiza que el programa sea entrenable ni que resuelva la tarea**. Es evidencia para mejorar cobertura y sondas, no para insertar una CNN humana en la fábrica ni culpar indiscriminadamente a GALAXY.2.

Un caso, G52_GRID_07, produjo sólo dos piezas con transmisión de estado frente al mínimo de cuatro. Se conservó el fallo y se usó NOOP, sin sustituir semilla ni ampliar búsqueda. Hay 136/144 candidatos ejecutados en GRID y 144/144 en SET: la ausencia cuenta contra la cobertura. Los 31 contextos ya terminados permanecieron idénticos tras la enmienda.

## Conservar una capacidad exige que la poda la observe

La precisión de A permaneció exactamente igual: 93,21% SET y 93,43% GRID. C alcanzó 86,85% y 86,93%. B se conservó como muestra la tabla principal; en GRID el cambio promedio fue −0,012 pp, IC95 [−0,055; 0,018], dentro del margen de no inferioridad.

La protección es explícita: cuerpo y piezas anteriores congelados, cabezas/rutas por tarea y poda evaluada sobre A/B/C. No se atribuye esta conservación a un genoma que haya aprendido espontáneamente a evitar olvido.

LONG tuvo 31 intentos de poda de una rama, conservó 25 y retiró 6. Los 23 contextos con daño verificable al retirar la memoria quedaron protegidos. Mirando sólo C, la regla habría aceptado retirar las 31 ramas, incluidas esas memorias útiles para B. Es una comparación contrafactual de la decisión de poda, no una campaña adicional de entrenamiento con otra política. También quedaron dos ramas de poca utilidad: proteger capacidades no implica que la eficiencia de la poda esté resuelta.

## La memoria corta no extrapola automáticamente

| Familia y entrenamiento | Demora 1 | Demora 2 | Demora 4 |
|---|---:|---:|---:|
| SET, sólo demora 1 | 99,99% | 65,57% | 59,34% |
| SET, currículo 1 y 2 | 99,85% | 68,74% | 68,69% |
| GRID, sólo demora 1 | 71,92% | 50,72% | 53,03% |
| GRID, currículo 1 y 2 | 68,75% | 58,67% | 50,25% |

Demora 4 nunca se entrenó. En SET, el currículo lleva de cuatro a seis contextos que superan 80% en esa demora. La diferencia media es +9,35 pp, pero con IC95 muy amplio [0,006; 24,79] y comparaciones múltiples sin corregir: es una pista, no una mejora robusta universal. En GRID no resuelve la extrapolación y empeora la demora corta. No se cambió la selección original para favorecer el currículo después de ver estos resultados.

La siguiente prueba debe distinguir escritura, mantenimiento frente a distractores y lectura, y seleccionar estructuras con capacidad de mantener estado, no sólo con un enlace vivo entre dos llamadas.

## El puente a las tareas originales también es positivo, aunque modesto

Las estructuras elegidas se reinicializaron y entrenaron desde el mismo ancla A en las tareas episódicas originales, comparadas con NOOP. Es transferencia de estructura, **no transferencia de los pesos de memoria ya entrenados**.

| Segunda llamada original | Sin pieza | Con pieza | Diferencia pareada e IC95 |
|---|---:|---:|---|
| SET_EPISODIC | 63,84% | 67,70% | +3,86 pp [0,96; 6,71] |
| GRID_EPISODIC | 57,89% | 60,40% | +2,51 pp [1,00; 4,24] |

Borrar estado en las piezas entrenadas resta 5,26 pp SET, IC95 [2,72; 7,93], y 3,21 pp GRID, IC95 [1,40; 5,25]. NOOP no cambia. Hay señal de utilidad fuera de la prueba binaria controlada, pero el rendimiento absoluto original sigue modesto. No se presenta como una mejora pareada respecto de 5.1: cambian semillas, interfaz inicial, objetivos y presupuesto.

## Daño, reactivación y reaprendizaje son resultados distintos

Se verificó daño ≥10 pp en 23 contextos: 16 SET y 7 GRID. Retirar Q1 elimina su memoria y reactivar su archivo devuelve exactamente el estado previo. Esto valida la transacción; **no es regeneración aprendida**.

Después se reinicializó la misma estructura y se comparó reparar B con aprender B desde el ancla A, con igual inicialización nueva y stream, durante 512 actualizaciones.

| Familia elegible | Reparación alcanza su objetivo | Aprendizaje nuevo desde A | Mediana entre éxitos |
|---|---:|---:|---|
| SET | 15/16 | 13/16 | 256 frente a 256 actualizaciones |
| GRID | 3/7 | 3/7 | 512 frente a 512 actualizaciones |

Los restantes casos están censurados al presupuesto, no se eliminan. No hay evidencia suficiente de una aceleración general de reaprendizaje. El control comienza desde A, no desde todos los pesos aleatorios. La retención reportada es previa a estas reparaciones; no se presupone que reparar B preserve C.

## Integridad, coste y límites

- 187 pruebas técnicas distintas aprobadas, incluyendo seis CUDA; las pruebas multiproceso y CPU se verificaron con el entorno aislado correspondiente. Los intentos iniciales que mezclaban inicialización CUDA y fixtures CPU, o carecían del path de importación de tests históricos, se conservan como registros técnicos, no como fallos científicos.
- 32/32 anclas calificadas; ningún candidato entrenado terminó con un fallo numérico. Un menú falló por cobertura, como se indicó.
- 5.668 archivos del sello de decisiones verificados; 2.171 punteros de checkpoint y 682 generaciones anteriores íntegros. Los 320.865 archivos cubiertos por sellos históricos siguieron intactos.
- 951.296 actualizaciones y 58.785.792 presentaciones de entradas, incluyendo repeticiones y llamadas dentro de episodios. **No son 58 millones de ejemplos independientes.** El tiempo acumulado dentro de los ajustes fue 1.428 segundos de CPU; no incluye toda la generación, auditoría o trabajo de desarrollo ni equivale al tiempo de reloj paralelo.
- El máximo observado entre candidatos fue 5.062 parámetros; LONG promedió 2.710 SET y 2.542 GRID al terminar B. Las piezas con estado usan 192 bytes por episodio. No se aprendió un nuevo controlador compartido; no hay coste de red de selección omitido, pero sí el coste importante de entrenar exhaustivamente el menú.
- Todos los modelos usan entradas sintéticas 8×48, identificador explícito de tarea, una sola rama candidata, aislamiento y checkpoints deterministas. No son aún pruebas de texto, imágenes naturales, RL, memoria ilimitada o crecimiento continuo autónomo.

![Resumen de memoria, demoras, tareas originales y selección](auditor_artifacts/overview.png)

## Conclusión y siguiente decisión

Ya no diría que «la memoria causal no aparece». **Aparece, se puede intervenir y algunas piezas combinan causalmente espacio y memoria.** Lo pendiente es hacer que esa capacidad aparezca con mayor cobertura, dure más y sea aprovechada con menos ensayo exhaustivo.

La recomendación es una revisión acotada **GALAXY.5.2-R2** con semillas nuevas: cobertura conjunta de mecanismo espacial y estado, sondas de mantenimiento multillamada y comparación de una selección corta informada contra LONG. No hace falta rehacer todo GALAXY.2 ni añadir RL por reflejo. El [siguiente plan](NEXT_STEPS.md) queda preparado, no ejecutado; este resultado no autoriza dar por cerrada la memoria ni Phase 5.

Datos canónicos: [resumen](auditor_artifacts/summary.json), [diagnóstico y costes](auditor_artifacts/diagnostics.json), [intervalos secundarios](auditor_artifacts/secondary_intervals.json), [durabilidad](auditor_artifacts/durability.json).
