# Protocolo de GALAXY.5.2 R2

## Hipótesis y separación de datos

Namespace GALAXY52R2_DICTIONARIES_20261030_V1. TRAIN contiene doce contextos SET y doce GRID; CAL cuatro por familia; EVAL dieciséis por familia. No se sustituyen semillas fallidas. Todos los contextos y streams son nuevos. TRAIN y CAL proporcionan etiquetas internas para aprender y calibrar; sólo el auditor accede a paneles outer, una vez selladas las decisiones. Las muestras procedurales y su código no constituyen un secreto criptográfico: se impide el acceso a resultados externos y fixtures humanos mediante aislamiento de archivos.

El diccionario y la biblioteca se entrenan exclusivamente en TRAIN. CAL sólo elige hiperparámetros de recuperación fijados abajo. No se reentrena con CAL. Se congelan el diccionario, los predictores, la biblioteca y las opciones de recuperación antes de EVAL. Se rechazan en bancos CAL y EVAL los hashes físicos vistos en TRAIN; EVAL también rechaza hashes CAL. Se informa por separado la reutilización de fragmentos: es el tratamiento, no una violación de esta separación. No se afirma generalización a familias de tareas o interfaces inéditas.

## Organismos y tareas

Mismo organismo de 5.2, sin rama P inicial, ancla A aprendida durante 256 actualizaciones. Los datos B mantienen gemelos con consultas idénticas y etiquetas opuestas; sólo la escritura contiene la señal. Ocho tokens y 48 canales; SET tiene señal global y GRID filas opuestas. El marcador de etapa no lleva etiqueta. Se evalúan demoras 1, 2 y 4, con 2, 3 y 5 llamadas. Cada demora usa streams independientes.

Por contexto y demora: 512 pares train, 128 inner y 512 outer. Se entrena B alternando demoras 1 y 2 desde el principio, con 2.048 actualizaciones por candidato, batch 32, AdamW lr 0,0007, decay 0,00008 y clip 3. Demora 4 es transferencia temporal no entrenada. Este cambio se aplica a todos los controles; no permite comparar causalmente cifras con 5.2 ni atribuir diferencias históricas al diccionario. Se congela cuerpo y cabezas antiguas; se entrenan cabeza B, gate y pieza.

## Experiencia para aprender

TRAIN y CAL usan sólo RAW: 128 programas válidos únicos por contexto, hasta 8.192 intentos. El menú de aprendizaje tiene ocho candidatos vivos elegidos uniformemente y ocho uniformes del resto; si faltan vivos se completan plazas al azar sin cambiar la semilla. Se añade NOOP. Se registran probabilidades marginales exactas de inclusión. Un descriptor sin etiquetas usa tres inicializaciones y sondas de influencia espacial, escritura, lectura y supervivencia de estado durante distractores. El descriptor no usa resultados de entrenamiento ni etiquetas B. El target supervisado es la media de exactitud interna B en demoras 1 y 2 al terminar. Las piezas no finitas reciben utilidad cero para metaaprendizaje y nunca se ocultan.

Se normalizan descriptores exclusivamente con TRAIN. El diccionario aprende 64 átomos mediante MiniBatchDictionaryLearning, alpha 1, 300 épocas máximas, batch 256, semilla fija. Sus códigos OMP usan cuatro coeficientes como máximo. Se informa reconstrucción, sparsity y uso de átomos; no se les asignan automáticamente funciones semánticas. DIRECT usa kNN en los descriptores normalizados; SPARSE usa kNN en códigos normalizados. CAL elige k de 3, 9 o 21 por MSE media por contexto. RIDGE usa los descriptores y CAL elige alpha de 0,1, 1, 10 o 100, también por MSE. Se ajusta un modelo por familia para no confundir layout con mecanismo. Toda la experiencia, aun la de no campeones, participa.

## Biblioteca ejecutable

Se extraen fragmentos contiguos de dos a cinco genes, estrictamente menores que el programa fuente, con sus activaciones internas. Un fragmento tiene entrada/salida carrier, acceso explícito al input original y al estado declarado. Las referencias skip deben cerrarse dentro del fragmento o en su entrada; los registros de interacción deben producirse dentro del fragmento antes de usarse. No se insertan recetas humanas.

Los fragmentos requieren tres programas físicos TRAIN distintos de soporte y ganancia positiva de compresión: ocurrencias no solapadas por programa por (longitud−1), menos longitud+1 de definición. La puntuación multiplica esa ganancia por 0,05 más la media de utilidad sobre azar de sus programas fuente. Se retienen hasta 24 por layout. La puntuación es asociación, no efecto causal atribuido al fragmento. El diccionario vectorial no decide qué fragmentos conservar: así se pueden separar los dos tratamientos.

Cada macro tiene hash de contenido, versión, tipos, fuentes y expansión exacta. Al expandir se recuentan nodos, parámetros, MAC, activaciones y estado. Se comprueba equivalencia de hash físico con la secuencia expandida y pruebas numéricas/gradientes técnicas. Cada candidato recibe pesos nuevos; no copia pesos de fuentes.

## Fábricas y recuperadores

RAW reproduce raíces G1 y 0/1/2/4 mutaciones M1. LIBRARY y SHUFFLED comparten sus raíces, intentos, bloques elegidos, posiciones y cortes; la mitad de los intentos conserva la raíz sin macro y la otra mitad sustituye un segmento de uno a tres genes por uno o dos bloques muestreados por puntuación. SHUFFLED baraja el orden de genes y activaciones asociadas dentro de cada bloque. Se rechazan programas inválidos, duplicados, hashes prohibidos y desbordamientos de coste. Los intentos y rechazos se contabilizan; igual número de programas aceptados no significa igual coste de generación.

Se forman once políticas: RAW, LIBRARY y SHUFFLED cruzadas con BASE, DIRECT y SPARSE, más RAW_RIDGE y LIBRARY_RIDGE. Cada política dispone de seis candidatos y NOOP. BASE escoge tres vivos y tres del resto; los demás toman los cuatro mejores por predicción y dos uniformes del resto. La exploración aleatoria tiene probabilidad positiva incluso para piezas mal puntuadas. Faltantes se completan uniformemente dentro del banco, nunca con una nueva semilla. Probabilidades de inclusión condicionales se registran.

Todos los candidatos de la unión de menús se entrenan una sola vez por contexto/hash, con idéntica inicialización por hash y stream. Ninguna política puede consultar candidatos de otro menú para elegir. Selección final por media interna de demoras 1 y 2; desempate por menor coste y hash. Se contabiliza tanto el coste real compartido de la investigación como el coste imputado completo de cada política, incluyendo candidatos repetidos. No se afirma un ahorro computacional si sólo mejoran los porcentajes.

## Conservación y puente

Las cuatro políticas RAW_BASE, RAW_SPARSE, LIBRARY_BASE y LIBRARY_SPARSE continúan a C durante 512 actualizaciones. Poda con guardas A/B1/B2/C: caída de exactitud no mayor a 0,5 pp y aumento de pérdida no mayor a 0,02; rollback exacto. Se evalúa externamente antes y después. Es protección explícita, no homeostasis aprendida autónnoma.

Las mismas cuatro estructuras, con pesos nuevos desde A, se entrenan 1.024 actualizaciones en la arena original correspondiente y se comparan con NOOP. Es transferencia de estructura, no conservación de pesos. Un GRU humano sellado al buscador se evalúa sólo como control de aprendibilidad después de las decisiones; no participa en biblioteca ni recuperación y no se presenta como FLOP-igualado.

## Inferencia y análisis

El auditor evalúa los seleccionados de las once políticas con pesos inmutables: intacto, reset en cada llamada, permutación de estado, intercambio entre gemelos y sham. Reset debe dar exactamente 50%; sham y swap deben respetar identidad de logits. Se evalúa demora 4 por separado. Para diagnóstico de cobertura se evalúa también la unión de menús retrospectivamente; ese techo no es una política desplegable.

Resultado principal por contexto: media de exactitud externa en demoras 1 y 2. Tres contrastes direccionales principales, con familias ponderadas por igual:

1. RAW_SPARSE menos RAW_DIRECT, aislar representación dispersa frente a recuperación simple.
2. LIBRARY_BASE menos SHUFFLED_BASE, aislar organización de bloques manteniendo sus instrucciones.
3. LIBRARY_SPARSE menos RAW_BASE, utilidad del sistema combinado.

Intervalos bootstrap pareados estratificados por layout, 20.000 remuestreos y 98,333% por contraste (corrección Bonferroni de tres comparaciones). Se declara ventaja principal sólo con límite inferior >0 y mejora media ≥2 pp. Se informan siempre las dos familias con IC95, así como LIBRARY_BASE−RAW_BASE y SPARSE−RIDGE como secundarios. Los tres resultados pueden diferir; no existe una obligación de concluir que todo funciona.

Una recomendación de incorporar el sistema combinado además exige conservación A/B con IC95 inferior ≥−2 pp, causalidad de estado con IC95 inferior de la caída por reset >10 pp por familia, ≥90% candidatos planificados completados y todos los invariantes técnicos. Esto no cierra GALAXY.5: la demora 4, nuevas familias, múltiples ramas, coste y adaptación continua del diccionario siguen informándose separadamente.

Se mantienen denominadores fijos y fallos visibles; diferencias de precisión calculadas desde conteos enteros. Ningún hallazgo exploratorio autoriza repetir semillas o recalibrar con outer. Un fracaso técnico exige enmienda transparente antes de continuar, sin cambiar criterios por los resultados.

## Integridad y cómputo

Fuentes y dependencias selladas antes de TRAIN; artefactos de aprendizaje sellados antes de EVAL; decisiones y checkpoints sellados antes de outer; manifiesto final con SHA256. Aislamiento sin red, sin fixtures humanos ni resultados históricos. Sólo nuevas carpetas son escribibles. Reanudación exacta cada 64 actualizaciones, dos generaciones, parada voluntaria mediante artifacts/STOP. Máximo de sesión 7.200 segundos, reanudable sin borrar avances. Reserva mínima de 12 GiB RAM y 30 GiB disco. Benchmark técnico CPU/CUDA separado de la ciencia; la elección se congela antes de TRAIN.
