# Siguiente revisión después de los dos diccionarios

Propuesta no ejecutada. La evaluación R2 está abierta y no puede volver a utilizarse para confirmar una política ajustada a sus resultados. GALAXY.5 sigue abierta.

## Conservar lo que aporta evidencia

Mantener LIBRARY BASE como candidato principal de investigación, junto a RAW BASE y recuperación directa. Es un control más fuerte que asumir que la combinación biblioteca más códigos dispersos debe ganar. Mantener exploración independiente, programas completos no vistos y costes completos, incluidos los ajustes que sirven para aprender la biblioteca.

## Aprender utilidad y compatibilidad en la distribución nueva

Los recuperadores R2 se entrenaron y calibraron sólo con candidatos RAW. La biblioteca genera otra distribución de programas; es una explicación plausible de parte del problema, no una causa demostrada. El siguiente conjunto TRAIN debe contener mezclas controladas RAW, recombinadas y perturbadas, incluidas piezas rechazadas y no campeonas. Separar otra vez TRAIN, CAL y EVAL y repetir el metaaprendizaje con varias semillas independientes.

Comparar descriptores directos, diccionario actual, diccionario orientado a utilidad y una combinación residual de descriptores más códigos. Incluir un diccionario aleatorio de igual tamaño para distinguir aprendizaje de base de la mera transformación no lineal. La representación debe predecir efectos por contexto, coste e incertidumbre, no sólo reconstruir sondas. Medir cobertura de piezas útiles entre los primeros candidatos y rendimiento bajo presupuesto; seleccionar hiperparámetros sólo por MSE puede privilegiar predecir correctamente la abundancia de piezas que quedan en azar. El organismo receptor y el lugar de inserción requieren información explícita: el layout por sí solo no equivale a compatibilidad completa.

Resolver y comprobar las tolerancias del optimizador del diccionario antes de fijar el siguiente protocolo. Conservar las advertencias R2 y no atribuirles automáticamente sus negativos. Calibrar abstención o retorno a exploración base cuando el candidato esté lejos del soporte aprendido, con presupuesto de exploración fijo.

## Dar crédito causal a los bloques

La utilidad R2 de un fragmento procede de sus programas fuente; no demuestra que ese fragmento cause la mejora. Evaluar inserción del bloque, su versión barajada y un control neutro sobre el mismo padre, inicialización, datos y presupuesto. Registrar ganancias y daños antes de consolidarlo. Igualar parámetros y coste cuando sea posible, e informar los pares no igualables.

Reducir fragmentos redundantes mediante comprobaciones de equivalencia que respeten el contexto, el input original y los efectos de estado. No fusionar macros únicamente porque coincidan sus embeddings o porque una expansión aislada tenga el mismo hash: su contexto de llamada puede cambiar el significado. Mantener IDs de contenido, versiones y referencias heredables estables.

## Evitar especialización excesiva en una señal binaria

Aprender preferencias de biblioteca con varias tareas y demandas de escritura, mantenimiento y lectura. Variar posiciones de señal, distractores y reglas, y conservar las arenas originales como prueba real de transferencia. Un bloque que resuelve muy bien el ensayo controlado pero deja de ayudar en las arenas originales no debe consolidarse como mecanismo universal.

Conservar demoras no entrenadas y los controles GRU, separando exactitud, dependencia causal del estado y conservación de A. La mezcla de demoras utilizada en R2 no sustituye la comparación pendiente entre currículo y mezcla simultánea. Tampoco se ejecutó todavía toda la matriz de presupuestos que fuerza reutilización.

## Criterio para seguir

Fijar una nueva comparación principal entre biblioteca aprendida con recuperación simple y una versión de utilidad contextual, con varias réplicas del aprendizaje de la biblioteca. Exigir una ventaja reproducible que sobreviva a controles de orden, coste y transferencia; no elegir retrospectivamente el umbral o la variante ganadora. Si la representación dispersa no aporta, conservarla como ablación y continuar con una opción más sencilla. El progreso de GALAXY no depende de que una técnica concreta gane.
