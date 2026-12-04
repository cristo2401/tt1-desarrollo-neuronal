# R1-N1 — Corrección numérica, no búsqueda adicional

Este registro sucede a los resultados iniciales de R1 y a `artifacts/representation_audit.json`. Se conserva todo el experimento anterior. No se abre la reserva y no se cambian datos, raíces, splits, arquitecturas, objetivos, hiperparámetros, semillas ni selector.

## Defecto confirmado

En el fold 0, la característica 6 de P_structure es exactamente constante en entrenamiento: 5.26269006729126. La reducción en float32 produjo media 5.262694835662842 y desviación falsa 4.76837158203125e-6, pese a que el rango y la desviación float64 son cero. Al cambiar esa característica en test se produjo un z-score de 1.103.667. El MLP emitió efectos imposibles en 768/2304 candidatos OOF. Atención amortigua valores extremos mediante normalizaciones internas, pero esto no exime de corregir el preprocesamiento para todas las comparaciones.

Cambio único: calcular media/varianza en float64 y detectar columnas constantes por rango exactamente cero. Éstas reciben centro exacto y escala 1. Se mantiene el umbral original 1e-6 para desviaciones no constantes. Los arrays que consume la red siguen en float32. No se recortan predicciones, no se ajustan umbrales usando test y no se ocultan los resultados defectuosos.

Se repiten las cinco configuraciones por tres folds y tres semillas: 45 ajustes correctivos, sin nuevas configuraciones. El libro de ejecución pasa de 162 a 207 ajustes de desarrollo contando los defectuosos; no se presentan las repeticiones como réplicas independientes ni como refits finales. Ésta es una excepción explícita y acotada al presupuesto inicial, motivada por un bug reproducible, no por perseguir una mejor puntuación. Máximo 15 minutos por sesión del evaluador; sin nueva recolección del atlas. Los archivos y resultados N1 viven bajo `numerical_correction/`, separados de R1.

## Límite de diseño conservado

Los folds fijados originalmente por índice de bloque también separan categorías de P: fold 0 retiene sin estado; fold 1, lectura; fold 2, transporte temporal. Es una prueba de cambio estructural más fuerte de lo que sugería la descripción abreviada «raíces nuevas», no una partición estratificada de categorías de P. No hay fuga, pero no debe interpretarse como generalización IID. Se documenta esta confusión y no se rediseñan splits tras observar sus resultados. Una evaluación estratificada futura necesitará protocolo y presupuesto nuevos.

## Validación

Tests de constantes repetidas, duplicación/permutación de filas, no finitos, normalización de referencia float64 y reanudación exacta. Se verifican hashes de los fuentes anteriores. Los resultados N1 reemplazan la interpretación numérica del evaluador, no los datos causales del atlas ni los resultados históricos. Se auditan magnitudes físicas de efectos y se conserva el bloqueo de despliegue incluso si desaparecen las predicciones imposibles.
