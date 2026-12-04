# GALAXY.5.2 R2 Diccionario funcional y biblioteca aprendida

Esta revisión prueba las dos ideas autorizadas: aprender una representación dispersa de comportamientos y aprender bloques ejecutables a partir de programas descubiertos. El objetivo es mejorar la disponibilidad de mecanismos útiles con un presupuesto de búsqueda explícito. No se cambia el resultado sellado de 5.2 ni se da por terminada GALAXY.5.

## Recorrido

1. Verificar contratos de programas, bloques portables, expansión, estado, neutralidad y reanudación.
2. Obtener experiencias nuevas de entrenamiento con la fábrica G1/M1. Conservar también candidatos débiles y aleatorios.
3. Aprender un diccionario de descriptores funcionales y una biblioteca versionada de fragmentos. Aprender sus representaciones y preferencias sólo del conjunto TRAIN.
4. Calibrar la recuperación con CAL. Congelar todo antes de crear las decisiones EVAL.
5. Cruzar fábricas y recuperadores con las mismas semillas de organismo, datos, inicialización por programa y presupuesto por política.
6. Sellar decisiones y checkpoints. Evaluar inferencia, intervenciones de estado, demoras, conservación y transferencia a las arenas originales.
7. Informar ventajas, negativos, incertidumbre, coste de aprendizaje previo y restricciones de generalización. No retocar la selección con los resultados externos.

## Interpretación de las dos partes

El diccionario vectorial aprende regularidades de sondas sin etiquetas; un predictor de utilidad entrenado sobre sus códigos guía la recuperación. No se afirma que cada átomo tenga un significado humano ni que exista generación de programas mediante suma de vectores. La comparación incluye recuperación directa y regresión sin diccionario.

La biblioteca extrae fragmentos tipados de programas realmente muestreados y entrenados, con criterios de recurrencia, compresión y utilidad. Se insertan en otros programas y se expanden a la misma física certificada. Es aprendizaje de una biblioteca de un nivel, no una reproducción completa de DreamCoder ni un generador neuronal. Los pesos se inicializan nuevamente; aquí se hereda estructura, no pesos entrenados.

Se comparan bloques aprendidos con su orden barajado, manteniendo las instrucciones y atributos del bloque. La expansión no puede ocultar parámetros, estado ni coste físico. Las incompatibilidades se rechazan y contabilizan.

## Recursos y documentación

Se usa el entorno Mamba existente ml-repro-pytorch. Un benchmark técnico decide CPU frente a CUDA para estas redes pequeñas. Se permite paralelismo de procesos, no agentes, hasta doce trabajadores y con reserva de memoria. No se modifica ningún servicio ajeno. Cada entrenamiento guarda optimizador, RNG y dos generaciones atómicas de checkpoint cada 64 actualizaciones.

Los resultados se conservarán en esta carpeta, siguiendo la documentación científica del repositorio. El código, protocolo, modelos aprendidos, decisiones y entrega tendrán sellos separados.

## Referencias y alcance

- [Task-driven dictionary learning](https://arxiv.org/abs/1009.5358): motiva evaluar utilidad posterior y no sólo reconstrucción. Esta primera implementación usa aprendizaje no supervisado del diccionario seguido de predicción supervisada; no optimización conjunta del artículo.
- [ELLA](https://proceedings.mlr.press/v28/ruvolo13.html): antecedente de reutilización dispersa entre tareas. Sus garantías no se atribuyen a GALAXY.
- [DreamCoder](https://arxiv.org/abs/2006.08381): antecedente de bibliotecas de abstracciones aprendidas. Aquí se estudia un mecanismo acotado de extracción y recombinación, sin copiar sus resultados ni su arquitectura completa.
